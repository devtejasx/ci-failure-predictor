"""Models share one interface: fit(rows, weights) and raw(rows) -> score, higher meaning more likely to pass on rerun."""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import text


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Constant:
    """Always predicts the base rate."""

    def fit(self, rows, w):
        self.p = np.average([r["y"] for r in rows], weights=w)
        return self

    def raw(self, rows):
        return np.full(len(rows), logit(self.p))


class Rules:
    """What an engineer would grep for: timeouts, network errors, rate limits, full disks."""

    def fit(self, rows, w):
        return self

    def raw(self, rows):
        return np.array([float(bool(text.symptoms(r["excerpt"]))) for r in rows])


class JobHistory:
    """Ignores the log: how often did this repo's job and step pass on rerun before? Exposes shortcut learning."""

    def fit(self, rows, w):
        self.base = np.average([r["y"] for r in rows], weights=w)
        self.t = {}
        for r, x in zip(rows, w):
            a = self.t.setdefault(self.key(r), [0.0, 0.0])
            a[0] += x * r["y"]
            a[1] += x
        return self

    @staticmethod
    def key(r):
        return r["repo"], text.normalize(r["name"]), text.normalize(r["step"] or "")

    def raw(self, rows):
        out = []
        for r in rows:
            s, n = self.t.get(self.key(r), (0.0, 0.0))
            out.append((s + 3 * self.base) / (n + 3))
        return logit(np.array(out))


class Features:
    def fit(self, rows):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=60_000, sublinear_tf=True,
                                     token_pattern=r"[A-Za-z_][\w.\-/]{1,60}", dtype=np.float32)
        self.tfidf.fit([r["doc"] for r in rows])
        self.scale = StandardScaler().fit(self._num(rows))
        return self

    @staticmethod
    def _num(rows):
        return np.log1p(np.array([r["num"] for r in rows], dtype=float))

    def transform(self, rows):
        return hstack([self.tfidf.transform([r["doc"] for r in rows]),
                       csr_matrix(self.scale.transform(self._num(rows)) * 0.1)]).tocsr().astype(np.float32)

    def names(self):
        return list(self.tfidf.get_feature_names_out()) + text.NUMBER_NAMES


class Linear:
    """TF-IDF and logistic regression."""

    def __init__(self, C=3.0):
        self.C = C

    def fit(self, rows, w):
        self.features = Features().fit(rows)
        self.model = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
        self.model.fit(self.features.transform(rows), [r["y"] for r in rows], sample_weight=w / w.mean())
        return self

    def raw(self, rows):
        return self.model.decision_function(self.matrix(rows))

    def matrix(self, rows):
        return self.features.transform(rows)

    def names(self):
        return self.features.names()

    def reasons(self, row, k=5):
        """Words that pushed this prediction hardest, with their signed effect."""
        x = self.matrix([row])
        effect = x.data * self.model.coef_[0][x.indices]
        names = self.names()
        return [(names[x.indices[i]], float(effect[i])) for i in np.argsort(-abs(effect))[:k]]


class Combined(Linear):
    """Logistic regression on the log text plus how often this job and step passed on rerun before."""

    def fit(self, rows, w):
        self.history = JobHistory().fit(rows, w)
        # Leave each incident out of its own history, or training would see its own answer.
        own = {}
        for r, x in zip(rows, w):
            a = own.setdefault((JobHistory.key(r), r["group_id"]), [0.0, 0.0])
            a[0] += x * r["y"]
            a[1] += x
        past = []
        for r in rows:
            k = JobHistory.key(r)
            s, n = (t - o for t, o in zip(self.history.t[k], own[k, r["group_id"]]))
            past.append((max(s, 0) + 3 * self.history.base) / (max(n, 0) + 3))
        self.features = Features().fit(rows)
        self.model = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
        self.model.fit(self._with(rows, logit(np.array(past))), [r["y"] for r in rows], sample_weight=w / w.mean())
        return self

    def _with(self, rows, past):
        return hstack([self.features.transform(rows), csr_matrix(((past - logit(self.history.base)) * 0.5)[:, None])]).tocsr()

    def matrix(self, rows):
        return self._with(rows, self.history.raw(rows))

    def names(self):
        return self.features.names() + ["past reruns of this job"]


class Boosted:
    """TF-IDF and XGBoost."""

    def fit(self, rows, w):
        from xgboost import XGBClassifier
        self.features = Features().fit(rows)
        y = np.array([r["y"] for r in rows])
        w = w / w.mean()
        w = np.where(y == 1, w / w[y == 1].sum(), w / w[y == 0].sum()) * len(y) / 2
        self.model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.3,
                                   min_child_weight=2, reg_lambda=2, tree_method="hist", n_jobs=6, random_state=0)
        self.model.fit(self.features.transform(rows), y, sample_weight=w)
        return self

    def raw(self, rows):
        return self.model.predict(self.features.transform(rows), output_margin=True).astype(float)


class Transformer:
    """Small pretrained encoder, fine-tuned. Reads the end of the excerpt, where the error is."""

    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2", length=256, epochs=2, batch=16, lr=5e-5, threads=8,
                 max_rows=2500):
        self.max_rows, self.cache = max_rows, {}
        self.name, self.length, self.epochs, self.batch, self.lr, self.threads = name, length, epochs, batch, lr, threads

    def _subset(self, rows):
        """CPU training is slow, so keep at most two failures per incident, and favour the rarer outcome."""
        rng, per, keep = np.random.default_rng(0), {}, {0: [], 1: []}
        for i in rng.permutation(len(rows)):
            k = rows[i]["group_id"], rows[i]["y"]
            per[k] = per.get(k, 0) + 1
            if per[k] <= 2:
                keep[rows[i]["y"]].append(i)
        few, many = sorted(keep.values(), key=len)
        few = few[:self.max_rows // 2]
        return np.array(few + many[:self.max_rows - len(few)])

    def _encode(self, rows):
        out = []
        for r in rows:
            head, _, body = r["doc"].partition("\nstep ")
            step, _, body = body.partition("\n")
            h = self.tok(head + " step " + step, add_special_tokens=False, truncation=True, max_length=64)["input_ids"]
            b = self.tok(body, add_special_tokens=False)["input_ids"]
            room = self.length - len(h) - 3
            out.append([self.tok.cls_token_id, *h, self.tok.sep_token_id, *b[-room:], self.tok.sep_token_id])
        return out

    def _batch(self, ids):
        import torch
        n = max(map(len, ids))
        x = torch.full((len(ids), n), self.tok.pad_token_id)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
        return dict(input_ids=x, attention_mask=(x != self.tok.pad_token_id).long())

    def fit(self, rows, w):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging
        logging.set_verbosity_error()
        torch.manual_seed(0)
        torch.set_num_threads(self.threads)
        self.tok = AutoTokenizer.from_pretrained(self.name, model_max_length=10**9)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=1)
        pick = self._subset(rows)
        rows, w = [rows[i] for i in pick], w[pick]
        ids, y = self._encode(rows), np.array([r["y"] for r in rows])
        w = np.where(y == 1, w / w[y == 1].sum(), w / w[y == 0].sum()) * len(y) / 2
        w = np.minimum(w, 10)
        steps = self.epochs * -(-len(rows) // self.batch)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps, pct_start=0.1)
        rng = np.random.default_rng(0)
        self.model.train()
        for epoch in range(self.epochs):
            # Batch similar lengths together to waste less time on padding, then shuffle the batches.
            order = np.array(sorted(range(len(ids)), key=lambda i: len(ids[i]) + rng.integers(0, 40)))
            batches = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
            rng.shuffle(batches)
            total = 0.0
            for b in batches:
                out = self.model(**self._batch([ids[i] for i in b])).logits[:, 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    out, torch.tensor(y[b], dtype=torch.float32), weight=torch.tensor(w[b], dtype=torch.float32))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                total += loss.item()
            print(f"    transformer epoch {epoch + 1}/{self.epochs}: loss {total / len(batches):.3f}", flush=True)
        return self

    def raw(self, rows):
        import torch
        key = tuple(r["job_id"] for r in rows)
        if key in self.cache:
            return self.cache[key]
        self.model.eval()
        ids = self._encode(rows)
        out = np.zeros(len(rows))
        order = np.argsort([len(i) for i in ids])
        with torch.inference_mode():
            for i in range(0, len(order), 32):
                b = order[i:i + 32]
                out[b] = self.model(**self._batch([ids[j] for j in b])).logits[:, 0].numpy()
        self.cache[key] = out
        return out


class Calibrated:
    """Turn raw scores into probabilities with Platt scaling fitted on validation data."""

    def __init__(self, model):
        self.model = model

    def calibrate(self, rows, w):
        self.platt = LogisticRegression(C=10).fit(self.model.raw(rows)[:, None], [r["y"] for r in rows], sample_weight=w / w.mean())
        return self

    def predict(self, rows):
        return self.platt.predict_proba(self.model.raw(rows)[:, None])[:, 1]
