"""Train every model on the oldest data, tune on newer data, and score once on the newest."""
import argparse
import datetime as dt
import json
import pathlib
import time
import warnings

import joblib
import numpy as np
import requests
import sklearn
from sklearn.metrics import roc_auc_score

from . import data, metrics
from .models import Boosted, Calibrated, Combined, Constant, JobHistory, Linear, Rules, Transformer

DEPLOYABLE = ("TF-IDF + logistic regression", "TF-IDF + XGBoost", "Log text + job history")
TRANSFORMER = "Fine-tuned transformer (MiniLM)"
MIN_BUG_INCIDENTS = 50


# Some bootstrap resamples lack one outcome. Their undefined AUC is skipped in metrics.bootstrap.
warnings.filterwarnings("ignore", message="Only one class is present")


def cols(rows):
    return np.array([r["y"] for r in rows]), np.array([r["repo"] for r in rows]), np.array([r["group_id"] for r in rows])


def evaluate(cal, parts, w):
    (_, va, te), (_, wva, wte) = parts, w
    yv, _, _ = cols(va)
    y, repo, g = cols(te)
    t = metrics.flaky_threshold(yv, cal.predict(va), wva)
    p = cal.predict(te)
    s = metrics.score(y, p, wte, repo, t)
    s.update(threshold=t, val_auc=float(roc_auc_score(yv, cal.predict(va), sample_weight=wva)))
    for k, f in dict(
            auc=lambda i: roc_auc_score(y[i], p[i], sample_weight=wte[i]),
            repo_auc=lambda i: metrics.within_repo_auc(y[i], p[i], wte[i], repo[i]),
            caught=lambda i: np.average((p[i] >= t)[y[i] == 1], weights=wte[i][y[i] == 1]),
            missed_bugs=lambda i: np.average((p[i] >= t)[y[i] == 0], weights=wte[i][y[i] == 0])).items():
        s[k + "_ci"] = metrics.bootstrap(g, f)
    return s, p


def leave_one_repo_out(tr, te):
    out = {}
    for repo in sorted({r["repo"] for r in te}):
        a, b = [r for r in tr if r["repo"] != repo], [r for r in te if r["repo"] == repo]
        y, _, g = cols(b)
        if len(a) < 50 or len({r["y"] for r in a}) < 2 or min(y.sum(), (1 - y).sum()) < 10:
            continue
        w, p = data.weights(b), Linear().fit(a, data.weights(a)).raw(b)
        out[repo] = [float(roc_auc_score(y, p, sample_weight=w)),
                     metrics.bootstrap(g, lambda i: roc_auc_score(y[i], p[i], sample_weight=w[i]))]
    return out


def balanced_sample(rows, n):
    rng, one = np.random.default_rng(0), {}
    for i in rng.permutation(len(rows)):
        one.setdefault((rows[i]["group_id"], rows[i]["y"]), int(i))
    pos, neg = ([i for i in one.values() if rows[i]["y"] == v] for v in (1, 0))
    k = min(n // 2, len(pos), len(neg))
    return sorted(pos[:k] + neg[:k])


def compare_llm(name, n, te, deployed, preds):
    from . import llm
    y, _, g = cols(te)
    idx = balanced_sample(te, n)
    rows = [te[i] for i in idx]
    t0 = time.time()
    raw, bad = llm.scores(rows, name)
    t1 = time.time()
    for r in rows:
        deployed.predict([r])
    t2 = time.time()
    auc = lambda p: [float(roc_auc_score(y[idx], p)), metrics.bootstrap(g[idx], lambda i: roc_auc_score(y[idx][i], p[i]))]
    return dict(model=name, n=len(rows), unusable=bad, llm_seconds=(t1 - t0) / len(rows), model_seconds=(t2 - t1) / len(rows),
                auc={name: auc(raw), **{k: auc(p[idx]) for k, p in preds.items()}})


def plots(te, wte, preds, names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    y, _, _ = cols(te)
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e34948", "#8a8a86"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for n, c in zip(names, colors):
        f, t, _ = roc_curve(y, preds[n], sample_weight=wte)
        ax[0].plot(f, t, label=n, color=c, lw=2)
        b = np.minimum((preds[n] * 8).astype(int), 7)
        ks = [k for k in np.unique(b) if (b == k).sum() >= 10]
        ax[1].plot([np.average(preds[n][b == k], weights=wte[b == k]) for k in ks],
                   [np.average(y[b == k], weights=wte[b == k]) for k in ks], "o-", color=c, lw=2)
    for a in ax:
        a.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set(title="Ranking (ROC)", xlabel="Real failures wrongly called rerunnable", ylabel="Rerunnable failures caught")
    ax[1].set(title="Calibration", xlabel="Predicted chance of passing on rerun", ylabel="Actual share", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def report(m, path):
    pct = lambda v: "n/a" if not np.isfinite(v) else f"{100 * v:.0f}%"
    rng = lambda c, f=pct: "n/a" if not np.isfinite(c[0]) else f"{f(c[0])} to {f(c[1])}"
    num = lambda v: "n/a" if not np.isfinite(v) else f"{v:.2f}"
    L = ["# Results", "", f"Generated {m['created']} by `python -m predictor.train`.", ""]
    if m["provisional"]:
        L += [f"> **Provisional.** The test set has only {m['test_bug_incidents']} real-failure incidents "
              f"(at least {MIN_BUG_INCIDENTS} wanted), so treat every number as a smoke test.", ""]
    L += ["**Question:** will this failed job pass if it is simply rerun on the same commit?", "",
          *[f"- {k}: {v}" for k, v in m["data"].items()], "",
          "Each incident counts once, however many jobs it broke. Brackets are 95% intervals from resampling incidents.", "",
          "| Model | AUC | AUC within a repo | Rerunnable failures caught | Real failures wrongly called rerunnable | Calibration error |",
          "|---|---|---|---|---|---|"]
    for n, s in m["models"].items():
        L.append(f"| {n}{' **(deployed)**' if n == m['deployed'] else ''} | {num(s['auc'])} ({rng(s['auc_ci'], num)}) | "
                 f"{num(s['repo_auc'])} ({rng(s['repo_auc_ci'], num)}) | {pct(s['caught'])} ({rng(s['caught_ci'])}) | "
                 f"{pct(s['missed_bugs'])} ({rng(s['missed_bugs_ci'])}) | {s['ece']:.2f} |")
    if any("transformer" in n for n in m["models"]):
        L += ["", "The transformer trained on CPU with at most 2,500 failures and 256 tokens each, so it is a lower bound."]
    L += ["", "Thresholds were set on validation data so that at most 5% of real failures would be called rerunnable. "
          "AUC 0.5 is guessing and 1.0 is perfect. The deployed model is the one with the best validation AUC, chosen before looking at the test set.",
          "", "![ROC and calibration](results.png)", "", "## Does it beat the simple options?", ""]
    for n, (d, c) in m["gain"].items():
        verdict = "clear gain" if c[0] > 0 else "clear loss" if c[1] < 0 else "no clear difference"
        L.append(f"- Deployed model vs {n}: AUC {d:+.2f} ({c[0]:+.2f} to {c[1]:+.2f}), {verdict}.")
    if m["unseen_repo"]:
        L += ["", "## On a repo it has never seen", "", "TF-IDF + logistic regression, trained without that repo:", "",
              *[f"- {r}: AUC {a:.2f} ({rng(c, num)})" for r, (a, c) in m["unseen_repo"].items()]]
    if m.get("llm"):
        x = m["llm"]
        L += ["", "## Against an LLM with no training", "",
              f"Same {x['n']} test incidents, half rerunnable. `{x['model']}` ran locally through Ollama ({x['unusable']} unusable replies).", "",
              *[f"- {n}: AUC {a:.2f} ({rng(c, num)})" for n, (a, c) in x["auc"].items()],
              f"- Time per failure: LLM {x['llm_seconds']:.1f} s, deployed model {1000 * x['model_seconds']:.0f} ms"]
    L += ["", "## What the model looks at", "", "Strongest words in the logistic regression.", "",
          "- Points to **rerun**: " + ", ".join(f"`{w}`" for w in m["words"]["rerun"]),
          "- Points to **real failure**: " + ", ".join(f"`{w}`" for w in m["words"]["real"]), ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(prog="predictor.train")
    p.add_argument("--data", default="data")
    p.add_argument("--transformer", action="store_true", help="also fine-tune a small transformer (slow on CPU)")
    p.add_argument("--llm", metavar="MODEL", help="also score a local Ollama model, e.g. qwen2.5:7b")
    p.add_argument("--llm-n", type=int, default=100)
    p.add_argument("--gap-hours", type=float, default=24)
    p.add_argument("--until", metavar="YYYY-MM-DD", help="ignore failures from this day on, e.g. a week still being collected")
    p.add_argument("--out", default=".")
    a = p.parse_args()
    out = pathlib.Path(a.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)

    rows = [r for r in data.load(a.data) if not a.until or r["started_at"] < a.until]
    parts = data.time_split(rows, gap_hours=a.gap_hours)
    info = dict(zip(("Train", "Validation", "Test"), map(data.describe, parts)))
    print("\n".join(f"{k}: {v}" for k, v in info.items()))
    if any(len({r["y"] for r in x}) < 2 for x in parts):
        raise SystemExit("Not enough data yet: every split needs both outcomes.")
    w = [data.weights(x) for x in parts]
    tr, va, te = parts

    todo = {"Base rate": Constant(), "Keyword rules": Rules(), "Job history only": JobHistory(),
            DEPLOYABLE[0]: Linear(), DEPLOYABLE[1]: Boosted(), DEPLOYABLE[2]: Combined()}
    if a.transformer:
        todo[TRANSFORMER] = Transformer()
    fitted, scores, preds = {}, {}, {}
    for name, model in todo.items():
        t0 = time.time()
        try:
            fitted[name] = Calibrated(model.fit(tr, w[0])).calibrate(va, w[1])
            scores[name], preds[name] = evaluate(fitted[name], parts, w)
        except (MemoryError, OSError, RuntimeError) as e:
            if name != TRANSFORMER:  # only the transformer is optional: losing it must not lose the finished models
                raise
            print(f"  {name} skipped: {e}", flush=True)
            continue
        s = scores[name]
        print(f"  {name}: val AUC {s['val_auc']:.3f}, test AUC {s['auc']:.3f}, within-repo {s['repo_auc']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    best = max(DEPLOYABLE, key=lambda n: scores[n]["val_auc"])
    y, _, g = cols(te)

    def gain(n):
        f = lambda i: roc_auc_score(y[i], preds[best][i], sample_weight=w[2][i]) - roc_auc_score(y[i], preds[n][i], sample_weight=w[2][i])
        return [float(f(np.arange(len(y)))), metrics.bootstrap(g, f)]

    lin = fitted[DEPLOYABLE[0]].model
    order, names = np.argsort(lin.model.coef_[0]), lin.features.names()
    bugs = len({r["group_id"] for r in te if not r["y"]})
    m = dict(created=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), data=info, models=scores, deployed=best,
             test_bug_incidents=bugs, provisional=bugs < MIN_BUG_INCIDENTS,
             gain={n: gain(n) for n in scores if n not in (best, "Base rate")}, unseen_repo=leave_one_repo_out(tr, te),
             words=dict(rerun=[names[i] for i in order[::-1][:15]], real=[names[i] for i in order[:15]]))

    if a.llm:
        try:
            m["llm"] = compare_llm(a.llm, a.llm_n, te, fitted[best], {n: p for n, p in preds.items() if n != "Base rate"})
        except requests.RequestException as e:
            print(f"  LLM comparison skipped: {e}")

    # Below `low`, at most 10% of rerunnable failures are called real. Between the two, the model says it is unsure.
    pv, yv = fitted[best].predict(va), cols(va)[0]
    high = scores[best]["threshold"]
    low = min(1 - metrics.flaky_threshold(1 - yv, 1 - pv, w[1], 0.10), high)
    joblib.dump(dict(model=fitted[best], high=high, low=low, name=best, trained=m["created"], provisional=m["provisional"],
                     sklearn=sklearn.__version__), out / "models" / "model.joblib", compress=3)
    (out / "reports" / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    plots(te, w[2], preds, [n for n in scores if n != "Base rate"], out / "reports" / "results.png")
    report(m, out / "reports" / "RESULTS.md")
    print(f"deployed: {best}; report: {out / 'reports' / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
