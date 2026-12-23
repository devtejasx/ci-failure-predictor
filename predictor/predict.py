"""Load the trained model and explain one failure."""
import functools
import pathlib

import joblib

from collector.labels import step_kind

from . import text

DEFAULT = pathlib.Path(__file__).resolve().parent.parent / "models" / "model.joblib"


@functools.lru_cache(maxsize=2)
def load(path=DEFAULT):
    return joblib.load(path)


def predict(log, job="", step=None, seconds=0, repo="", bundle=None):
    b = bundle or load()
    excerpt = text.failure_excerpt(log)
    row = dict(repo=repo, name=job, step=step, excerpt=excerpt, doc=text.document(job, step, excerpt),
               num=text.numbers(excerpt, seconds, len(log.encode("utf-8", "replace"))))
    p = float(b["model"].predict([row])[0])
    verdict = "rerun" if p >= b["high"] else "investigate" if p <= b["low"] else "unsure"
    lines = [l for l in excerpt.split("\n") if l.strip()]
    symptoms = text.symptoms(excerpt)
    clues = symptoms or [l for l in lines if text.FAILURE.search(l) and not text.NOISE.search(l)] or lines
    specific = [l for l in clues if not l.startswith("##[error]Process completed")] or clues
    cause = None
    if verdict == "rerun":
        cause = "infrastructure" if step_kind(step) == "infrastructure" or symptoms else "flaky test"
    elif verdict == "investigate":
        cause = "real bug"
    model = b["model"].model
    return dict(chance_rerun_passes=round(p, 3), verdict=verdict, likely_cause=cause, evidence=specific[-3:],
                reasons=[dict(word=w, effect=round(e, 2)) for w, e in model.reasons(row)] if hasattr(model, "reasons") else [],
                model=b["name"], provisional=b["provisional"])
