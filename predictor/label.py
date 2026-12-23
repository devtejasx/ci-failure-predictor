"""Hand-label failures in the browser, then score the tool against those labels.

python -m uvicorn predictor.label:app --port 8010      # label
python -m predictor.label --model PATH                 # score
"""
import argparse
import collections
import csv
import gzip
import os
import pathlib
import sqlite3
import threading
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from collector.labels import ts

from . import text

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAUSE = {"infrastructure": "infrastructure", "flaky test": "flaky", "real bug": "bug"}
LOCK = threading.Lock()
app = FastAPI(title="Label CI failures")


def sheet():
    return pathlib.Path(os.environ.get("REVIEW_CSV", ROOT / "review.csv"))


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    """Write a new file and swap it in, so a crash cannot leave half a sheet."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def failure(job_id, root=ROOT / "data"):
    """The stored failure and its full log, or (None, None)."""
    db = sqlite3.connect(f"file:{(root / 'ci.db').as_posix()}?mode=ro", uri=True, timeout=60)
    db.row_factory = sqlite3.Row
    f = db.execute("SELECT * FROM failures WHERE job_id=?", (job_id,)).fetchone()
    db.close()
    if not f or not f["log_path"]:
        return None, None
    return dict(f), gzip.decompress((root / f["log_path"]).read_bytes()).decode("utf-8", "replace")


class Label(BaseModel):
    true_class: Literal["infrastructure", "flaky", "bug", ""]


@app.get("/rows")
def rows():
    # The automatic label stays out of the page: seeing it would bias the person labelling.
    return [{k: r[k] for k in ("job_id", "repo", "job", "failed_step", "url", "true_class")} for r in read(sheet())]


@app.get("/log/{job_id}")
def log(job_id: int):
    _, full = failure(job_id)
    return {"text": text.failure_excerpt(full) if full else "The log is not on this computer. Use the GitHub link."}


@app.post("/rows/{job_id}")
def save(job_id: str, label: Label):
    with LOCK:
        all_rows = read(sheet())
        row = next((r for r in all_rows if r["job_id"] == job_id), None)
        if not row:
            raise HTTPException(404, "No such failure in the sheet")
        row["true_class"] = label.true_class
        try:
            write(sheet(), all_rows)
        except PermissionError:
            raise HTTPException(423, "The sheet is open in another program. Close it and try again.")
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def page():
    return pathlib.Path(__file__).with_suffix(".html").read_text(encoding="utf-8")


def score(rows, predict_row):
    """How often the automatic outcomes and the likely causes agree with the hand labels."""
    done = [r for r in rows if r["true_class"]]
    auto, cause = collections.defaultdict(list), collections.defaultdict(list)
    for r in done:
        auto[r["auto_label"]].append((r["true_class"] == "bug") == (r["auto_label"] == "bug_candidate"))
        guess = predict_row(r)
        cause[guess or "no guess"].append(CAUSE.get(guess) == r["true_class"])
    return dict(labelled=len(done), total=len(rows), auto={k: [sum(v), len(v)] for k, v in auto.items()},
                cause={k: [sum(v), len(v)] for k, v in cause.items()})


def main():
    from .predict import DEFAULT, load, predict
    p = argparse.ArgumentParser(prog="predictor.label")
    p.add_argument("--model", default=DEFAULT, help="use one that was not trained on the labelled failures")
    a = p.parse_args()
    bundle = load(a.model)

    def guess(r):
        f, full = failure(int(r["job_id"]))
        if not f:
            return None
        return predict(full, f["name"], f["step"], ts(f["completed_at"]) - ts(f["started_at"]), f["repo"], bundle)["likely_cause"]

    s = score(read(sheet()), guess)
    print(f"{s['labelled']} of {s['total']} failures labelled\n\nAutomatic outcome agrees with the hand label:")
    for k, (n, m) in sorted(s["auto"].items()):
        print(f"  {k}: {n} of {m}")
    print("\nLikely cause is right:")
    for k, (n, m) in sorted(s["cause"].items()):
        print(f"  {k}: {m} times" if k == "no guess" else f"  {k}: {n} of {m}")


if __name__ == "__main__":
    main()
