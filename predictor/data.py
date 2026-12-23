"""Load collected failures, weight them, and split them without leakage."""
import collections
import datetime as dt
import gzip
import pathlib
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from collector.labels import next_run_pairs, ts, week

from . import text

CACHE_VERSION = 3


def _excerpt(args):
    job_id, path = args
    return job_id, text.failure_excerpt(gzip.decompress(pathlib.Path(path).read_bytes()).decode("utf-8", "replace"))


def load(root="data", workers=6):
    root = pathlib.Path(root)
    db = sqlite3.connect(f"file:{(root / 'ci.db').as_posix()}?mode=ro", uri=True, timeout=60)
    db.row_factory = sqlite3.Row
    rows = [dict(r) for r in db.execute(
        "SELECT f.*, r.created_at FROM failures f JOIN runs r ON r.id=f.run_id "
        "WHERE log_status='ok' AND group_id IS NOT NULL ORDER BY started_at, job_id")]
    cache = sqlite3.connect(root / "excerpts.db")
    cache.execute("CREATE TABLE IF NOT EXISTS excerpts(job_id INTEGER, version INT, text TEXT, PRIMARY KEY(job_id, version))")
    have = dict(cache.execute("SELECT job_id,text FROM excerpts WHERE version=?", (CACHE_VERSION,)))
    todo = [(r["job_id"], str(root / r["log_path"])) for r in rows if r["job_id"] not in have]
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for job_id, t in ex.map(_excerpt, todo, chunksize=20):
                have[job_id] = t
                cache.execute("INSERT OR REPLACE INTO excerpts VALUES(?,?,?)", (job_id, CACHE_VERSION, t))
        cache.commit()
    cache.close()
    sampling = fix_sampling_weights(db)
    for r in rows:
        r["y"] = int(r["label"] == "flaky")
        r["excerpt"] = have[r["job_id"]]
        r["seconds"] = ts(r["completed_at"]) - ts(r["started_at"]) if r["completed_at"] and r["started_at"] else 0
        r["doc"] = text.document(r["name"], r["step"], r["excerpt"])
        r["num"] = text.numbers(r["excerpt"], r["seconds"], r["log_bytes"])
        r["sampling"] = 1.0 if r["y"] else sampling.get((r["repo"], week(r["created_at"])), 1.0)
    db.close()
    return rows


def fix_sampling_weights(db):
    """The collector checks every rerun but only a sample of fail-then-fixed pairs. Undo that, per repo and week."""
    checked = {r[0] for r in db.execute("SELECT run_id FROM checked WHERE kind='fix' AND error IS NULL")}
    total, used = collections.Counter(), collections.Counter()
    for a, _ in next_run_pairs([dict(r) for r in db.execute("SELECT * FROM runs")]):
        cell = a["repo"], week(a["created_at"])
        total[cell] += 1
        used[cell] += a["id"] in checked
    return {k: total[k] / used[k] for k in used if used[k]}


def weights(rows):
    """Each incident counts once however many jobs it broke, times its sampling weight."""
    size = collections.Counter((r["group_id"], r["y"]) for r in rows)
    return np.array([r["sampling"] / size[r["group_id"], r["y"]] for r in rows])


def time_split(rows, train=0.6, val=0.15, gap_hours=24):
    """Oldest to train, newest to test, with a quiet gap between and no incident on both sides of a boundary."""
    rows = sorted(rows, key=lambda r: (r["started_at"], r["job_id"]))
    t = np.array([ts(r["started_at"]) for r in rows])
    a, b = t[int(len(t) * train)], t[int(len(t) * (train + val))]
    gap = gap_hours * 3600
    parts = [[r for r, x in zip(rows, t) if x < a], [r for r, x in zip(rows, t) if a + gap <= x < b],
             [r for r, x in zip(rows, t) if x >= b + gap]]
    seen = set()
    for i, part in enumerate(parts):
        parts[i] = [r for r in part if r["group_id"] not in seen]
        seen |= {r["group_id"] for r in part}
    return parts


def describe(rows):
    if not rows:
        return "empty"
    pos = [r for r in rows if r["y"]]
    day = lambda r: dt.datetime.fromisoformat(r["started_at"].replace("Z", "+00:00")).date()
    return (f"{len(rows)} failures, {len({r['group_id'] for r in rows})} incidents, "
            f"{len(pos)} passed on rerun / {len(rows) - len(pos)} needed a new commit, {day(rows[0])} to {day(rows[-1])}")
