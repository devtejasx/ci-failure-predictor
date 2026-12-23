import argparse
import csv
import datetime as dt
import gzip
import itertools
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from . import labels
from .github import GitHub, GitHubError, get_token
from .store import Store

# pytorch/pytorch is left out: its logs expire early and the API returns no runs for some days.
REPOS = ["vercel/next.js", "astral-sh/uv", "microsoft/vscode", "kubernetes/minikube"]
HEAD, TAIL = 200_000, 2_000_000
MIN_FREE = 5 * 1024**3


def list_window(gh, repo, status, start, end):
    """List a time window, halving it whenever it passes GitHub's 1,000-result search limit."""
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    first = gh.runs_page(repo, status, iso(start), iso(end), 1)
    total = first["total_count"]
    if total > 1000 and (end - start).total_seconds() > 120:
        mid = start + (end - start) // 2
        a = list_window(gh, repo, status, start, mid)
        b = list_window(gh, repo, status, mid + dt.timedelta(seconds=1), end)
        return a[0] + b[0], a[1] + b[1]
    runs = first["workflow_runs"]
    # GitHub can return short pages before the last one, so trust the total and not the page length.
    for page in range(2, min(10, -(-total // 100)) + 1):
        runs += gh.runs_page(repo, status, iso(start), iso(end), page)["workflow_runs"]
    return total, runs


def discover(gh, st, pool, repos, days):
    done = {(r["repo"], r["day"], r["status"]) for r in st.rows("SELECT * FROM windows")}
    todo = [(r, d, s) for d in days for r in repos for s in ("success", "failure") if (r, str(d), s) not in done]

    def work(t):
        repo, day, status = t
        start = dt.datetime.combine(day, dt.time())
        try:
            return t, list_window(gh, repo, status, start, start + dt.timedelta(hours=23, minutes=59, seconds=59))
        except GitHubError as e:
            return t, e

    for (repo, day, status), res in pool.map(work, todo):
        if isinstance(res, GitHubError):
            print(f"  could not list {repo} {day} {status}: {res} (will retry next time)")
            continue
        total, runs = res
        for r in runs:
            st.upsert("runs", dict(
                id=r["id"], repo=repo, workflow_id=r["workflow_id"], workflow=r["name"], event=r["event"],
                branch=r["head_branch"], head_repo=(r.get("head_repository") or {}).get("id"), sha=r["head_sha"],
                attempts=r["run_attempt"], conclusion=r["conclusion"], created_at=r["created_at"]))
        listed = len({r["id"] for r in runs})
        if listed < 0.95 * total:
            print(f"  {repo} {day} {status}: GitHub returned {listed} of {total} runs (will retry next time)")
        else:
            st.upsert("windows", dict(repo=repo, day=str(day), status=status, total=total, listed=listed))
        st.db.commit()


def add_failure(st, repo, run_id, job, label, repeats, fixed_by=None):
    step = labels.failed_step(job)
    st.upsert("failures", dict(
        job_id=job["id"], repo=repo, run_id=run_id, attempt=job["run_attempt"], name=job["name"], step=step,
        step_kind=labels.step_kind(step), label=label, repeats=repeats, fixed_by_run=fixed_by,
        started_at=job["started_at"], completed_at=job["completed_at"], log_status="pending"), ignore=True)


def find_failures(gh, st, pool, repos, since, until, bug_limit):
    marks = ",".join("?" * len(repos))
    runs = st.rows(f"SELECT * FROM runs WHERE repo IN ({marks}) AND created_at>=? AND created_at<? ORDER BY created_at",
                   [*repos, str(since), str(until + dt.timedelta(days=1))])
    checked = {(r["kind"], r["run_id"]) for r in st.rows("SELECT kind,run_id FROM checked WHERE error IS NULL")}
    reruns = [("rerun", r, None) for r in runs if r["attempts"] > 1]
    pairs = labels.next_run_pairs(runs)
    fixes = [("fix", a, b) for a, b in labels.sample_pairs(pairs, bug_limit)]
    todo = [t for t in reruns + fixes if (t[0], t[1]["id"]) not in checked]
    print(f"  {len(reruns)} reruns, {len(pairs)} fail-then-fixed pairs (using {len(fixes)}); {len(todo)} left to check")

    def work(t):
        kind, a, b = t
        try:
            # Most reruns only waited for a maintainer's approval, so nothing had run before the last attempt.
            if kind == "rerun" and a["attempts"] == 2 and gh.attempt_conclusion(a["repo"], a["id"], 1) == "action_required":
                return t, [], None, None
            return t, gh.jobs(a["repo"], a["id"]), gh.jobs(b["repo"], b["id"]) if b else None, None
        except GitHubError as e:
            return t, None, None, str(e)

    for (kind, a, b), jobs, nxt, err in pool.map(work, todo):
        if not err and kind == "rerun":
            for j in labels.flaky_failures(jobs):
                add_failure(st, a["repo"], a["id"], j, "flaky", None)
        elif not err:
            for j, repeats in labels.bug_candidates(jobs, nxt):
                add_failure(st, a["repo"], a["id"], j, "bug_candidate", repeats, b["id"])
        st.upsert("checked", dict(kind=kind, run_id=a["id"], error=err))
        st.db.commit()


def fetch_logs(gh, st, pool, max_bytes):
    todo = st.rows("SELECT job_id,repo FROM failures WHERE log_status IN ('pending','error') ORDER BY started_at")
    used = st.log_disk_bytes()

    def work(f):
        try:
            return f, gh.log(f["repo"], f["job_id"], HEAD, TAIL), None
        except GitHubError as e:
            return f, None, e

    for i in range(0, len(todo), 40):
        if used >= max_bytes or shutil.disk_usage(st.root).free < MIN_FREE:
            print(f"  stopped at the storage limit with {len(todo) - i} logs left")
            return
        for f, res, err in pool.map(work, todo[i:i + 40]):
            if err:
                gone = err.status in (404, 410)
                st.db.execute("UPDATE failures SET log_status=? WHERE job_id=?", ("expired" if gone else "error", f["job_id"]))
                continue
            data, size = res
            path = st.save_log(f["repo"], f["job_id"], data)
            used += (st.root / path).stat().st_size
            st.db.execute("UPDATE failures SET log_status='ok',log_path=?,log_bytes=?,signature=? WHERE job_id=?",
                          (path, size, labels.signature(data.decode("utf-8", "replace")), f["job_id"]))
        st.db.commit()


def regroup(st):
    rows = st.rows("SELECT f.*, r.branch, r.head_repo FROM failures f JOIN runs r ON r.id=f.run_id")
    groups = labels.group(rows)
    st.db.executemany("UPDATE failures SET group_id=?, step_kind=? WHERE job_id=?",
                      [(groups[r["job_id"]], labels.step_kind(r["step"]), r["job_id"]) for r in rows])
    st.db.commit()


def stats(st):
    print(f"\n{'repo':24}{'label':15}{'failures':>9}{'groups':>8}{'logs':>7}{'expired':>9}")
    for r in st.rows("""SELECT repo,label,COUNT(*) n,COUNT(DISTINCT group_id) g,SUM(log_status='ok') ok,
                        SUM(log_status='expired') ex FROM failures GROUP BY repo,label"""):
        print(f"{r['repo']:24}{r['label']:15}{r['n']:9}{r['g']:8}{r['ok']:7}{r['ex']:9}")
    c = st.rows("SELECT repo,SUM(listed) l,SUM(total) t FROM windows GROUP BY repo")
    print("run listing coverage:", ", ".join(f"{r['repo']} {r['l']}/{r['t']}" for r in c))
    empty = st.rows("SELECT repo,COUNT(*) n FROM windows WHERE status='success' AND total=0 GROUP BY repo")
    if empty:
        print("days with no successful runs at all (suspicious for a busy repo):", ", ".join(f"{r['repo']} {r['n']}" for r in empty))
    e = st.rows("SELECT COUNT(*) n FROM checked WHERE error IS NOT NULL")[0]["n"]
    print(f"runs that could not be checked: {e}; logs on disk: {st.log_disk_bytes() / 1e6:.1f} MB")


def export_review(st, n, path, start="", end="9999"):
    """Write a CSV for hand-labelling: one failure per group, balanced across repos and labels.

    Limit the dates to a model's test period to score that model on failures it has not seen."""
    cells = {}
    rows = st.rows("""SELECT f.*, r.sha FROM failures f JOIN runs r ON r.id=f.run_id
                      WHERE log_status='ok' AND group_id IS NOT NULL
                      GROUP BY group_id HAVING MIN(f.started_at)>=? AND MAX(f.started_at)<? ORDER BY job_id""", (start, end))
    random.Random(0).shuffle(rows)
    for r in rows:
        cells.setdefault((r["repo"], r["label"]), []).append(r)
    picked = []
    while len(picked) < n and any(cells.values()):
        for v in cells.values():
            if v and len(picked) < n:
                picked.append(v.pop())
    with open(path, "x", newline="", encoding="utf-8-sig") as fh:  # "x": never overwrite finished labels
        w = csv.writer(fh)
        w.writerow(["job_id", "repo", "job", "failed_step", "auto_label", "step_hint", "repeats", "url", "log_tail", "true_class", "notes"])
        for r in picked:
            text = labels.TIMESTAMP.sub("", gzip.decompress((st.root / r["log_path"]).read_bytes()).decode("utf-8", "replace"))
            at = text.rfind("##[error]")
            tail = text[max(0, at - 1200):at + 300] if at >= 0 else text[-1500:]
            tail = "".join(c for c in tail if c in "\n\t" or c >= " ")
            w.writerow([r["job_id"], r["repo"], r["name"], r["step"], r["label"], r["step_kind"], r["repeats"],
                        f"https://github.com/{r['repo']}/actions/runs/{r['run_id']}/job/{r['job_id']}", "'" + tail, "", ""])
    print(f"wrote {len(picked)} rows to {path}")


def main():
    p = argparse.ArgumentParser(prog="collector", description="Collect labelled CI failures from GitHub Actions.")
    p.add_argument("--data", default="data")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="find failures and save their logs, oldest first")
    c.add_argument("--repos", nargs="+", default=REPOS)
    c.add_argument("--from-days-ago", type=int, default=88)
    c.add_argument("--to-days-ago", type=int, default=1)
    c.add_argument("--bug-pairs", type=int, default=40, help="most fail-then-fixed pairs to check per repo and week")
    c.add_argument("--max-gb", type=float, default=3)
    c.add_argument("--workers", type=int, default=8)
    sub.add_parser("stats", help="show what has been collected")
    r = sub.add_parser("review", help="write a CSV for hand-labelling")
    r.add_argument("-n", type=int, default=100)
    r.add_argument("--out", default="review.csv")
    r.add_argument("--since", default="", metavar="YYYY-MM-DD", help="only incidents that began on or after this day")
    r.add_argument("--until", default="9999", metavar="YYYY-MM-DD", help="only incidents that ended before this day")
    a = p.parse_args()
    st = Store(a.data)
    if a.cmd == "review":
        return export_review(st, a.n, a.out, a.since, a.until)
    if a.cmd == "collect":
        if not 1 <= a.to_days_ago <= a.from_days_ago:
            p.error("need 1 <= --to-days-ago <= --from-days-ago (today is still changing)")
        gh, t0 = GitHub(get_token()), time.time()
        today = dt.datetime.now(dt.timezone.utc).date()
        days = [today - dt.timedelta(days=d) for d in range(a.from_days_ago, a.to_days_ago - 1, -1)]
        with ThreadPoolExecutor(a.workers) as pool:
            for _, chunk in itertools.groupby(days, labels.week):
                chunk = list(chunk)
                print(f"{chunk[0]} to {chunk[-1]}", flush=True)
                discover(gh, st, pool, a.repos, chunk)
                find_failures(gh, st, pool, a.repos, chunk[0], chunk[-1], a.bug_pairs)
                fetch_logs(gh, st, pool, a.max_gb * 1e9)
                regroup(st)
                print(f"  {gh.calls} requests, {time.time() - t0:.0f}s so far", flush=True)
    stats(st)


if __name__ == "__main__":
    main()
