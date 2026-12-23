"""Pure labelling and grouping logic. No network or database access."""
import collections
import datetime as dt
import hashlib
import re

# Jobs that fail only because another job failed.
SUMMARY_JOB = re.compile(
    r"^(all required jobs? passed|all .*checks? pass(ed)?|ci passed|ci[- ]success|pr gate|thank you, (next|build)"
    r"|report test results|required checks?|.*\bci status|.*status[_ ]check)$", re.I)
SUMMARY_STEP = re.compile(
    r"^(check (required )?jobs?( passed| results?)|fail if any .*job.* failed|decide pass or fail|run exit 1)$", re.I)

INFRA_STEP = re.compile(
    r"^(set up (job|runner)|initialize containers|(post )?run actions/|install\b|download\b|checkout\b"
    r"|login\b|log in\b|extract metadata|pull\b|restore cache|setup\b(?!.*test)|run npm i\b)", re.I)
TEST_STEP = re.compile(r"(?<![a-z])tests?(?![a-z])", re.I)  # also matches IS_WEBPACK_TEST

TIMESTAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ?", re.M)
ERROR_LINE = re.compile(r"^##\[error\](.+)$", re.M)
GENERIC = re.compile(r"^(process completed with exit code|the operation was canceled|error:?$|.{0,11}$)", re.I)


def ts(value):
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def week(value):
    """Number of the fixed 7-day block holding a date or timestamp. It does not depend on when collection runs."""
    return dt.date.fromisoformat(str(value)[:10]).toordinal() // 7


def is_summary(job_name, step):
    leaf = job_name.split(" / ")[-1].strip()
    return bool(SUMMARY_JOB.match(leaf) or (step and SUMMARY_STEP.match(step)))


def failed_step(job):
    return next((s["name"] for s in job.get("steps") or [] if s["conclusion"] == "failure"), None)


def step_kind(step):
    """Hint for hand-labelling, from the step name only; never from log text."""
    if not step:
        return "unknown"
    if INFRA_STEP.search(step):
        return "infrastructure"
    return "test" if TEST_STEP.search(step) else "unknown"


def by_name(jobs):
    out = collections.defaultdict(list)
    for j in jobs:
        out[j["name"]].append(j)
    for v in out.values():
        v.sort(key=lambda j: j["run_attempt"])
    return out


def flaky_failures(jobs):
    """Failures followed by a pass of the same job in a later attempt, so on the same commit."""
    out = []
    for tries in by_name(jobs).values():
        passes = [j["run_attempt"] for j in tries if j["conclusion"] == "success"]
        out += [j for j in tries if j["conclusion"] == "failure"
                and any(a > j["run_attempt"] for a in passes) and not is_summary(j["name"], failed_step(j))]
    return out


def bug_candidates(failed_jobs, next_jobs):
    """Jobs still failing at the end of one run that pass in the next run, on a new commit.

    Returns (job, repeats): repeats > 1 means it also failed again on rerun, which is stronger evidence.
    """
    passed = {n for n, t in by_name(next_jobs).items() if t[0]["conclusion"] == "success"}
    out = []
    for name, tries in by_name(failed_jobs).items():
        last = tries[-1]
        if last["conclusion"] == "failure" and name in passed and not is_summary(name, failed_step(last)):
            out.append((last, sum(j["conclusion"] == "failure" for j in tries)))
    return out


def next_run_pairs(runs, max_days=7):
    """Pair each failed PR run with the next run of the same workflow and branch if that passed on a new commit."""
    streams = collections.defaultdict(list)
    for r in runs:
        if r["event"].startswith("pull_request") and r["head_repo"] and r["branch"]:
            streams[(r["repo"], r["workflow_id"], r["event"], r["head_repo"], r["branch"])].append(r)
    pairs = []
    for s in streams.values():
        s.sort(key=lambda r: (r["created_at"], r["id"]))
        for a, b in zip(s, s[1:]):
            if (a["conclusion"] == "failure" and b["conclusion"] == "success" and a["sha"] != b["sha"]
                    and ts(b["created_at"]) - ts(a["created_at"]) <= max_days * 86400):
                pairs.append((a, b))
    return pairs


def sample_pairs(pairs, limit):
    """Up to `limit` pairs per repo and week, picked by hash so that resuming picks the same ones."""
    cells = collections.defaultdict(list)
    for p in sorted(pairs, key=lambda p: hashlib.sha256(str(p[0]["id"]).encode()).digest()):
        cells[p[0]["repo"], week(p[0]["created_at"])].append(p)
    return [p for v in cells.values() for p in v[:limit]]


def signature(log):
    """First specific error annotation with volatile parts removed, or None if only generic ones exist."""
    for line in ERROR_LINE.findall(TIMESTAMP.sub("", log.replace("\r", ""))):
        line = line.strip()
        if GENERIC.match(line):
            continue
        line = re.sub(r"\b(?=[0-9a-f]*\d)[0-9a-f]{7,}\b", "<hex>", line, flags=re.I)
        return re.sub(r"\d+", "<n>", line)[:200]
    return None


def group(rows, gap_hours=6):
    """Give failures with a likely shared cause one group id, so they can never straddle train and test."""
    parent = {r["job_id"]: r["job_id"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    first, series = {}, collections.defaultdict(list)
    for r in rows:
        keys = [("run", r["repo"], r["run_id"], r["step"])]
        if r["label"] == "bug_candidate":
            keys.append(("branch", r["repo"], r["head_repo"], r["branch"], r["name"]))
        for k in keys:
            union(r["job_id"], first.setdefault(k, r["job_id"]))
        if r["signature"]:
            series[(r["repo"], r["signature"])].append(r)
    for s in series.values():
        s.sort(key=lambda r: r["started_at"])
        for a, b in zip(s, s[1:]):
            if ts(b["started_at"]) - ts(a["started_at"]) <= gap_hours * 3600:
                union(a["job_id"], b["job_id"])
    return {j: find(j) for j in parent}
