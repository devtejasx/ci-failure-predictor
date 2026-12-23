import csv
import datetime as dt
import gzip

import pytest

from collector import __main__ as cli
from collector import labels
from collector.github import GitHub, GitHubError
from collector.store import Store


def job(id, name, attempt, conclusion, step="Run tests"):
    steps = [{"name": step, "conclusion": "failure"}] if conclusion == "failure" else []
    return dict(id=id, name=name, run_attempt=attempt, conclusion=conclusion, steps=steps,
                started_at="2026-12-01T00:00:00Z", completed_at="2026-12-01T00:01:00Z")


def run(id, conclusion, sha, at="2026-12-01T00:00:00Z", **kw):
    return dict(dict(id=id, repo="o/r", workflow_id=1, event="pull_request", head_repo=9, branch="b", sha=sha,
                     conclusion=conclusion, created_at=at), **kw)


def fail(id, run_id=1, step="Run tests", sig=None, at="2026-12-01T00:00:00Z", label="flaky", branch="b", name="t", repo="o/r"):
    return dict(job_id=id, repo=repo, run_id=run_id, step=step, signature=sig, started_at=at, label=label,
                branch=branch, head_repo=9, name=name)


@pytest.mark.parametrize("name,step", [
    ("all required jobs passed", None), ("CI passed", "Fail if any CI job failed"), ("PR Gate", "Check job results"),
    ("thank you, next", "Run exit 1"), ("pr-ci / PR CI status", "Decide pass or fail"), ("doc_build_status_check", None),
    ("Report test results", None)])
def test_summary_jobs(name, step):
    assert labels.is_summary(name, step)


@pytest.mark.parametrize("name,step", [("test / cargo test on linux", "Cargo test"), ("status page tests", "Run tests"),
                                       ("Test all checks", "Run tests"), ("docker", "Generate Gopogh HTML Report")])
def test_real_jobs_kept(name, step):
    assert not labels.is_summary(name, step)


@pytest.mark.parametrize("step,kind", [
    ("Set up job", "infrastructure"), ("Install Rust", "infrastructure"), ("Install node-file-trace test dependencies", "infrastructure"),
    ("Download Test Binaries", "infrastructure"), ("Cargo test", "test"), ("Run export IS_TURBOPACK_TEST=1", "test"), ("Fetch latest", "unknown"), ("Run connectivity tests (x)", "test"),
    ("Build wheels", "unknown"), (None, "unknown")])
def test_step_kind(step, kind):
    assert labels.step_kind(step) == kind


def test_flaky_requires_later_pass_of_same_job():
    jobs = [job(1, "a", 1, "failure"), job(2, "a", 2, "failure"), job(3, "a", 3, "success"),
            job(4, "b", 1, "success"), job(5, "b", 2, "failure"), job(6, "c", 1, "failure"), job(7, "d", 1, "success")]
    assert [j["id"] for j in labels.flaky_failures(jobs)] == [1, 2]


def test_bug_candidates():
    before = [job(1, "a", 1, "failure"), job(2, "a", 2, "failure"), job(3, "b", 1, "failure"), job(4, "b", 2, "success"),
              job(5, "c", 1, "failure"), job(6, "d", 1, "failure")]
    after = [job(11, "a", 1, "success"), job(12, "b", 1, "success"), job(13, "c", 1, "skipped"),
             job(14, "d", 1, "failure"), job(15, "d", 2, "success")]
    assert [(j["id"], n) for j, n in labels.bug_candidates(before, after)] == [(2, 2)]


def test_next_run_pairs():
    ids = lambda rs: [(a["id"], b["id"]) for a, b in labels.next_run_pairs(rs)]
    day = "2026-12-0{}T00:00:00Z".format
    assert ids([run(3, "success", "z", day(3)), run(1, "failure", "x", day(1)), run(2, "failure", "y", day(2))]) == [(2, 3)]
    assert ids([run(1, "failure", "x"), run(2, "success", "x", day(2))]) == []
    assert ids([run(1, "failure", "x"), run(2, "success", "y", day(2), head_repo=8)]) == []
    assert ids([run(1, "failure", "x"), run(2, "success", "y", day(9))]) == []
    assert ids([run(1, "failure", "x", event="push"), run(2, "success", "y", day(2), event="push")]) == []


def test_sample_does_not_change_when_the_window_moves():
    day = lambda i: f"2026-10-{1 + i // 10:02d}T00:00:00Z"
    pairs = [(run(i, "failure", "x", day(i)), run(1000 + i, "success", "y", day(i))) for i in range(280)]
    ids = lambda ps: {a["id"] for a, _ in ps}
    full = ids(labels.sample_pairs(pairs, 5))
    whole_weeks = [p for p in pairs if labels.week(p[0]["created_at"]) > labels.week("2026-10-07")]
    assert ids(labels.sample_pairs(whole_weeks[::-1], 5)) == full & ids(whole_weeks)
    assert len(full) in (20, 25)


def test_signature():
    log = ("2026-12-01T00:00:00.1Z ##[error]Process completed with exit code 1.\r\n"
           "2026-12-01T00:00:01.1Z ##[error]Failed to pull abcdef123456 after 3 tries\r\n")
    assert labels.signature(log) == "Failed to pull <hex> after <n> tries"
    assert labels.signature("##[error]Process completed with exit code 101.") is None


def test_grouping():
    g = labels.group([
        fail(1), fail(2), fail(3, step="other"),                                   # same run and step
        fail(4, 4, sig="S"), fail(5, 5, sig="S", at="2026-12-01T05:00:00Z"),       # same outage
        fail(6, 6, sig="S", at="2026-12-01T12:00:00Z"), fail(7, 7, sig="S", repo="o/x"),
        fail(8, 8, label="bug_candidate"), fail(9, 9, label="bug_candidate"), fail(10, 10)])
    assert g[1] == g[2] != g[3]
    assert g[4] == g[5] and len({g[4], g[6], g[7]}) == 3
    assert g[8] == g[9] != g[10]


class Reply:
    def __init__(self, status=200, body=None, headers=None, chunks=()):
        self.status_code, self._body, self.headers, self.history, self._chunks = status, body, headers or {}, [], chunks

    def json(self):
        return self._body

    def iter_content(self, _):
        return iter(self._chunks)

    def close(self):
        pass


def client(monkeypatch, handler):
    gh = GitHub("x")
    monkeypatch.setattr(gh, "_session", lambda: type("S", (), {"get": staticmethod(handler)}))
    monkeypatch.setattr("collector.github.time.sleep", lambda s: None)
    return gh


def test_jobs_fall_back_to_smaller_pages_without_duplicates(monkeypatch):
    def get(url, params, **_):
        size, page = params["per_page"], params["page"]
        if size == 30 and page == 2:
            return Reply(502)
        return Reply(body={"total_count": 60, "jobs": list(range(60))[(page - 1) * size:page * size]})
    assert client(monkeypatch, get).jobs("o/r", 1) == list(range(60))


def test_missing_log_and_retry(monkeypatch):
    with pytest.raises(GitHubError) as e:
        client(monkeypatch, lambda *a, **k: Reply(404)).log("o/r", 1, 10, 10)
    assert e.value.status == 404
    seq = iter([Reply(500), Reply(429, headers={"Retry-After": "0"}), Reply(chunks=[b"ok"])])
    assert client(monkeypatch, lambda *a, **k: next(seq)).log("o/r", 1, 10, 10) == (b"ok", 2)


@pytest.mark.parametrize("n", [1, 7, 64])
def test_long_log_keeps_both_ends(monkeypatch, n):
    data = bytes(range(65, 91)) * 4
    chunks = [data[i:i + n] for i in range(0, len(data), n)]
    out, size = client(monkeypatch, lambda *a, **k: Reply(chunks=chunks)).log("o/r", 1, 10, 20)
    assert size == 104 and out.startswith(data[:10] + b"\n[") and out.endswith(b"]\n" + data[-20:])
    assert client(monkeypatch, lambda *a, **k: Reply(chunks=chunks)).log("o/r", 1, 60, 44) == (data, 104)


def test_window_splits_and_reads_past_short_pages():
    class Fake:
        def runs_page(self, repo, status, start, end, page):
            hours = (dt.datetime.fromisoformat(end) - dt.datetime.fromisoformat(start)).total_seconds() / 3600
            if hours > 13:
                return {"total_count": 1500, "workflow_runs": []}
            return {"total_count": 250, "workflow_runs": [] if page == 2 else [(start, page)]}
    start = dt.datetime(2026, 12, 1)
    total, runs = cli.list_window(Fake(), "o/r", "success", start, start + dt.timedelta(hours=23, minutes=59, seconds=59))
    assert total == 500 and [p for _, p in runs] == [1, 3, 1, 3] and len({s for s, _ in runs}) == 2


class FakeGitHub:
    calls = 0

    def __init__(self):
        self.log_calls = []

    def runs_page(self, repo, status, start, end, page):
        base = dict(workflow_id=1, name="CI", event="pull_request", head_repository={"id": 9})
        ok = [dict(base, id=1, head_branch="x", head_sha="a", run_attempt=2, conclusion="success", created_at="2026-12-01T01:00:00Z"),
              dict(base, id=4, head_branch="w", head_sha="d", run_attempt=2, conclusion="success", created_at="2026-12-01T04:00:00Z"),
              dict(base, id=3, head_branch="y", head_sha="c", run_attempt=1, conclusion="success", created_at="2026-12-01T03:00:00Z")]
        bad = [dict(base, id=2, head_branch="y", head_sha="b", run_attempt=1, conclusion="failure", created_at="2026-12-01T02:00:00Z")]
        rows = ok if status == "success" else bad
        return {"total_count": len(rows), "workflow_runs": rows}

    def attempt_conclusion(self, repo, run_id, attempt):
        return "action_required" if run_id == 4 else "failure"

    def jobs(self, repo, run_id):
        assert run_id != 4, "approval-only reruns should be skipped"
        return {1: [job(10, "t", 1, "failure"), job(11, "t", 2, "success")], 2: [job(20, "t", 1, "failure")],
                3: [job(30, "t", 1, "success")]}[run_id]

    def log(self, repo, job_id, head, tail):
        self.log_calls.append(job_id)
        if job_id == 20 and self.log_calls.count(20) == 1:
            raise GitHubError(500, "log")
        return b"##[error]Something specific broke", 33


def test_end_to_end_resume_and_review(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    gh, st, day = FakeGitHub(), Store(tmp_path), dt.date(2026, 12, 1)
    with ThreadPoolExecutor(2) as pool:
        for _ in range(3):
            cli.discover(gh, st, pool, ["o/r"], [day])
            cli.find_failures(gh, st, pool, ["o/r"], day, day, 10)
            cli.fetch_logs(gh, st, pool, 1e9)
            cli.regroup(st)
    rows = st.rows("SELECT * FROM failures ORDER BY job_id")
    assert [(r["job_id"], r["label"], r["log_status"]) for r in rows] == [(10, "flaky", "ok"), (20, "bug_candidate", "ok")]
    assert sorted(gh.log_calls) == [10, 20, 20]
    assert gzip.decompress((tmp_path / rows[0]["log_path"]).read_bytes()).startswith(b"##[error]")
    out = tmp_path / "review.csv"
    cli.export_review(st, 5, tmp_path / "none.csv", "2099-01-01")
    assert len((tmp_path / "none.csv").read_text(encoding="utf-8-sig").splitlines()) == 1
    cli.export_review(st, 5, out)
    assert len(list(csv.DictReader(out.open(encoding="utf-8-sig")))) == 1  # same outage signature, so one group
    with pytest.raises(FileExistsError):
        cli.export_review(st, 5, out)


def test_short_listing_is_not_marked_complete(tmp_path, capsys):
    from concurrent.futures import ThreadPoolExecutor
    gh, st = FakeGitHub(), Store(tmp_path)
    gh.runs_page = lambda *a: {"total_count": 50, "workflow_runs": []}
    with ThreadPoolExecutor(1) as pool:
        cli.discover(gh, st, pool, ["o/r"], [dt.date(2026, 12, 1)])
    assert st.rows("SELECT * FROM windows") == [] and "0 of 50" in capsys.readouterr().out
    gh.runs_page = lambda *a: {"total_count": 0, "workflow_runs": []}
    with ThreadPoolExecutor(1) as pool:
        cli.discover(gh, st, pool, ["o/r"], [dt.date(2026, 12, 1)])
    cli.stats(st)
    assert "suspicious" in capsys.readouterr().out


def test_storage_limit_stops_downloads(tmp_path):
    st = Store(tmp_path)
    cli.add_failure(st, "o/r", 1, job(1, "t", 1, "failure"), "flaky", None)
    gh = FakeGitHub()
    cli.fetch_logs(gh, st, None, 0)
    assert gh.log_calls == []
