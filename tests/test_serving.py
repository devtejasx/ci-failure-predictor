import joblib
import pytest
from fastapi.testclient import TestClient

from predictor import ci, data, models, predict, serve
from tests.test_predictor import row


@pytest.fixture(autouse=True)
def tiny_model(tmp_path, monkeypatch):
    rows = [row(i, 1, y=i % 2) for i in range(80)]
    w = data.weights(rows)
    cal = models.Calibrated(models.Linear().fit(rows, w)).calibrate(rows, w)
    path = tmp_path / "m.joblib"
    joblib.dump(dict(model=cal, high=0.8, low=0.2, name="tiny", trained="now", provisional=True), path)
    bundle = joblib.load(path)
    monkeypatch.setattr(predict, "load", lambda *a: bundle)


FLAKY = "network timeout reset\n##[error]Process completed with exit code 1."
REAL = "assertion mismatch expected value\n##[error]Process completed with exit code 1."


def test_api():
    c = TestClient(serve.app)
    assert c.get("/health").json()["status"] == "ok"
    a = c.post("/predict", json={"log": FLAKY}).json()
    b = c.post("/predict", json={"log": REAL}).json()
    assert (a["verdict"], a["likely_cause"], a["evidence"]) == ("rerun", "infrastructure", ["network timeout reset"])
    assert (b["verdict"], b["likely_cause"], b["evidence"]) == ("investigate", "real bug", ["assertion mismatch expected value"])
    assert b["reasons"][0]["effect"] < 0
    assert c.post("/predict", json={"log": ""}).status_code == 422
    assert c.post("/predict", json={"log": "\n"}).status_code == 200


def test_comment_cannot_be_hijacked_by_log_text():
    r = predict.predict("network timeout reset @everyone `x` | <img src=x>\r[a](http://evil)")
    body = ci.markdown([("job | `name`\n# big", r)], 3)
    table = [l for l in body.split("\n") if l.startswith("| `")]
    assert len(table) == 1 and table[0].count("|") == 6 and table[0].count("`") == 4
    assert "@everyone" not in body and "Showing 1 of 3" in body


class Resp:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body

    def raise_for_status(self):
        pass


@pytest.mark.parametrize("comments,expected", [
    ([], "post"), ([{"body": ci.MARKER, "url": "u", "user": {"type": "Bot"}}], "patch"),
    ([{"body": ci.MARKER, "url": "u", "user": {"type": "User"}}], "post")])
def test_comment_updates_only_its_own(monkeypatch, comments, expected):
    calls = []
    s = type("S", (), {"headers": {}, "get": lambda self, *a, **k: Resp(comments),
                       "post": lambda self, *a, **k: calls.append("post") or Resp({}),
                       "patch": lambda self, *a, **k: calls.append("patch") or Resp({})})
    monkeypatch.setattr(ci.requests, "Session", s)
    ci.comment("t", "o/r", 1, "hi")
    assert calls == [expected]


def test_explain_uses_last_attempt_and_skips_summary_jobs():
    def job(id, name, attempt, conclusion="failure"):
        return dict(id=id, name=name, run_attempt=attempt, conclusion=conclusion, steps=[],
                    started_at="2026-12-01T00:00:00Z", completed_at="2026-12-01T00:01:00Z")
    gh = type("G", (), {"jobs": lambda s, *a: [job(1, "t", 1), job(2, "t", 2), job(3, "CI passed", 2), job(4, "u", 2, "success")],
                        "log": lambda s, repo, i, *a: (FLAKY.encode(), 1)})()
    results, total = ci.explain(gh, "o/r", 1)
    assert [n for n, _ in results] == ["t"] and total == 1
    assert "No failed job" in ci.markdown([], 0)
