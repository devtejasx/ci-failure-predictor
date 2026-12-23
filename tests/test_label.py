import pytest
from fastapi.testclient import TestClient

from predictor import label


@pytest.fixture
def sheet(tmp_path, monkeypatch):
    path = tmp_path / "review.csv"
    label.write(path, [dict(job_id=str(i), repo="a/b", job="tëst", failed_step="run", auto_label=a, url="u", log_tail="'x\ny", true_class="", notes="keep")
                       for i, a in enumerate(["flaky", "flaky", "bug_candidate"])])
    monkeypatch.setenv("REVIEW_CSV", str(path))
    return path


def test_saving_changes_only_that_label(sheet):
    c, before = TestClient(label.app), label.read(sheet)
    assert c.post("/rows/1", json={"true_class": "bug"}).status_code == 200
    before[1]["true_class"] = "bug"
    assert label.read(sheet) == before and not sheet.with_suffix(".tmp").exists()
    assert c.post("/rows/1", json={"true_class": "other"}).status_code == 422
    assert c.post("/rows/9", json={"true_class": "bug"}).status_code == 404


def test_page_hides_the_automatic_label(sheet):
    c = TestClient(label.app)
    assert "auto_label" not in c.get("/rows").json()[0] and "auto_label" not in c.get("/").text


def test_open_sheet_is_reported(sheet, monkeypatch):
    def locked(*a):
        raise PermissionError
    monkeypatch.setattr(label.os, "replace", locked)
    r = TestClient(label.app).post("/rows/0", json={"true_class": "bug"})
    assert r.status_code == 423 and label.read(sheet)[0]["true_class"] == ""


def test_score():
    rows = [dict(auto_label=a, true_class=t, guess=g) for a, t, g in [
        ("flaky", "infrastructure", "infrastructure"), ("flaky", "bug", "flaky test"), ("flaky", "flaky", None),
        ("bug_candidate", "bug", "real bug"), ("bug_candidate", "", "real bug")]]
    s = label.score(rows, lambda r: r["guess"])
    assert (s["labelled"], s["total"]) == (4, 5)
    assert s["auto"] == {"flaky": [2, 3], "bug_candidate": [1, 1]}
    assert s["cause"] == {"infrastructure": [1, 1], "flaky test": [0, 1], "no guess": [0, 1], "real bug": [1, 1]}
