import numpy as np
import pytest

from predictor import data, metrics, models, text


def test_excerpt_finds_error_and_drops_cleanup():
    log = "\n".join(["2026-12-01T00:00:00.1Z \x1b[31mTest foo failed: boom\x1b[0m"] + [f"line {i}" for i in range(200)]
                    + ["connection reset by peer", "##[error]Process completed with exit code 1.", "##[error]second", "Post cleanup failed"])
    out = text.failure_excerpt(log).split("\n")
    assert out[0] == "Test foo failed: boom" and out[-3:] == ["connection reset by peer", "##[error]Process completed with exit code 1.", "##[error]second"]
    assert "line 150" not in out and "line 199" in out
    assert text.failure_excerpt("") == "" and text.failure_excerpt("only line") == "only line"


def test_normalize_hides_run_identity_but_keeps_meaning():
    f = text.normalize
    assert f("sha 046944034292b5479b4e9a50 attempt1 port 5123") == "sha <id> attempt0 port 0"
    assert f("attempt1") == f("attempt2")
    assert f("exit code 137") != f("exit code 1") and "status FAD_num" in f("status 503")
    assert "secret" not in f("https://x.dev/a/secret?id=1") and "x.dev" in f("https://x.dev/a/secret?id=1")
    assert f("defaced facade") == "defaced facade"


def test_symptoms_ignore_debug_lines_and_settings():
    assert text.symptoms("DEBUG connect timeout of 10s\nTIMEOUT: 30\nread ECONNRESET\nall good\n  timedOut: false,") == ["read ECONNRESET"]


def row(i, day, y=1, group=None, **kw):
    doc = "network timeout reset" if y else "assertion mismatch expected value"
    r = dict(job_id=i, started_at=f"2026-10-{day:02d}T00:00:00Z", group_id=group or i, y=y, repo="o/r", sampling=1.0, name="t",
             step="s", excerpt=doc, doc=doc + f" w{i % 7}x", num=[1, 1, 1, 1, 1])
    return {**r, **kw}


def test_split_is_ordered_gapped_and_group_safe():
    rows = [row(i, 1 + i // 4) for i in range(120)]
    rows[70]["group_id"] = rows[119]["group_id"] = rows[0]["group_id"]
    tr, va, te = data.time_split(rows)
    g = [{r["group_id"] for r in p} for p in (tr, va, te)]
    assert tr and va and te and not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2])
    day = lambda r: int(r["started_at"][8:10])
    assert min(map(day, va)) - max(map(day, tr)) >= 2 and min(map(day, te)) - max(map(day, va)) >= 2


def test_fix_sampling_weights_are_per_repo_and_week(tmp_path):
    from collector.store import Store
    st = Store(tmp_path)
    base = dict(repo="o/r", workflow_id=1, workflow="CI", event="pull_request", head_repo=9, attempts=1)
    for i in range(6):
        day = "2026-10-07" if i < 4 else "2026-10-21"
        st.upsert("runs", dict(base, id=2 * i, branch=f"b{i}", sha="a", conclusion="failure", created_at=f"{day}T01:00:00Z"))
        st.upsert("runs", dict(base, id=2 * i + 1, branch=f"b{i}", sha="b", conclusion="success", created_at=f"{day}T02:00:00Z"))
    for i in (0, 8, 10):
        st.upsert("checked", dict(kind="fix", run_id=i, error=None))
    w = data.fix_sampling_weights(st.db)
    assert sorted(w.values()) == [1.0, 4.0]


def test_weights_count_incidents_once():
    w = data.weights([row(1, 1, group=5), row(2, 1, group=5), row(3, 1, y=0, sampling=4.0)])
    assert w.tolist() == [0.5, 0.5, 4.0]


def test_threshold_respects_miss_limit():
    y, p, w = np.r_[np.ones(50), np.zeros(100)], np.r_[np.linspace(.5, 1, 50), np.linspace(0, .8, 100)], np.ones(150)
    t = metrics.flaky_threshold(y, p, w, 0.05)
    assert (p[50:] >= t).sum() == 5
    assert metrics.flaky_threshold(np.array([1, 0]), np.array([.2, .9]), np.ones(2)) > .9


def test_within_repo_auc_ignores_repo_shortcut():
    repo = np.array(["a"] * 100 + ["b"] * 100)
    y = np.r_[np.ones(80), np.zeros(20), np.ones(20), np.zeros(80)]
    p = np.where(repo == "a", .9, .1)
    assert metrics.within_repo_auc(y, p, np.ones(200), repo) == 0.5


@pytest.mark.parametrize("cls", [models.Constant, models.Rules, models.JobHistory, models.Linear, models.Boosted, models.Combined])
def test_models_fit_calibrate_and_rank(cls):
    rows = [row(i, 1, y=i % 2) for i in range(80)]
    w = data.weights(rows)
    p = models.Calibrated(cls().fit(rows, w)).calibrate(rows, w).predict(rows)
    assert ((0 <= p) & (p <= 1)).all()
    if cls in (models.Rules, models.Linear, models.Boosted):
        assert p[1::2].min() > p[::2].max()


def test_combined_does_not_learn_from_an_incidents_own_outcome():
    rng = np.random.default_rng(0)
    rows = [row(i, 1, y=int(rng.random() < .5), name=f"job{chr(97 + i // 26)}{chr(97 + i % 26)}", doc=["alpha beta", "gamma delta", "omega sigma"][i % 3], num=[1] * 5) for i in range(200)]
    m = models.Combined().fit(rows, data.weights(rows))
    assert abs(m.model.coef_[0][-1]) < 1e-6  # every job is unique, so its history says nothing


def test_transformer_subset_limits_incidents_and_keeps_rare_class():
    rows = [row(i, 1, y=1, group=i // 10) for i in range(500)] + [row(1000 + i, 1, y=0) for i in range(20)]
    pick = models.Transformer(max_rows=60)._subset(rows)
    y = [rows[i]["y"] for i in pick]
    assert len(set(pick)) == 60 and y.count(0) == 20
    assert max(__import__("collections").Counter(rows[i]["group_id"] for i in pick).values()) <= 2


def test_linear_reasons():
    rows = [row(i, 1, y=i % 2) for i in range(80)]
    m = models.Linear().fit(rows, data.weights(rows))
    assert all(e > 0 for _, e in m.reasons(rows[1], 2)) and all(e < 0 for _, e in m.reasons(rows[0], 2))
