import functools
import json
import sys

import joblib
import pytest

from predictor import data, metrics, train
from tests.test_predictor import row


class Broken:
    def __init__(self, error):
        self.error = error

    def fit(self, rows, w):
        raise self.error


@pytest.fixture
def run(tmp_path, monkeypatch):
    rows = [row(i, 1 + i // 9, y=(i * 7) % 3 % 2) for i in range(270)]
    monkeypatch.setattr(data, "load", lambda root: rows)
    monkeypatch.setattr(metrics, "bootstrap", functools.partial(metrics.bootstrap, n=20))
    monkeypatch.setattr(sys, "argv", ["train", "--transformer", "--out", str(tmp_path)])
    return tmp_path


def test_a_transformer_crash_still_saves_the_model_and_report(run, monkeypatch, capsys):
    monkeypatch.setattr(train, "Transformer", lambda: Broken(RuntimeError("not enough memory")))
    train.main()
    assert "skipped: not enough memory" in capsys.readouterr().out
    m = json.loads((run / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert train.TRANSFORMER not in m["models"] and set(train.DEPLOYABLE) <= set(m["models"])
    assert "transformer" not in (run / "reports" / "RESULTS.md").read_text(encoding="utf-8")
    assert joblib.load(run / "models" / "model.joblib")["name"] in train.DEPLOYABLE


def test_a_crash_in_a_main_model_is_not_hidden(run, monkeypatch):
    monkeypatch.setattr(train, "Linear", lambda: Broken(RuntimeError("bug")))
    with pytest.raises(RuntimeError, match="bug"):
        train.main()
    assert not (run / "models" / "model.joblib").exists()
