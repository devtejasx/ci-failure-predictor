"""Zero-training baseline: ask a local Ollama model. Logs never leave this machine."""
import json

import numpy as np
import requests

from .models import logit

PROMPT = """A CI job failed. Decide whether simply rerunning it on the same code would make it pass.
Rerunning helps with flaky tests, timeouts, network and machine problems. It does not help when the code change is broken.

Job: {name}
Failed step: {step}
End of the log:
---
{log}
---
Reply with JSON only: {{"percent_chance_rerun_passes": <integer 0-100>}}"""


def ask(row, model, url="http://localhost:11434", chars=4000):
    r = requests.post(f"{url}/api/generate", timeout=300, json={
        "model": model, "stream": False, "format": "json", "options": {"temperature": 0, "num_predict": 40, "num_ctx": 4096},
        "prompt": PROMPT.format(name=row["name"], step=row["step"], log=row["excerpt"][-chars:])})
    r.raise_for_status()
    try:
        return min(max(float(json.loads(r.json()["response"])["percent_chance_rerun_passes"]), 0), 100) / 100
    except (ValueError, KeyError, TypeError):
        return None


def scores(rows, model):
    out = []
    for i, r in enumerate(rows, 1):
        out.append(ask(r, model))
        if i % 20 == 0:
            print(f"    {model}: {i}/{len(rows)}", flush=True)
    bad = sum(p is None for p in out)
    return logit(np.array([0.5 if p is None else p for p in out])), bad
