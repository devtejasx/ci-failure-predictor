# Results

Generated 2026-12-24 00:24 by `python -m predictor.train`.

**Question:** will this failed job pass if it is simply rerun on the same commit?

- Train: 3776 failures, 2042 incidents, 2651 passed on rerun / 1125 needed a new commit, 2026-09-25 to 2026-10-16
- Validation: 832 failures, 433 incidents, 590 passed on rerun / 242 needed a new commit, 2026-10-18 to 2026-10-22
- Test: 1420 failures, 755 incidents, 807 passed on rerun / 613 needed a new commit, 2026-10-23 to 2026-11-07

Each incident counts once, however many jobs it broke. Brackets are 95% intervals from resampling incidents.

| Model | AUC | AUC within a repo | Rerunnable failures caught | Real failures wrongly called rerunnable | Calibration error |
|---|---|---|---|---|---|
| Base rate | 0.50 (0.50 to 0.50) | 0.50 (0.50 to 0.50) | 0% (0% to 0%) | 0% (0% to 0%) | 0.10 |
| Keyword rules | 0.61 (0.58 to 0.65) | 0.67 (0.64 to 0.70) | 0% (0% to 0%) | 0% (0% to 0%) | 0.09 |
| Job history only | 0.63 (0.60 to 0.66) | 0.65 (0.61 to 0.67) | 22% (18% to 25%) | 5% (3% to 7%) | 0.12 |
| TF-IDF + logistic regression **(deployed)** | 0.80 (0.77 to 0.83) | 0.79 (0.76 to 0.83) | 24% (20% to 28%) | 5% (2% to 7%) | 0.08 |
| TF-IDF + XGBoost | 0.79 (0.76 to 0.83) | 0.80 (0.76 to 0.83) | 22% (18% to 25%) | 3% (1% to 4%) | 0.08 |
| Log text + job history | 0.78 (0.74 to 0.81) | 0.78 (0.75 to 0.82) | 23% (19% to 27%) | 2% (1% to 4%) | 0.06 |

Thresholds were set on validation data so that at most 5% of real failures would be called rerunnable. AUC 0.5 is guessing and 1.0 is perfect. The deployed model is the one with the best validation AUC, chosen before looking at the test set.

![ROC and calibration](results.png)

## Does it beat the simple options?

- Deployed model vs Keyword rules: AUC +0.18 (+0.14 to +0.22), clear gain.
- Deployed model vs Job history only: AUC +0.17 (+0.13 to +0.21), clear gain.
- Deployed model vs TF-IDF + XGBoost: AUC +0.00 (-0.02 to +0.03), no clear difference.
- Deployed model vs Log text + job history: AUC +0.02 (+0.01 to +0.04), clear gain.

## On a repo it has never seen

TF-IDF + logistic regression, trained without that repo:

- astral-sh/uv: AUC 0.77 (0.69 to 0.84)
- microsoft/vscode: AUC 0.70 (0.63 to 0.77)
- vercel/next.js: AUC 0.64 (0.58 to 0.70)

## What the model looks at

Strongest words in the logistic regression.

- Points to **rerun**: `network/timeout-like lines`, `url`, `python`, `github.com`, `download`, `install`, `url github.com`, `job minutes`, `should`, `for url`, `failures to`, `timed`, `chat/aicustomizations/customizationmigrationdashboard/migrati`, `timed out`, `use cache`
- Points to **real failure**: `px`, `undefined`, `checked`, `property`, `next-test-passed-test-prod-react--0-0-`, `next-test-passed-test-prod-react--0-0- id`, `ai`, `v0.0.0`, `ts0`, `error ts0`, `not function`, `failure-like lines`, `centeroffset`, `node`, `checking`
