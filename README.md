# CI failure predictor

A CI job failed. **Will it pass if you just rerun it, or is the code really broken?**
This project collects real failures from GitHub Actions, trains models to answer that, and serves the best one through an
API and a GitHub Action.

**Results so far** (six weeks of data; tested on 755 later incidents the model never saw). Full report:
[reports/RESULTS.md](reports/RESULTS.md)

| Model | AUC (0.5 is guessing) |
|---|---|
| Keyword rules | 0.61 |
| Job history only, never reads the log | 0.63 |
| **Deployed: TF-IDF + logistic regression** | **0.80** (0.77 to 0.83) |

| The tool says | How often | Would have passed on a rerun |
|---|---|---|
| Rerun it | 11% | 71% |
| Unsure | 51% | 42% |
| Investigate | 38% | 9% |

On pull requests alone the AUC is 0.78, so it is not just spotting which failures came from a pull request. On a repo it
was not trained on, it drops to between 0.64 and 0.77. Collection is still running, and these numbers will be replaced by
a run on the full 88 days.

## Why "will it pass on a rerun?"

People disagree about what "flaky" means, but GitHub's history records what happened after each failure:

| Outcome | What happened | Trust |
|---|---|---|
| Passes on rerun | The job failed, then passed in a later attempt on the same commit | Strong |
| Needed a new commit | A PR job failed, then passed in the next run on a new commit | Weaker: it may be a flake nobody reran |

So thousands of examples need no hand-labelling. The likely cause (infrastructure, flaky test or real bug) that the tool
shows is a rule on top of the prediction. It has not been measured yet: that needs hand-labelled failures (see below).

## How it works

```
GitHub Actions history -> collector -> excerpt + features -> model -> API / GitHub Action
                          SQLite,       ~100 lines out         calibrated chance,
                          gzip logs     of thousands           "unsure" allowed
```

Decisions that matter:

- **Split by time, with a one-day gap.** Random splits put near-identical logs from one outage on both sides.
- **Count incidents, not jobs.** One outage can break 30 jobs. Related failures share a group, get one vote between them,
  and never straddle a split. Confidence intervals resample whole incidents.
- **Undo the sampling.** Every rerun is checked, but only up to 40 fixed failures per repo and week. Weights restore the
  real ratio, otherwise the probabilities would be wrong.
- **Unequal costs.** Calling a real bug "just rerun it" is the expensive mistake, so the threshold allows about 5% of
  those on validation data. In between, the model says it is unsure.
- **Baselines meant to embarrass the model.** "Job history only" never reads the log. If it ties with the model, the
  model has learned which jobs are flaky and not what failures look like.
- **Remove identity.** Hashes, ids, dates and attempt numbers are masked before training.

## Run it

```
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt        # Linux and macOS: .venv/bin/pip

python -m collector collect                              # about 10 hours for 88 days; safe to stop and resume
python -m predictor.train --transformer --llm qwen2.5:3b # writes models/ and reports/
python -m uvicorn predictor.serve:app                    # POST /predict
python -m predictor.ci --repo OWNER/NAME --run RUN_ID    # explain a real failed run; posts nothing
python -m pytest -q
```

The collector uses `GITHUB_TOKEN` or your `gh` login and only sends GET requests. It pauses near the hourly quota and
stops at 3 GB of logs, or when under 5 GB of disk is free. Do not run two collectors on one data folder.

Send the API the whole log, plus `job`, `step`, `seconds` and `repo` if you have them. The model saw full logs in
training, so it is less reliable on short snippets.

## GitHub Action

```yaml
on:
  workflow_run:
    workflows: [CI]
    types: [completed]
permissions:
  actions: read
  pull-requests: write
jobs:
  explain:
    if: github.event.workflow_run.conclusion == 'failure'
    runs-on: ubuntu-latest
    steps:
      - uses: devtejasx/ci-failure-predictor@main
```

It writes a job summary and keeps one comment on the PR up to date. PRs from forks get only the summary. Log text is
untrusted, so it is escaped before it reaches a comment.

## Hand-labelling

```
python -m collector review -n 100 --since 2026-10-23 --until 2026-11-08   # writes review.csv, one failure per incident
python -m uvicorn predictor.label:app --port 8010                         # label them at http://localhost:8010
python -m predictor.label --model PATH                                    # score the tool against your labels
```

Each failure gets `infrastructure`, `flaky` or `bug`. The score shows how often the automatic outcomes and the likely
causes are right. Keep the dates inside the model's test period, so it is judged on failures it has not seen. The page hides the
automatic outcome, because seeing it would bias the person labelling.

## Limits

- Failures that nobody reran or fixed are never seen, so this is not a random sample of all failures.
- "Needed a new commit" includes some flakes that happened to go away. This makes scores look worse than they are.
- Some reruns pass because something outside the code changed, such as an approved screenshot.
- It reads the log but not the code change, which would probably help.
- It is trained on a few large open-source projects. See the unseen-repo scores before using it elsewhere.
- GitHub deletes logs after at most 90 days for public repos. Raw logs can contain names and emails, so `data/` is
  git-ignored.
