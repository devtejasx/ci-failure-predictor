"""Explain the failed jobs of one GitHub Actions run, for use in a workflow or from a terminal."""
import argparse
import os
import re

import requests

from collector.github import API, GitHub, GitHubError, get_token
from collector.labels import failed_step, is_summary, ts

from .predict import predict

MARKER = "<!-- ci-failure-predictor -->"
TITLE = {"rerun": "Rerun it", "investigate": "Investigate", "unsure": "Unsure"}


def inline(s):
    """Log text is untrusted: keep it on one line, inside code formatting, and unable to mention anyone."""
    return "`" + re.sub(r"[`|\r\n\t]+", " ", s).strip()[:160].replace("@", "@\u200b") + "`"


def explain(gh, repo, run_id, limit=10):
    jobs = gh.jobs(repo, run_id)
    last = max((j["run_attempt"] for j in jobs), default=1)
    failed = [j for j in jobs if j["conclusion"] == "failure" and j["run_attempt"] == last and not is_summary(j["name"], failed_step(j))]
    out = []
    for j in failed[:limit]:
        try:
            log, _ = gh.log(repo, j["id"], 200_000, 2_000_000)
        except GitHubError:
            continue
        seconds = ts(j["completed_at"]) - ts(j["started_at"])
        out.append((j["name"], predict(log.decode("utf-8", "replace"), j["name"], failed_step(j), seconds, repo)))
    return out, len(failed)


def markdown(results, total):
    if not results:
        return f"{MARKER}\n### CI failure prediction\n\nNo failed job with a readable log was found."
    L = [MARKER, "### CI failure prediction", "", "| Job | Suggestion | Chance a rerun passes | Likely cause | Evidence |", "|---|---|---|---|---|"]
    for name, r in results:
        L.append(f"| {inline(name)} | **{TITLE[r['verdict']]}** | {100 * r['chance_rerun_passes']:.0f}% | {r['likely_cause'] or 'unclear'} | {inline(r['evidence'][-1]) if r['evidence'] else ''} |")
    if total > len(results):
        L += ["", f"Showing {len(results)} of {total} failed jobs."]
    return "\n".join(L + ["", "_A statistical guess from the log. It can be wrong._"])


def comment(token, repo, pr, body):
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    url, old, page = f"{API}/repos/{repo}/issues/{pr}/comments", None, 1
    while old is None:
        r = s.get(url, params={"per_page": 100, "page": page}, timeout=30)
        r.raise_for_status()
        old = next((c for c in r.json() if c["body"].startswith(MARKER) and c["user"]["type"] == "Bot"), None)
        if len(r.json()) < 100:
            break
        page += 1
    r = s.patch(old["url"], json={"body": body}, timeout=30) if old else s.post(url, json={"body": body}, timeout=30)
    r.raise_for_status()


def main():
    p = argparse.ArgumentParser(prog="predictor.ci")
    p.add_argument("--repo", required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--pr", type=int, help="post or update a comment on this pull request (default: only print)")
    a = p.parse_args()
    token = get_token()
    body = markdown(*explain(GitHub(token), a.repo, a.run))
    print(body)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(body + "\n")
    if a.pr:
        comment(token, a.repo, a.pr, body)


if __name__ == "__main__":
    main()
