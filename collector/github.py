"""Read-only GitHub Actions client: GET requests only."""
import os
import subprocess
import threading
import time

import requests

API = "https://api.github.com"
JOB_PAGE_SIZES = (30, 10)  # large runs return 502, after a 10s wait, when a page is too big


class GitHubError(Exception):
    def __init__(self, status, path):
        super().__init__(f"HTTP {status} for {path}")
        self.status = status


def get_token():
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token
    return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()


class GitHub:
    def __init__(self, token, reserve=200):
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-failure-collector",
        }
        self._reserve = reserve  # leave some of the hourly quota for the user's other tools
        self._local = threading.local()
        self._lock = threading.Lock()
        self._resume_at = 0.0
        self.calls = 0

    def _session(self):
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(self._headers)
        return self._local.session

    def _pause_until(self, when, why):
        with self._lock:
            if when > self._resume_at:
                self._resume_at = when
                print(f"  pausing {max(0, when - time.time()):.0f}s: {why}", flush=True)

    def _get(self, path, params=None, stream=False, retry_5xx=2):
        attempt = 0
        while True:
            wait = self._resume_at - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                r = self._session().get(API + path, params=params, timeout=(10, 40), stream=stream)
            except requests.RequestException:
                attempt += 1
                if attempt > 3:
                    raise GitHubError(0, path) from None
                time.sleep(2**attempt)
                continue
            with self._lock:
                self.calls += 1
            # Log downloads redirect to blob storage, so quota headers live on the first hop.
            quota = (r.history[0] if r.history else r).headers
            remaining = int(quota.get("X-RateLimit-Remaining", 10**6))
            reset = float(quota.get("X-RateLimit-Reset", 0)) + 2
            if r.status_code in (403, 429):
                r.close()
                if "Retry-After" in quota:
                    self._pause_until(time.time() + int(quota["Retry-After"]) + 1, "secondary rate limit")
                    continue
                if remaining == 0:
                    self._pause_until(reset, "hourly quota used")
                    continue
                attempt += 1
                if r.status_code == 429 and attempt <= 3:
                    self._pause_until(time.time() + 60, "rate limited")
                    continue
                raise GitHubError(r.status_code, path)
            if remaining <= self._reserve:
                self._pause_until(reset, "keeping quota in reserve")
            if r.status_code >= 500 and attempt < retry_5xx:
                r.close()
                attempt += 1
                time.sleep(2**attempt)
                continue
            if r.status_code >= 400:
                r.close()
                raise GitHubError(r.status_code, path)
            return r

    def runs_page(self, repo, status, start, end, page):
        return self._get(
            f"/repos/{repo}/actions/runs",
            {"status": status, "created": f"{start}..{end}", "per_page": 100, "page": page},
        ).json()

    def attempt_conclusion(self, repo, run_id, attempt):
        return self._get(f"/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}").json()["conclusion"]

    def jobs(self, repo, run_id):
        """Every job from every attempt of a run."""
        path = f"/repos/{repo}/actions/runs/{run_id}/jobs"
        for size in JOB_PAGE_SIZES:
            try:
                jobs, page = [], 1
                while True:
                    d = self._get(path, {"filter": "all", "per_page": size, "page": page}, retry_5xx=0).json()
                    jobs += d["jobs"]
                    if not d["jobs"] or len(jobs) >= d["total_count"]:
                        return jobs
                    page += 1
            except GitHubError as e:
                if e.status < 500 or size == JOB_PAGE_SIZES[-1]:
                    raise

    def log(self, repo, job_id, head, tail):
        """Return (bytes, original size). Huge logs keep only their first and last parts."""
        for attempt in range(3):
            r = self._get(f"/repos/{repo}/actions/jobs/{job_id}/logs", stream=True)
            first, last, size = bytearray(), bytearray(), 0
            try:
                for chunk in r.iter_content(1 << 16):
                    size += len(chunk)
                    room = head - len(first)
                    if room > 0:
                        first += chunk[:room]
                        chunk = chunk[room:]
                    last += chunk
                    if len(last) > 2 * tail:
                        del last[:-tail]
            except requests.RequestException:
                if attempt == 2:
                    raise GitHubError(0, f"log {job_id}") from None
                continue
            finally:
                r.close()
            if size > head + tail:
                del last[:-tail]
                return bytes(first) + b"\n[... log truncated by collector ...]\n" + bytes(last), size
            return bytes(first + last), size
