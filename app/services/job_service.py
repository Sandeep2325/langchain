"""Stage 3: job search behind a small provider interface.

`MockJobProvider` searches bundled sample listings so everything works offline.
A real provider (JSearch, Adzuna, ...) only needs `search()` and `get()`;
register it in `get_job_provider()` and set JOB_PROVIDER in .env.
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.config import get_settings

DATA_FILE = Path(__file__).parent.parent / "data" / "jobs.json"
SENIORITY = ["junior", "mid", "senior", "lead"]


class JobProvider(Protocol):
    name: str

    def search(self, query: str, location: str | None = None, remote_only: bool = False,
               seniority: str | None = None, limit: int = 5) -> list[dict]: ...

    def get(self, job_id: str) -> dict | None: ...


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9+#.]+", text.lower()) if len(w) > 1}


class MockJobProvider:
    name = "mock"

    def __init__(self, path: Path = DATA_FILE):
        self.jobs: list[dict] = json.loads(path.read_text())["jobs"]

    def search(self, query, location=None, remote_only=False, seniority=None, limit=5):
        q = _words(query)
        results = []
        for job in self.jobs:
            if remote_only and not job["remote"]:
                continue
            if location and location.lower() not in job["location"].lower() and not (
                job["remote"] and "remote" in location.lower()
            ):
                continue
            if seniority and job["seniority"] != seniority.lower():
                continue
            title, skills = _words(job["title"]), _words(" ".join(job["required_skills"] + job["nice_to_have"]))
            # Title matches count most, then skills, then the description.
            score = 3 * len(q & title) + 2 * len(q & skills) + 0.5 * len(q & _words(job["description"]))
            if q and score == 0:
                continue
            results.append((score, -job["posted_days_ago"], job))
        results.sort(key=lambda r: (r[0], r[1]), reverse=True)
        return [summary(j) for _, _, j in results[: max(1, min(limit, 10))]]

    def get(self, job_id):
        return next((j for j in self.jobs if j["id"] == job_id), None)


def summary(job: dict) -> dict:
    keys = ("id", "title", "company", "location", "remote", "seniority", "salary", "required_skills", "posted_days_ago")
    return {k: job[k] for k in keys}


@lru_cache
def get_job_provider() -> JobProvider:
    name = get_settings().job_provider
    if name == "mock":
        return MockJobProvider()
    raise ValueError(f"Unknown JOB_PROVIDER {name!r}. Only 'mock' is built in so far.")
