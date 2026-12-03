import re

from langchain.tools import tool

from app.services.analysis_service import analyze_job_text
from app.services.job_service import get_job_provider

REQUIRED_WEIGHT = 80
NICE_WEIGHT = 20


@tool
def search_jobs(
    query: str,
    location: str | None = None,
    remote_only: bool = False,
    seniority: str | None = None,
    limit: int = 5,
) -> dict:
    """Search job openings by role or skills, e.g. "Python full stack", "FastAPI backend".
    Optionally filter by location (city or country), remote_only, and seniority
    (junior, mid, senior or lead). Returns short summaries with a job_id for each."""
    provider = get_job_provider()
    results = provider.search(query, location=location, remote_only=remote_only, seniority=seniority, limit=limit)
    out = {"provider": provider.name, "count": len(results), "results": results}
    if provider.name == "mock":
        out["note"] = "These are sample listings with fictional companies, for development."
    return out


@tool
def get_job_details(job_id: str) -> dict:
    """Full details of one job from search_jobs, including its description, by job_id."""
    job = get_job_provider().get(job_id)
    return job or {"error": f"No job with id {job_id!r}."}


@tool
def analyze_job_description(job_text: str | None = None, job_id: str | None = None) -> dict:
    """Extract the job title, required skills, nice-to-have skills and seniority from a
    job description. Pass job_text for a posting the user pasted, or job_id for a job
    from search_jobs."""
    if not job_text and job_id:
        job = get_job_provider().get(job_id)
        if not job:
            return {"error": f"No job with id {job_id!r}."}
        job_text = job["description"]
    if not job_text:
        return {"error": "Give either job_text or job_id."}
    return analyze_job_text(job_text).model_dump()


def _norm(skill: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", skill.lower())


def score_match(
    candidate_skills: list[str],
    required_skills: list[str],
    nice_to_have: list[str] | None = None,
) -> dict:
    """Plain-Python scoring, kept separate from the @tool so it is easy to test."""
    nice_to_have = nice_to_have or []
    have = {_norm(s) for s in candidate_skills}

    def split(skills: list[str]) -> tuple[list[str], list[str]]:
        matched = [s for s in skills if _norm(s) in have]
        missing = [s for s in skills if _norm(s) not in have]
        return matched, missing

    req_matched, req_missing = split(required_skills)
    nice_matched, nice_missing = split(nice_to_have)

    req_part = REQUIRED_WEIGHT * len(req_matched) / len(required_skills) if required_skills else REQUIRED_WEIGHT
    nice_part = NICE_WEIGHT * len(nice_matched) / len(nice_to_have) if nice_to_have else NICE_WEIGHT

    return {
        "score": round(req_part + nice_part),
        "matched_required": req_matched,
        "missing_required": req_missing,
        "matched_nice_to_have": nice_matched,
        "missing_nice_to_have": nice_missing,
    }


@tool
def calculate_match_score(
    candidate_skills: list[str],
    required_skills: list[str],
    nice_to_have: list[str] | None = None,
) -> dict:
    """Score (0-100) how well a candidate's skills cover a job's skills, and list
    matched and missing skills. Required skills count for 80 points, nice-to-have
    for 20. Call this AFTER analyze_resume and analyze_job_description, passing
    the skill lists they returned."""
    return score_match(candidate_skills, required_skills, nice_to_have)
