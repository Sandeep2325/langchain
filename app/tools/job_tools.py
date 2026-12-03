import re

from langchain.tools import tool

from app.schemas.request import JobRequirements
from app.services.llm_service import extract

REQUIRED_WEIGHT = 80
NICE_WEIGHT = 20


@tool
def analyze_job_description(job_text: str) -> dict:
    """Extract the job title, required skills, nice-to-have skills and seniority
    from the raw text of a job description. Use this whenever the user shares a
    job posting or asks what a role needs."""
    reqs = extract(
        JobRequirements,
        "Extract the requirements from this job description. Separate must-have "
        "skills from preferred/bonus ones.\n\n"
        f"<job_description>\n{job_text}\n</job_description>",
    )
    return reqs.model_dump()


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
