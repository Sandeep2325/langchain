from langchain.tools import tool

from app.schemas.request import ResumeProfile
from app.services.llm_service import extract


@tool
def analyze_resume(resume_text: str) -> dict:
    """Extract a structured profile (name, skills, years of experience, roles, projects)
    from the raw text of a candidate's resume. Use this whenever the user shares
    their resume or asks about their own skills/experience."""
    profile = extract(
        ResumeProfile,
        "Extract the candidate profile from this resume. Only include facts stated "
        f"in the text.\n\n<resume>\n{resume_text}\n</resume>",
    )
    return profile.model_dump()
