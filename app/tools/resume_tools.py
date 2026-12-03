from langchain.tools import ToolRuntime, tool

from app.agents.context import CareerContext
from app.services import resume_service, vector_service
from app.services.analysis_service import analyze_resume_text


@tool
def analyze_resume(resume_text: str | None = None, *, runtime: ToolRuntime[CareerContext]) -> dict:
    """Extract a structured profile (name, skills, years of experience, roles, projects)
    from a resume. Pass resume_text if the user pasted their resume into the chat.
    Leave it empty to use the PDF resume the user uploaded."""
    if not resume_text:
        ctx = runtime.context
        if not ctx.resume_id:
            return {"error": "No resume available. Ask the user to upload a PDF or paste their resume."}
        resume_text = resume_service.get_resume_text(ctx.user_id, ctx.resume_id)
        if not resume_text:
            return {"error": "The selected resume couldn't be found."}
    return analyze_resume_text(resume_text).model_dump()


@tool
def search_resume(query: str, *, runtime: ToolRuntime[CareerContext]) -> dict:
    """Search the user's uploaded resume for the passages most relevant to a question,
    e.g. "experience with Kubernetes", "projects using React", "most recent role".
    Use this for specific questions about the resume instead of re-analysing all of it."""
    ctx = runtime.context
    if not ctx.resume_id or not resume_service.get_resume(ctx.user_id, ctx.resume_id):
        return {"error": "No uploaded resume to search. Ask the user to upload a PDF."}
    return {"query": query, "matches": vector_service.search_resume(ctx.resume_id, query, k=4)}
