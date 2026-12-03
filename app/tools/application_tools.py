from langchain.tools import ToolRuntime, tool
from sqlalchemy import select

from app.agents.context import CareerContext
from app.database.db import session_scope
from app.database.models import Application
from app.services.job_service import get_job_provider


@tool
def save_application(
    job_id: str,
    match_score: float | None = None,
    notes: str = "",
    status: str = "saved",
    *,
    runtime: ToolRuntime[CareerContext],
) -> dict:
    """Save a job to the user's application tracker, with the match score and notes.
    status is one of: saved, applied, interviewing, offer, rejected.
    Only call this when the user asks to save, track or apply to a job.
    A person must approve this action before it runs."""
    job = get_job_provider().get(job_id)
    if not job:
        return {"error": f"No job with id {job_id!r}."}
    with session_scope() as db:
        app = Application(
            user_id=runtime.context.user_id,
            job_id=job_id,
            job_title=job["title"],
            company=job["company"],
            status=status,
            match_score=match_score,
            notes=notes,
        )
        db.add(app)
        db.flush()
        return {"saved": True, "application": app.to_dict()}


@tool
def list_applications(*, runtime: ToolRuntime[CareerContext]) -> dict:
    """List the jobs in the user's application tracker, newest first."""
    with session_scope() as db:
        rows = db.scalars(
            select(Application)
            .where(Application.user_id == runtime.context.user_id)
            .order_by(Application.id.desc())
        )
        apps = [a.to_dict() for a in rows]
    return {"count": len(apps), "applications": apps}
