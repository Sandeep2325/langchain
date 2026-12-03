import json
import time
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from app.agents.career_agent import pending_approvals, run_agent, stream_agent
from app.agents.context import CareerContext
from app.config import get_settings
from app.database.db import session_scope
from app.database.models import Application, InterviewAnswer, LearningPlan, Thread
from app.schemas.request import (
    ApplicationUpdate,
    ApprovalRequest,
    ChatRequest,
    ChatResponse,
    UserCreate,
    WorkflowDecision,
    WorkflowStart,
)
from app.services import resume_service, vector_service
from app.services.auth import create_user, current_user
from app.services.job_service import get_job_provider
from app.workflows import prepare_application as wf

router = APIRouter()


def _require_key() -> None:
    if not get_settings().anthropic_api_key:
        raise HTTPException(500, "ANTHROPIC_API_KEY is not set. Add it to .env.")


# ---------- health and users ----------

@router.get("/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "model": s.model_name, "job_provider": s.job_provider}


@router.post("/users", status_code=201)
def register(body: UserCreate) -> dict:
    """Create a user. The token is shown once: send it as `Authorization: Bearer <token>`."""
    user, token = create_user(body.name, body.email)
    return {"user": user, "token": token}


@router.get("/me")
def me(user: dict = Depends(current_user)) -> dict:
    return user


# ---------- threads ----------

def _own_thread(user: dict, thread_id: str | None, title: str = "") -> str:
    """Return a thread id the user owns, creating it if needed. 404 if it's someone else's."""
    thread_id = thread_id or str(uuid.uuid4())
    with session_scope() as db:
        t = db.get(Thread, thread_id)
        if t and t.user_id != user["id"]:
            raise HTTPException(404, "Thread not found.")
        if not t:
            db.add(Thread(id=thread_id, user_id=user["id"], title=title[:200]))
    return thread_id


@router.get("/threads")
def threads(user: dict = Depends(current_user)) -> list[dict]:
    with session_scope() as db:
        rows = db.scalars(select(Thread).where(Thread.user_id == user["id"]).order_by(Thread.created_at.desc()))
        return [t.to_dict() for t in rows]


# ---------- Stage 2: resumes ----------

@router.post("/resumes", status_code=201)
async def upload_resume(file: UploadFile = File(...), user: dict = Depends(current_user)) -> dict:
    """Upload a PDF resume: extract text, chunk it, embed it and index it for search."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a .pdf file.")
    data = await file.read()
    try:
        return await run_in_threadpool(resume_service.save_resume, user["id"], file.filename, data)
    except resume_service.ResumeError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/resumes")
def resumes(user: dict = Depends(current_user)) -> list[dict]:
    return resume_service.list_resumes(user["id"])


@router.get("/resumes/{resume_id}/search")
def search_resume(resume_id: int, q: str = Query(..., min_length=2), k: int = Query(4, ge=1, le=10),
                  user: dict = Depends(current_user)) -> dict:
    """Semantic search over one resume's chunks (the retrieval half of RAG)."""
    if not resume_service.get_resume(user["id"], resume_id):
        raise HTTPException(404, "Resume not found.")
    return {"query": q, "matches": vector_service.search_resume(resume_id, q, k)}


def _resume_for(user: dict, resume_id: int | None) -> int | None:
    if resume_id is None:
        return resume_service.latest_resume_id(user["id"])
    if not resume_service.get_resume(user["id"], resume_id):
        raise HTTPException(404, "Resume not found.")
    return resume_id


# ---------- Stage 3: jobs and applications ----------

@router.get("/jobs/search")
def jobs_search(q: str = "", location: str | None = None, remote_only: bool = False,
                seniority: str | None = None, limit: int = Query(5, ge=1, le=10)) -> dict:
    p = get_job_provider()
    return {"provider": p.name, "results": p.search(q, location, remote_only, seniority, limit)}


@router.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    j = get_job_provider().get(job_id)
    if not j:
        raise HTTPException(404, "Job not found.")
    return j


@router.get("/applications")
def applications(user: dict = Depends(current_user)) -> list[dict]:
    with session_scope() as db:
        rows = db.scalars(select(Application).where(Application.user_id == user["id"]).order_by(Application.id.desc()))
        return [a.to_dict() for a in rows]


@router.patch("/applications/{app_id}")
def update_application(app_id: int, body: ApplicationUpdate, user: dict = Depends(current_user)) -> dict:
    with session_scope() as db:
        a = db.get(Application, app_id)
        if not a or a.user_id != user["id"]:
            raise HTTPException(404, "Application not found.")
        if body.status is not None:
            a.status = body.status
        if body.notes is not None:
            a.notes = body.notes
        db.flush()
        return a.to_dict()


# ---------- Stage 4: interview history ----------

@router.get("/interview/answers")
def interview_answers(user: dict = Depends(current_user)) -> list[dict]:
    with session_scope() as db:
        rows = db.scalars(select(InterviewAnswer).where(InterviewAnswer.user_id == user["id"])
                          .order_by(InterviewAnswer.id.desc()))
        return [r.to_dict() for r in rows]


@router.get("/learning-plans")
def learning_plans(user: dict = Depends(current_user)) -> list[dict]:
    with session_scope() as db:
        rows = db.scalars(select(LearningPlan).where(LearningPlan.user_id == user["id"])
                          .order_by(LearningPlan.id.desc()))
        return [r.to_dict() for r in rows]


# ---------- chat ----------

def _chat_setup(user: dict, thread_id: str | None, resume_id: int | None, title: str = "") -> tuple[str, CareerContext]:
    _require_key()
    thread_id = _own_thread(user, thread_id, title)
    return thread_id, CareerContext(user_id=user["id"], resume_id=_resume_for(user, resume_id))


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: dict = Depends(current_user)) -> ChatResponse:
    thread_id, ctx = _chat_setup(user, req.thread_id, req.resume_id, req.message[:80])
    if pending_approvals(thread_id):
        raise HTTPException(409, "This conversation is waiting for an approval. Use POST /chat/approve first.")
    started = time.perf_counter()
    result = await run_in_threadpool(run_agent, req.message, thread_id, ctx)
    return ChatResponse(thread_id=thread_id, duration_ms=round((time.perf_counter() - started) * 1000), **result)


@router.post("/chat/approve", response_model=ChatResponse)
async def approve(req: ApprovalRequest, user: dict = Depends(current_user)) -> ChatResponse:
    """Approve or reject the tool calls the agent paused on, then let it continue."""
    thread_id, ctx = _chat_setup(user, req.thread_id, req.resume_id)
    pending = pending_approvals(thread_id)
    if not pending:
        raise HTTPException(409, "Nothing is waiting for approval in this conversation.")
    if len(req.decisions) != len(pending):
        raise HTTPException(422, f"Send {len(pending)} decision(s), one per pending tool call.")
    started = time.perf_counter()
    decisions = [d.model_dump(exclude_none=True) for d in req.decisions]
    result = await run_in_threadpool(run_agent, None, thread_id, ctx, decisions)
    return ChatResponse(thread_id=thread_id, duration_ms=round((time.perf_counter() - started) * 1000), **result)


@router.post("/chat/stream")
def chat_stream(req: ChatRequest, user: dict = Depends(current_user)) -> StreamingResponse:
    """Server-sent events: `token` (reply text as it's written), `tool_call`, `tool_result`,
    then `done` with the same fields as POST /chat, or `error`."""
    thread_id, ctx = _chat_setup(user, req.thread_id, req.resume_id, req.message[:80])
    if pending_approvals(thread_id):
        raise HTTPException(409, "This conversation is waiting for an approval. Use POST /chat/approve first.")

    def events():
        started = time.perf_counter()
        yield _sse({"type": "start", "thread_id": thread_id})
        try:
            for ev in stream_agent(req.message, thread_id, ctx):
                if ev["type"] == "done":
                    ev |= {"thread_id": thread_id, "duration_ms": round((time.perf_counter() - started) * 1000)}
                yield _sse(ev)
        except Exception as e:  # surface failures to the client instead of a cut-off stream
            yield _sse({"type": "error", "message": f"{type(e).__name__}: {e}"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


# ---------- Stage 5: workflow ----------

@router.get("/workflows/graph")
def workflow_graph() -> dict:
    """The prepare-application graph as a Mermaid diagram."""
    return {"mermaid": wf.mermaid()}


@router.post("/workflows/prepare")
async def workflow_start(body: WorkflowStart, user: dict = Depends(current_user)) -> dict:
    """Run the full preparation pipeline for one job. Stops at the approval step."""
    _require_key()
    resume_id = _resume_for(user, body.resume_id)
    if not resume_id:
        raise HTTPException(400, "Upload a resume first (POST /resumes).")
    if not get_job_provider().get(body.job_id):
        raise HTTPException(404, "Job not found.")
    workflow_id = _own_thread(user, f"wf-{uuid.uuid4()}", f"Prepare application: {body.job_id}")
    return await run_in_threadpool(wf.start, workflow_id, user["id"], resume_id, body.job_id)


def _own_workflow(user: dict, workflow_id: str) -> None:
    with session_scope() as db:
        t = db.get(Thread, workflow_id)
        if not t or t.user_id != user["id"] or not workflow_id.startswith("wf-"):
            raise HTTPException(404, "Workflow not found.")


@router.get("/workflows/{workflow_id}")
def workflow_status(workflow_id: str, user: dict = Depends(current_user)) -> dict:
    _own_workflow(user, workflow_id)
    return wf.status(workflow_id)


@router.post("/workflows/{workflow_id}/decision")
async def workflow_decision(workflow_id: str, body: WorkflowDecision, user: dict = Depends(current_user)) -> dict:
    _own_workflow(user, workflow_id)
    if wf.status(workflow_id)["status"] != "awaiting_approval":
        raise HTTPException(409, "This workflow isn't waiting for a decision.")
    return await run_in_threadpool(wf.decide, workflow_id, body.approve, body.notes)
