"""Stage 5: "prepare my application" as an explicit LangGraph workflow.

The chat agent lets Claude choose its steps. This workflow fixes them in a graph
instead, which is better when the process is known in advance and has to be
reliable:

    load_inputs ─┬─ analyze_resume ─┬─ score ─┬─(score < threshold)─ learning_plan ─┐
                 └─ analyze_job ────┘         └─────────────────────────────────────┴─ interview_prep
                                                                                        │
                                       END ─(rejected)─ approval (pauses for a person) ─┘
                                        └───(approved)─ save_application ─ END

- The two analyses run in parallel; `score` waits for both.
- Nodes that call Claude retry with exponential backoff (RetryPolicy).
- Every step is checkpointed, so a paused or failed run can be resumed.
- `approval` calls interrupt(): the run stops until a person approves or rejects,
  possibly hours later, from a different request.
"""

import operator
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from app.agents.career_agent import get_checkpointer
from app.config import get_settings
from app.database.db import session_scope
from app.database.models import Application, LearningPlan
from app.services import resume_service
from app.services.analysis_service import (
    analyze_job_text,
    analyze_resume_text,
    build_learning_plan,
    generate_interview_questions,
)
from app.services.job_service import get_job_provider
from app.tools.job_tools import score_match

LLM_RETRY = RetryPolicy(max_attempts=3, initial_interval=1.0, backoff_factor=2.0)


class PrepState(TypedDict, total=False):
    user_id: int
    resume_id: int
    job_id: str
    resume_text: str
    job: dict
    resume_profile: dict
    job_requirements: dict
    match: dict
    learning_plan: dict | None
    questions: list[dict]
    decision: dict
    application: dict | None
    status: str
    # Each node appends a line; `operator.add` merges lists from parallel nodes.
    steps: Annotated[list[str], operator.add]


def load_inputs(state: PrepState) -> dict:
    text = resume_service.get_resume_text(state["user_id"], state["resume_id"])
    job = get_job_provider().get(state["job_id"])
    if not text or not job:
        raise ValueError("Resume or job not found.")
    return {"resume_text": text, "job": job, "status": "running",
            "steps": [f"Loaded resume #{state['resume_id']} and {job['title']} at {job['company']}"]}


def analyze_resume(state: PrepState) -> dict:
    profile = analyze_resume_text(state["resume_text"])
    return {"resume_profile": profile.model_dump(),
            "steps": [f"Resume analysed: {len(profile.skills)} skills found"]}


def analyze_job(state: PrepState) -> dict:
    reqs = analyze_job_text(state["job"]["description"])
    return {"job_requirements": reqs.model_dump(),
            "steps": [f"Job analysed: {len(reqs.required_skills)} required skills"]}


def score(state: PrepState) -> dict:
    r, j = state["resume_profile"], state["job_requirements"]
    match = score_match(r["skills"], j["required_skills"], j["nice_to_have"])
    return {"match": match, "steps": [f"Match score {match['score']}/100"]}


def needs_learning_plan(state: PrepState) -> str:
    low = state["match"]["score"] < get_settings().learning_plan_below_score
    return "learning_plan" if low else "interview_prep"


def learning_plan(state: PrepState) -> dict:
    gaps = state["match"]["missing_required"] + state["match"]["missing_nice_to_have"][:2]
    plan = build_learning_plan(state["job"]["title"], gaps, weeks=4, hours_per_week=8,
                               known_skills=state["resume_profile"]["skills"])
    return {"learning_plan": plan.model_dump(),
            "steps": [f"Score below {get_settings().learning_plan_below_score}: built a {plan.total_weeks}-week learning plan"]}


def interview_prep(state: PrepState) -> dict:
    gaps = state["match"]["missing_required"]
    qs = generate_interview_questions(state["job"]["title"], state["job"]["description"],
                                      focus_skills=gaps, count=5)
    return {"questions": [q.model_dump() for q in qs.questions],
            "steps": [f"Generated {len(qs.questions)} interview questions"]}


def approval(state: PrepState) -> dict:
    # Pauses the run. The value passed to interrupt() is what the reviewer sees;
    # whatever they send back with Command(resume=...) is returned here.
    decision = interrupt({
        "action": "save_application",
        "job": f"{state['job']['title']} at {state['job']['company']}",
        "match_score": state["match"]["score"],
        "question": "Save this job to your application tracker?",
    })
    approved = bool(decision.get("approve"))
    return {"decision": decision, "status": "approved" if approved else "not_saved",
            "steps": ["Approved by reviewer" if approved else "Rejected by reviewer: nothing saved"]}


def after_approval(state: PrepState) -> str:
    return "save_application" if state["decision"].get("approve") else END


def save_application(state: PrepState) -> dict:
    with session_scope() as db:
        app = Application(
            user_id=state["user_id"], job_id=state["job_id"], job_title=state["job"]["title"],
            company=state["job"]["company"], status="saved", match_score=state["match"]["score"],
            notes=state["decision"].get("notes", "") or "Prepared by workflow",
        )
        db.add(app)
        if state.get("learning_plan"):
            db.add(LearningPlan(user_id=state["user_id"], target_role=state["job"]["title"],
                                plan=state["learning_plan"]))
        db.flush()
        saved = app.to_dict()
    extra = " and its learning plan" if state.get("learning_plan") else ""
    return {"application": saved, "status": "saved", "steps": [f"Saved application #{saved['id']}{extra}"]}


def build_graph(checkpointer=None):
    g = StateGraph(PrepState)
    g.add_node("load_inputs", load_inputs)
    g.add_node("analyze_resume", analyze_resume, retry_policy=LLM_RETRY)
    g.add_node("analyze_job", analyze_job, retry_policy=LLM_RETRY)
    g.add_node("score", score)
    g.add_node("learning_plan", learning_plan, retry_policy=LLM_RETRY)
    g.add_node("interview_prep", interview_prep, retry_policy=LLM_RETRY)
    g.add_node("approval", approval)
    g.add_node("save_application", save_application)

    g.add_edge(START, "load_inputs")
    g.add_edge("load_inputs", "analyze_resume")   # these two run in parallel
    g.add_edge("load_inputs", "analyze_job")
    g.add_edge(["analyze_resume", "analyze_job"], "score")  # waits for both
    g.add_conditional_edges("score", needs_learning_plan, ["learning_plan", "interview_prep"])
    g.add_edge("learning_plan", "interview_prep")
    g.add_edge("interview_prep", "approval")
    g.add_conditional_edges("approval", after_approval, ["save_application", END])
    g.add_edge("save_application", END)
    return g.compile(checkpointer=checkpointer)


@lru_cache
def get_workflow():
    return build_graph(get_checkpointer())


def _config(workflow_id: str) -> dict:
    return {"configurable": {"thread_id": workflow_id}}


def status(workflow_id: str) -> dict:
    """Current state of a run, in a shape the API can return."""
    snap = get_workflow().get_state(_config(workflow_id))
    v = snap.values
    waiting = [i.value for i in snap.interrupts]
    return {
        "workflow_id": workflow_id,
        "status": "awaiting_approval" if waiting else v.get("status", "unknown"),
        "next": list(snap.next),
        "steps": v.get("steps", []),
        "job": {k: v["job"][k] for k in ("id", "title", "company")} if v.get("job") else None,
        "match": v.get("match"),
        "learning_plan": v.get("learning_plan"),
        "questions": v.get("questions"),
        "approval_request": waiting[0] if waiting else None,
        "application": v.get("application"),
    }


def start(workflow_id: str, user_id: int, resume_id: int, job_id: str) -> dict:
    get_workflow().invoke(
        {"user_id": user_id, "resume_id": resume_id, "job_id": job_id, "steps": []},
        _config(workflow_id),
    )
    return status(workflow_id)


def decide(workflow_id: str, approve: bool, notes: str = "") -> dict:
    get_workflow().invoke(Command(resume={"approve": approve, "notes": notes}), _config(workflow_id))
    return status(workflow_id)


def mermaid() -> str:
    return get_workflow().get_graph().draw_mermaid()
