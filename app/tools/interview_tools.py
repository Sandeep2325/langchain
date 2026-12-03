"""Stage 4: mock interviews, answer evaluation and learning plans.

Evaluations and plans are stored in the database, so they form long-term memory:
get_interview_progress can report weak areas from earlier conversations too.
"""

from collections import defaultdict

from langchain.tools import ToolRuntime, tool
from sqlalchemy import select

from app.agents.context import CareerContext
from app.database.db import session_scope
from app.database.models import InterviewAnswer, LearningPlan
from app.services.analysis_service import (
    build_learning_plan,
    evaluate_interview_answer,
    generate_interview_questions,
)
from app.services.job_service import get_job_provider


@tool
def generate_questions(
    role: str | None = None,
    job_id: str | None = None,
    focus_skills: list[str] | None = None,
    count: int = 5,
    difficulty: str = "medium",
) -> dict:
    """Generate personalised interview questions for a role or a specific job (job_id from
    search_jobs). Pass focus_skills to target the candidate's gaps. difficulty is easy,
    medium or hard. Each question says what a good answer covers."""
    job_text = None
    if job_id:
        job = get_job_provider().get(job_id)
        if not job:
            return {"error": f"No job with id {job_id!r}."}
        job_text, role = job["description"], role or job["title"]
    if not role:
        return {"error": "Give a role or a job_id."}
    qs = generate_interview_questions(role, job_text, focus_skills, max(1, min(count, 10)), difficulty)
    return {"role": role, **qs.model_dump()}


@tool
def evaluate_answer(
    question: str,
    answer: str,
    skill: str = "",
    job_id: str | None = None,
    *,
    runtime: ToolRuntime[CareerContext],
) -> dict:
    """Score the user's answer to an interview question (1-10) with strengths, improvements,
    missing points and an outline of a better answer. Use this during a mock interview
    after each answer. The result is saved to the user's interview history."""
    context = ""
    if job_id and (job := get_job_provider().get(job_id)):
        context = f"{job['title']} at {job['company']} ({job['seniority']})"
    ev = evaluate_interview_answer(question, answer, context)
    with session_scope() as db:
        db.add(InterviewAnswer(
            user_id=runtime.context.user_id, job_id=job_id, skill=skill, question=question,
            answer=answer, score=ev.score, feedback=ev.model_dump(),
        ))
    return ev.model_dump()


@tool
def create_learning_plan(
    target_role: str,
    missing_skills: list[str],
    weeks: int = 4,
    hours_per_week: int = 8,
    known_skills: list[str] | None = None,
    *,
    runtime: ToolRuntime[CareerContext],
) -> dict:
    """Create a week-by-week learning plan to close skill gaps for a target role, with goals,
    resources and a practice project each week. Saved to the user's account."""
    plan = build_learning_plan(target_role, missing_skills, max(1, min(weeks, 12)), hours_per_week, known_skills)
    with session_scope() as db:
        row = LearningPlan(user_id=runtime.context.user_id, target_role=target_role, plan=plan.model_dump())
        db.add(row)
        db.flush()
        plan_id = row.id
    return {"plan_id": plan_id, **plan.model_dump()}


@tool
def get_interview_progress(*, runtime: ToolRuntime[CareerContext]) -> dict:
    """The user's mock-interview history across all conversations: number of answers,
    average score, average by skill, weakest skills and recent results. Use it to pick
    what to practise next or to report progress."""
    with session_scope() as db:
        rows = list(db.scalars(
            select(InterviewAnswer)
            .where(InterviewAnswer.user_id == runtime.context.user_id)
            .order_by(InterviewAnswer.id.desc())
        ))
        plans = [p.target_role for p in db.scalars(
            select(LearningPlan).where(LearningPlan.user_id == runtime.context.user_id)
        )]
    if not rows:
        return {"answers": 0, "message": "No mock-interview answers yet.", "learning_plans": plans}
    by_skill: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        by_skill[r.skill or "general"].append(r.score)
    averages = {k: round(sum(v) / len(v), 1) for k, v in by_skill.items()}
    return {
        "answers": len(rows),
        "average_score": round(sum(r.score for r in rows) / len(rows), 1),
        "average_by_skill": averages,
        "weakest_skills": sorted(averages, key=averages.get)[:3],
        "recent": [{"question": r.question[:120], "skill": r.skill, "score": r.score} for r in rows[:5]],
        "learning_plans": plans,
    }
