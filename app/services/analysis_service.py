"""The LLM-backed analyses, shared by the agent's tools and the Stage 5 workflow.

Each function asks Claude to fill in a Pydantic schema (structured output), so
callers always get typed, predictable data back.
"""

from app.schemas.request import (
    AnswerEvaluation,
    InterviewQuestions,
    JobRequirements,
    LearningPlanOut,
    ResumeProfile,
)
from app.services.llm_service import extract


def analyze_resume_text(text: str) -> ResumeProfile:
    return extract(
        ResumeProfile,
        "Extract the candidate profile from this resume. Only include facts stated "
        f"in the text.\n\n<resume>\n{text}\n</resume>",
    )


def analyze_job_text(text: str) -> JobRequirements:
    return extract(
        JobRequirements,
        "Extract the requirements from this job description. Separate must-have "
        f"skills from preferred/bonus ones.\n\n<job_description>\n{text}\n</job_description>",
    )


def generate_interview_questions(
    role: str,
    job_text: str | None = None,
    focus_skills: list[str] | None = None,
    count: int = 5,
    difficulty: str = "medium",
    candidate_summary: str | None = None,
) -> InterviewQuestions:
    parts = [
        f"Write {count} interview questions for a {role} candidate.",
        f"Target difficulty: {difficulty}.",
        "Mix technical, behavioral and (for mid-level and above) system-design questions.",
        "Make each question specific to the stack and situation, not generic.",
    ]
    if focus_skills:
        parts.append(f"Prioritise these skills, which may be gaps for the candidate: {', '.join(focus_skills)}.")
    if candidate_summary:
        parts.append(f"<candidate>\n{candidate_summary}\n</candidate>")
    if job_text:
        parts.append(f"<job_description>\n{job_text}\n</job_description>")
    return extract(InterviewQuestions, "\n".join(parts))


def evaluate_interview_answer(question: str, answer: str, context: str = "") -> AnswerEvaluation:
    return extract(
        AnswerEvaluation,
        "You are a fair but demanding technical interviewer. Score the candidate's answer "
        "to the question on a 1-10 scale, judge it as you would in a real interview, and "
        "give specific feedback. Don't reward length; reward correctness, depth, structure "
        "and concrete examples.\n\n"
        f"<question>\n{question}\n</question>\n<answer>\n{answer}\n</answer>"
        + (f"\n<role_context>\n{context}\n</role_context>" if context else ""),
    )


def build_learning_plan(
    target_role: str,
    missing_skills: list[str],
    weeks: int = 4,
    hours_per_week: int = 8,
    known_skills: list[str] | None = None,
) -> LearningPlanOut:
    return extract(
        LearningPlanOut,
        f"Create a {weeks}-week learning plan, {hours_per_week} hours per week, to prepare "
        f"for a {target_role} role.\n"
        f"Skills to learn, roughly in priority order: {', '.join(missing_skills) or 'none given'}.\n"
        + (f"Skills the candidate already has (build on these): {', '.join(known_skills)}.\n" if known_skills else "")
        + "Each week needs a focus, concrete goals, resources named by title (no URLs) and a small "
        "practice project that produces something to show in an interview. Order topics so later "
        "weeks build on earlier ones.",
    )
