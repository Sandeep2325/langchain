from typing import Literal

from pydantic import BaseModel, Field


# ---- API ----
class UserCreate(BaseModel):
    name: str = Field("Guest", max_length=120)
    email: str | None = Field(None, max_length=255)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=50_000)
    thread_id: str | None = Field(
        None, max_length=64, description="Reuse the same id to continue a conversation."
    )
    resume_id: int | None = Field(None, description="Uploaded resume to use. Defaults to your latest.")


class Decision(BaseModel):
    type: Literal["approve", "reject"]
    message: str | None = Field(None, description="Reason, shown to the agent on reject.")


class ApprovalRequest(BaseModel):
    thread_id: str = Field(..., max_length=64)
    decisions: list[Decision] = Field(..., min_length=1, description="One per pending tool call, in order.")
    resume_id: int | None = None


class ApplicationUpdate(BaseModel):
    status: Literal["saved", "applied", "interviewing", "offer", "rejected"] | None = None
    notes: str | None = None


class WorkflowStart(BaseModel):
    job_id: str
    resume_id: int | None = Field(None, description="Defaults to your latest uploaded resume.")


class WorkflowDecision(BaseModel):
    approve: bool
    notes: str = ""


class ToolCall(BaseModel):
    name: str
    args: dict


class TraceEvent(BaseModel):
    """One message produced during a turn: a Claude response or a tool result."""
    kind: str  # "ai" or "tool"
    content: str = ""
    tool_calls: list[dict] = Field(default_factory=list)  # kind == "ai"
    usage: dict | None = None                              # kind == "ai": token counts
    name: str | None = None                                # kind == "tool"
    tool_call_id: str | None = None                        # kind == "tool"
    status: str | None = None                              # kind == "tool"


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    tool_calls: list[ToolCall]
    history_count: int = Field(0, description="Messages already in memory before this turn.")
    history_after: int = Field(0, description="Messages in memory after this turn (smaller than expected if older ones were summarized).")
    duration_ms: int = 0
    trace: list[TraceEvent] = Field(default_factory=list)
    pending_approval: list[dict] = Field(
        default_factory=list, description="Tool calls paused until approved with POST /chat/approve."
    )


# ---- Tool outputs ----
class ResumeProfile(BaseModel):
    name: str | None = Field(None, description="Candidate's name, if present.")
    skills: list[str] = Field(default_factory=list, description="Technical and professional skills, one per item, short form (e.g. 'Python', 'React').")
    years_experience: float | None = Field(None, description="Total years of professional experience, estimated from dates.")
    roles: list[str] = Field(default_factory=list, description="Job titles held, most recent first.")
    projects: list[str] = Field(default_factory=list, description="One-line summaries of notable projects.")


class JobRequirements(BaseModel):
    title: str | None = Field(None, description="Job title.")
    required_skills: list[str] = Field(default_factory=list, description="Must-have skills, short form.")
    nice_to_have: list[str] = Field(default_factory=list, description="Preferred / bonus skills, short form.")
    seniority: str | None = Field(None, description="e.g. junior, mid, senior, lead.")


# ---- Stage 4: interview + learning ----
class InterviewQuestion(BaseModel):
    question: str
    skill: str = Field(description="The main skill or topic the question tests.")
    kind: str = Field(description="technical, behavioral or system design")
    difficulty: str = Field(description="easy, medium or hard")
    what_good_looks_like: str = Field(description="2-3 points a strong answer would cover.")


class InterviewQuestions(BaseModel):
    questions: list[InterviewQuestion]


class AnswerEvaluation(BaseModel):
    score: int = Field(ge=1, le=10, description="1 = off-topic or wrong, 10 = excellent, interview-ready.")
    verdict: str = Field(description="One sentence overall judgement.")
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list, description="Specific, actionable fixes.")
    missing_points: list[str] = Field(default_factory=list, description="Key points the answer should have covered.")
    better_answer_outline: str = Field(description="A short outline of a stronger answer, in bullet form.")


class WeekPlan(BaseModel):
    week: int
    focus: str
    goals: list[str]
    resources: list[str] = Field(description="Kinds of resources by name (official docs, a specific book or course title). No URLs.")
    practice_project: str


class LearningPlanOut(BaseModel):
    target_role: str
    total_weeks: int
    hours_per_week: int
    weeks: list[WeekPlan]
    first_step: str = Field(description="The single thing to do today.")
