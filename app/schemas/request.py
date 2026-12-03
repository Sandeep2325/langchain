from pydantic import BaseModel, Field


# ---- API ----
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str | None = Field(
        None, description="Reuse the same id to continue a conversation."
    )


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
