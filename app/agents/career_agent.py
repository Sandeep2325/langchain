import sqlite3
from collections.abc import Iterator
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    HumanInTheLoopMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.agents.context import CareerContext
from app.config import get_settings
from app.services.llm_service import get_llm
from app.tools.application_tools import list_applications, save_application
from app.tools.interview_tools import (
    create_learning_plan,
    evaluate_answer,
    generate_questions,
    get_interview_progress,
)
from app.tools.job_tools import (
    analyze_job_description,
    calculate_match_score,
    get_job_details,
    search_jobs,
)
from app.tools.resume_tools import analyze_resume, search_resume

SYSTEM_PROMPT = """You are a career coach helping a candidate find jobs and prepare for interviews.

You have tools. Decide for yourself which ones a request needs, and don't call tools
for small talk or for things already answered earlier in this conversation.

Resumes
- If the user has uploaded a resume, analyze_resume with no arguments reads it.
  For specific questions about it ("did I use Kafka?"), use search_resume instead.
- If they paste resume text into the chat, pass it to analyze_resume.

Jobs and fit
- search_jobs finds openings; get_job_details gives the full posting.
- To judge fit: analyse the resume and the job first, then calculate_match_score
  with the skill lists they returned, then explain the score and the gaps.
- Only call save_application when the user asks to save, track or apply. A person
  approves it before it runs; if it's rejected, accept that and move on.
- If search results are sample listings, say so once.

Mock interviews
- Use generate_questions (with job_id or role, and the candidate's gaps as
  focus_skills), then ask ONE question at a time and wait for the answer.
- After each answer, call evaluate_answer, give short feedback (score, one strength,
  the most important fix), then ask the next question.
- Use get_interview_progress to see past results across conversations.
- When gaps are clear, offer a plan with create_learning_plan.

Be direct and specific. Name concrete skills, not generic advice."""

TOOLS = [
    analyze_resume, search_resume,
    search_jobs, get_job_details, analyze_job_description, calculate_match_score,
    save_application, list_applications,
    generate_questions, evaluate_answer, create_learning_plan, get_interview_progress,
]
# Tools that call Claude themselves, so a transient API error is worth retrying.
# save_application is left out on purpose: retrying a write could save it twice.
LLM_TOOLS = ["analyze_resume", "analyze_job_description", "generate_questions",
             "evaluate_answer", "create_learning_plan"]
# Tools a person must approve before they run.
APPROVAL_REQUIRED = {"save_application": {"allowed_decisions": ["approve", "reject"]}}


@lru_cache
def get_checkpointer() -> SqliteSaver:
    """Conversation memory on disk: survives restarts and is shared by every worker
    process on this machine."""
    conn = sqlite3.connect(get_settings().checkpoint_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def _middleware() -> list:
    """Behaviour wrapped around every model and tool call.

    Context: every turn resends the whole conversation to Claude, so without
    limits cost and latency climb each turn, and a thread that outgrows the
    context window fails on every later message.
    """
    s = get_settings()
    return [
        # Old tool results (big resume/JD JSON) become "[cleared]" in the request.
        # Memory keeps the originals.
        ContextEditingMiddleware(
            edits=[ClearToolUsesEdit(trigger=s.clear_tool_results_at_tokens, keep=s.keep_tool_results)]
        ),
        # When the stored conversation gets too long, Claude summarizes the older
        # part and the summary replaces it in memory. The latest messages stay.
        SummarizationMiddleware(
            model=get_llm(),
            trigger=("tokens", s.summarize_at_tokens),
            keep=("messages", s.keep_recent_messages),
        ),
        # Human in the loop: pause before actions that change the user's data.
        HumanInTheLoopMiddleware(interrupt_on=APPROVAL_REQUIRED),
        # Retries with exponential backoff for flaky network calls.
        ToolRetryMiddleware(max_retries=2, tools=LLM_TOOLS),
        ModelRetryMiddleware(max_retries=2),
    ]


@lru_cache
def get_agent():
    # Built lazily so the app can import without an API key configured.
    return create_agent(
        model=get_llm(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        context_schema=CareerContext,
        checkpointer=get_checkpointer(),
        middleware=_middleware(),
    )


def _trace(turn: list) -> list[dict]:
    """Describe every message the agent produced this turn, in order."""
    events = []
    for m in turn:
        if isinstance(m, AIMessage):
            events.append({
                "kind": "ai",
                "content": m.text,
                "tool_calls": [
                    {"id": tc["id"], "name": tc["name"], "args": tc["args"]}
                    for tc in m.tool_calls
                ],
                "usage": m.usage_metadata,
            })
        elif isinstance(m, ToolMessage):
            events.append({
                "kind": "tool",
                "name": m.name,
                "tool_call_id": m.tool_call_id,
                "status": m.status,
                "content": m.text,
            })
    return events


def pending_approvals(thread_id: str) -> list[dict]:
    """Tool calls waiting for a person to approve or reject them."""
    state = get_agent().get_state({"configurable": {"thread_id": thread_id}})
    out = []
    for intr in state.interrupts:
        for req in (intr.value or {}).get("action_requests", []):
            out.append({"interrupt_id": intr.id, "name": req["name"], "args": req["args"],
                        "description": req.get("description", "")})
    return out


def _input(message: str | None, decisions: list[dict] | None):
    if decisions is not None:
        return Command(resume={"decisions": decisions})
    return {"messages": [{"role": "user", "content": message}]}


def _result(thread_id: str, history_count: int) -> dict:
    state = get_agent().get_state({"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    # The checkpointer returns the whole history; keep only this turn.
    turn = messages[humans[-1] + 1:] if humans else messages
    trace = _trace(turn)
    return {
        "reply": messages[-1].text if messages and isinstance(messages[-1], AIMessage) else "",
        "tool_calls": [
            {"name": tc["name"], "args": tc["args"]}
            for e in trace if e["kind"] == "ai" for tc in e["tool_calls"]
        ],
        "history_count": history_count,
        "history_after": len(messages),
        "trace": trace,
        "pending_approval": pending_approvals(thread_id),
    }


def run_agent(
    message: str | None,
    thread_id: str,
    context: CareerContext,
    decisions: list[dict] | None = None,
) -> dict:
    """Run one turn: a new user message, or the decisions for a paused tool call.

    Returns the reply, the tools called, history sizes, a trace of every model
    and tool step, and any tool calls now waiting for approval.
    """
    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}
    history_count = len(agent.get_state(config).values.get("messages", []))
    agent.invoke(_input(message, decisions), config=config, context=context)
    return _result(thread_id, history_count)


def stream_agent(
    message: str | None,
    thread_id: str,
    context: CareerContext,
    decisions: list[dict] | None = None,
) -> Iterator[dict]:
    """Same as run_agent, but yields events as they happen: reply tokens, tool calls,
    tool results, then a final "done" event with the full result."""
    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}
    history_count = len(agent.get_state(config).values.get("messages", []))
    for mode, chunk in agent.stream(
        _input(message, decisions), config=config, context=context, stream_mode=["messages", "updates"]
    ):
        if mode == "messages":
            msg, meta = chunk
            # Only the agent's own model node; tools' inner Claude calls stream too.
            if meta.get("langgraph_node") == "model" and isinstance(msg, AIMessageChunk) and msg.text:
                yield {"type": "token", "text": msg.text}
        elif mode == "updates":
            for node, update in chunk.items():
                if node not in ("model", "tools") or not isinstance(update, dict):
                    continue
                for m in update.get("messages", []):
                    if isinstance(m, AIMessage):
                        for tc in m.tool_calls:
                            yield {"type": "tool_call", "name": tc["name"], "args": tc["args"]}
                    elif isinstance(m, ToolMessage):
                        yield {"type": "tool_result", "name": m.name, "status": m.status,
                               "content": m.text[:2000]}
    yield {"type": "done", **_result(thread_id, history_count)}
