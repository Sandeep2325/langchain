from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.config import get_settings
from app.services.llm_service import get_llm
from app.tools.job_tools import analyze_job_description, calculate_match_score
from app.tools.resume_tools import analyze_resume

SYSTEM_PROMPT = """You are a career coach helping a candidate land a job.

You have tools. Decide for yourself whether a request needs them:
- Use analyze_resume when the user shares resume text.
- Use analyze_job_description when the user shares a job posting.
- To judge fit, analyse both sides first, then call calculate_match_score with
  the skill lists those tools returned, then explain the score and the gaps.
- Don't call tools for small talk or for questions you can answer from what has
  already been analysed earlier in this conversation.
- If the user asks for a comparison but hasn't given you a resume or a job
  description, ask for the missing piece instead of guessing.

Be direct and specific. Name concrete skills, not generic advice."""

TOOLS = [analyze_resume, analyze_job_description, calculate_match_score]

# In-process memory: conversations are lost on restart. Postgres-backed
# checkpointing comes in a later stage.
_checkpointer = InMemorySaver()


def _context_middleware() -> list:
    """Stop threads from growing without bound.

    Every turn resends the whole conversation to Claude. Without these, cost and
    latency climb each turn, and a thread that outgrows the context window
    fails on every later message.
    """
    s = get_settings()
    return [
        # 1. Cheap first line of defence: the resume/JD analyses are big JSON
        #    blobs that rarely matter after Claude has used them. Swap old ones
        #    for "[cleared]" in the request. Memory still holds the originals.
        ContextEditingMiddleware(
            edits=[
                ClearToolUsesEdit(
                    trigger=s.clear_tool_results_at_tokens,
                    keep=s.keep_tool_results,
                )
            ]
        ),
        # 2. Hard ceiling: when the stored conversation gets too long, Claude
        #    writes a summary of the older part, and that summary replaces it
        #    in memory. The latest messages stay word for word.
        SummarizationMiddleware(
            model=get_llm(),
            trigger=("tokens", s.summarize_at_tokens),
            keep=("messages", s.keep_recent_messages),
        ),
    ]


@lru_cache
def get_agent():
    # Built lazily so the app can import without an API key configured.
    return create_agent(
        model=get_llm(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=_checkpointer,
        middleware=_context_middleware(),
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


def run_agent(message: str, thread_id: str) -> dict:
    """Send one user message.

    Returns the final reply, the tools called this turn, how many messages were
    already in memory, and a trace of every model and tool step.
    """
    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}
    history_count = len(agent.get_state(config).values.get("messages", []))

    result = agent.invoke({"messages": [{"role": "user", "content": message}]}, config=config)
    messages = result["messages"]

    # The checkpointer returns the whole history; keep only this turn.
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[last_human + 1 :]
    trace = _trace(turn)

    return {
        "reply": messages[-1].text,
        "tool_calls": [
            {"name": tc["name"], "args": tc["args"]}
            for e in trace if e["kind"] == "ai" for tc in e["tool_calls"]
        ],
        "history_count": history_count,
        "history_after": len(messages),
        "trace": trace,
    }
