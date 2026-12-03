import time
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.agents.career_agent import run_agent
from app.config import get_settings
from app.schemas.request import ChatRequest, ChatResponse

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "model": get_settings().model_name}


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if not get_settings().anthropic_api_key:
        raise HTTPException(500, "ANTHROPIC_API_KEY is not set. Add it to .env.")
    thread_id = req.thread_id or str(uuid.uuid4())
    started = time.perf_counter()
    result = await run_in_threadpool(run_agent, req.message, thread_id)
    return ChatResponse(
        thread_id=thread_id,
        duration_ms=round((time.perf_counter() - started) * 1000),
        **result,
    )
