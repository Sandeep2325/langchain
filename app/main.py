from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.database.db import init_db

STATIC_DIR = Path(__file__).parent / "static"
PROJECT_DIR = Path(__file__).parent.parent

# Source files the how-it-works page may display. Read-only, fixed list,
# so this can't be used to read anything else on disk (like .env).
SOURCE_FILES = {
    "app/static/index.html",
    "app/api/routes.py",
    "app/agents/career_agent.py",
    "app/agents/context.py",
    "app/tools/resume_tools.py",
    "app/tools/job_tools.py",
    "app/tools/application_tools.py",
    "app/tools/interview_tools.py",
    "app/services/llm_service.py",
    "app/services/analysis_service.py",
    "app/services/vector_service.py",
    "app/services/resume_service.py",
    "app/services/job_service.py",
    "app/workflows/prepare_application.py",
    "app/schemas/request.py",
    "app/config.py",
}

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="AI Career Agent", version="0.5.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(anthropic.APIError)
async def claude_error(_: Request, exc: anthropic.APIError) -> JSONResponse:
    """Claude API failures (bad key, rate limit, overload) become a clean 502, not a stack trace."""
    status = getattr(exc, "status_code", None)
    hint = {401: "Check ANTHROPIC_API_KEY in .env.", 429: "Rate limited. Wait a moment and try again.",
            529: "Claude is overloaded. Try again shortly."}.get(status, "")
    return JSONResponse(status_code=502, content={"detail": f"Claude API error ({status}): {exc.message}. {hint}".strip()})
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Browser test console for the agent."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/how-it-works", include_in_schema=False)
def how_it_works() -> FileResponse:
    """Beginner explainer: how a message flows through the agent."""
    return FileResponse(STATIC_DIR / "how-it-works.html")


@app.get("/source/{path:path}", include_in_schema=False)
def source(path: str) -> PlainTextResponse:
    """Raw text of one project source file, for the code snippets on /how-it-works."""
    if path not in SOURCE_FILES:
        raise HTTPException(404, "Not an allowed source file.")
    return PlainTextResponse((PROJECT_DIR / path).read_text())
