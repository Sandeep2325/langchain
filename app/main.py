from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router

STATIC_DIR = Path(__file__).parent / "static"
PROJECT_DIR = Path(__file__).parent.parent

# Source files the how-it-works page may display. Read-only, fixed list,
# so this can't be used to read anything else on disk (like .env).
SOURCE_FILES = {
    "app/static/index.html",
    "app/api/routes.py",
    "app/agents/career_agent.py",
    "app/tools/resume_tools.py",
    "app/tools/job_tools.py",
    "app/services/llm_service.py",
    "app/schemas/request.py",
    "app/config.py",
}

app = FastAPI(title="AI Career Agent", version="0.1.0")
app.include_router(router)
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
