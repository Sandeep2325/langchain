from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    model_name: str = "claude-sonnet-5-5"

    # Where everything the app writes lives: SQLite databases, the Chroma
    # vector store, uploaded resumes and the embedding model cache.
    data_dir: Path = Path("data")

    # Stage 2: resume RAG. Runs locally, no API key needed.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 800
    chunk_overlap: int = 120
    max_upload_mb: int = 10

    # Stage 3: job search. "mock" uses the bundled sample listings.
    job_provider: str = "mock"

    # Stage 5: the prepare-application workflow writes a learning plan when
    # the match score is below this.
    learning_plan_below_score: int = 60

    # Context management: keeps each request to Claude under a ceiling so long
    # threads stay cheap and never exceed the model's context window.
    # Once a request is over this many tokens, old tool results are replaced
    # with "[cleared]" (only in what's sent to Claude; memory keeps them).
    clear_tool_results_at_tokens: int = 30_000
    # How many of the most recent tool results always stay intact.
    keep_tool_results: int = 3
    # Once the stored conversation is over this many tokens, older messages are
    # summarized by Claude and replaced by that summary in memory.
    summarize_at_tokens: int = 60_000
    # How many of the most recent messages survive summarization word for word.
    keep_recent_messages: int = 20

    @property
    def database_path(self) -> Path:
        return self.data_dir / "career.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for d in (s.data_dir, s.chroma_dir, s.uploads_dir, s.models_dir):
        d.mkdir(parents=True, exist_ok=True)
    return s
