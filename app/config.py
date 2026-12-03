from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    model_name: str = "claude-sonnet-5-5"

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
