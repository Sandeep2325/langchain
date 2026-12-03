from functools import lru_cache
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)


@lru_cache
def get_llm() -> BaseChatModel:
    settings = get_settings()
    return init_chat_model(
        f"anthropic:{settings.model_name}",
        api_key=settings.anthropic_api_key or None,
    )


def extract(schema: type[T], prompt: str) -> T:
    """Run a one-off LLM call that must return an instance of `schema`."""
    return get_llm().with_structured_output(schema, method="json_schema").invoke(prompt)
