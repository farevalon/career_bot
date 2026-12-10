"""LLM factory: OpenAI-compatible client pointed at OpenRouter."""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from career_bot.core.config import Settings
from career_bot.core.usage import UsageCallbackHandler


def request_extras(settings: Settings) -> dict:
    """OpenRouter-specific body fields: reasoning effort and usage accounting (token counts + cost)."""
    extra: dict = {"usage": {"include": True}}
    if settings.reasoning_effort and settings.reasoning_effort != "default":
        extra["reasoning"] = {"effort": settings.reasoning_effort, "exclude": True}
    return extra


def get_llm(settings: Settings, temperature: float | None = None) -> ChatOpenAI:
    if not settings.openrouter_api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Add it to the .env file in the project root and restart the app."
        )
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.openrouter_api_key,
        base_url=settings.base_url,
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=settings.max_tokens,
        extra_body=request_extras(settings),
        default_headers={"X-Title": "Career Consultant Bot"},
        callbacks=[UsageCallbackHandler(settings.model)],
    )
