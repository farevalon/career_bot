"""Loads prompt templates from /prompts. Files use a `---HUMAN---` line to split system and human parts."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from career_bot.modules.config import PROMPTS_DIR

SEPARATOR = "---HUMAN---"


def load_prompt_text(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(
            f"Prompt file not found: {path}. Keep the prompts/ folder next to src/ in the project root, "
            "run the app from the project root, or set CAREER_BOT_ROOT in .env to the folder that contains prompts/."
        )
    return path.read_text(encoding="utf-8")


def get_prompt(name: str) -> ChatPromptTemplate:
    system, _, human = load_prompt_text(name).partition(SEPARATOR)
    messages = [("system", system.strip())]
    if human.strip():
        messages.append(("human", human.strip()))
    return ChatPromptTemplate.from_messages(messages)
