"""Career Consultant chatbot: a tool-calling loop on top of the advanced RAG tools."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from career_bot.chat.tools import build_tools
from career_bot.core.config import Settings
from career_bot.core.parallel import run_parallel
from career_bot.core.prompts import load_prompt_text
from career_bot.data.models import CandidateProfile, CareerPreferences, profile_to_text
from career_bot.retrieval.rag import parse_queries

MAX_HISTORY = 10
MAX_QUESTION_CHARS = 1000
FOLLOW_UP_MARKER = "FOLLOW-UP QUESTIONS:"
FOLLOW_UP_INSTRUCTIONS = (
    f"- After your answer, add a final block that starts with the line `{FOLLOW_UP_MARKER}` followed by exactly "
    "3 short follow-up questions the candidate could ask you next, one per line, each starting with '- '. "
    "Write them in the candidate's voice (e.g. 'How do I ...?') and keep each under 15 words."
)
# The marker line, tolerating Markdown decoration the model may add (e.g. "**Follow-up questions:**", "### ...").
_FOLLOW_UP_SPLIT = re.compile(r"^[ \t#*_`>]*follow[- ]?up questions[ \t]*:?[ \t*_`]*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class BotContext:
    settings: Settings
    llm: object
    profile: CandidateProfile | None
    prefs: CareerPreferences
    assessment: str = ""
    suggest_follow_ups: bool = True


def validate_question(question: str) -> str:
    """User input validation: returns the cleaned question or raises ValueError with a message for the user."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Please type a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Please keep questions under {MAX_QUESTION_CHARS} characters ({len(question)} given).")
    return question


def split_follow_ups(answer: str) -> tuple[str, list[str]]:
    """Separate the suggested follow-up questions from the answer text."""
    parts = _FOLLOW_UP_SPLIT.split(answer, maxsplit=1)
    if len(parts) < 2:
        return answer.strip(), []
    questions = [q.strip("*").strip() for q in parse_queries(parts[1], limit=3)]
    return parts[0].strip(), [q for q in questions if q]


def to_messages(history: list[dict]) -> list:
    return [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]) for m in history]


def _run_tool(registry: dict, call: dict) -> str:
    selected = registry.get(call["name"])
    try:
        return str(selected.invoke(call["args"]) if selected else f"Unknown tool: {call['name']}")
    except Exception as exc:
        return f"Tool error: {exc}"


def chat(question: str, history: list[dict], ctx: BotContext, max_steps: int = 5) -> tuple[str, list[dict]]:
    """Answer a question, letting the model call tools up to max_steps times. Returns (answer, tool_log)."""
    question = validate_question(question)
    tools = build_tools(ctx)
    registry = {t.name: t for t in tools}
    model = ctx.llm.bind_tools(tools)
    system = load_prompt_text("chat_system").format(
        profile=profile_to_text(ctx.profile, ctx.prefs) if ctx.profile else "No CV uploaded yet.",
        assessment=(ctx.assessment or "Not generated yet.")[:3000],
        follow_up_instructions=FOLLOW_UP_INSTRUCTIONS if ctx.suggest_follow_ups else "",
        language=ctx.settings.language,
    )
    messages = [SystemMessage(system), *to_messages(history[-MAX_HISTORY:]), HumanMessage(question)]
    tool_log: list[dict] = []

    for _ in range(max_steps):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.text, tool_log
        # Independent tool calls requested in the same turn run concurrently when enabled.
        outputs = run_parallel([partial(_run_tool, registry, call) for call in reply.tool_calls], ctx.settings.workers)
        for call, output in zip(reply.tool_calls, outputs, strict=True):
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
            tool_log.append({"name": call["name"], "args": call["args"], "output": output})

    return "I reached the tool-call limit before finishing. Try a narrower question.", tool_log
