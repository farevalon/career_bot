from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from career_bot.chat.chatbot import BotContext, chat
from career_bot.core.config import Settings
from career_bot.data.models import CandidateProfile, CareerPreferences


class ToolFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_tool_calling_loop_runs_skill_gap():
    llm = ToolFakeModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "skill_gap_analysis", "args": {"target_skills": ["Python", "Spark"]}, "id": "call_1"}
        ]),
        AIMessage(content="You already know Python; learn Spark next."),
    ])
    ctx = BotContext(Settings(openrouter_api_key=""), llm, CandidateProfile(skills=["Python"]), CareerPreferences())
    answer, tools = chat("What am I missing for a data engineer role?", [], ctx)
    assert "Spark" in answer
    assert tools[0]["name"] == "skill_gap_analysis"
    assert '"missing": ["Spark"]' in tools[0]["output"]


def test_validate_question_rejects_empty_and_long():
    import pytest

    from career_bot.chat.chatbot import MAX_QUESTION_CHARS, validate_question

    assert validate_question("  Which skills grow?  ") == "Which skills grow?"
    with pytest.raises(ValueError):
        validate_question("   ")
    with pytest.raises(ValueError):
        validate_question("x" * (MAX_QUESTION_CHARS + 1))
