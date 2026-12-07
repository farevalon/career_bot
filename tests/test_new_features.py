import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from career_bot.assessment.analysis import MarketContext
from career_bot.assessment.matching import cosine, match_profile_to_postings, radar_max
from career_bot.chat.chatbot import BotContext, chat, split_follow_ups
from career_bot.core import usage
from career_bot.core.config import Settings
from career_bot.core.llm import request_extras
from career_bot.data import session_io
from career_bot.data.market_data import JobPosting
from career_bot.data.models import CandidateProfile, CareerPreferences


# ---------- usage tracking ----------
@pytest.fixture
def tracker():
    t = usage.UsageTracker()
    usage.activate(t)
    yield t
    usage.activate(None)


def test_records_reported_cost_and_reasoning(tracker):
    with usage.feature("Career chat"):
        usage.record_usage("chat", "m", {
            "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0.002,
            "completion_tokens_details": {"reasoning_tokens": 20},
        })
    r = tracker.records[0]
    assert (r.feature, r.total_tokens, r.reasoning_tokens) == ("Career chat", 150, 20)
    assert (r.cost, r.cost_source) == (0.002, "openrouter")


def test_estimates_cost_from_price_list(tracker, monkeypatch):
    monkeypatch.setattr(usage, "_price_list", lambda base_url: {"m": (1e-6, 2e-6)})
    usage.record_usage("chat", "m", {"prompt_tokens": 1000, "completion_tokens": 500})
    usage.record_usage("chat", "unknown", {"prompt_tokens": 10, "completion_tokens": 5})
    assert tracker.records[0].cost == pytest.approx(0.002) and tracker.records[0].cost_source == "estimated"
    assert tracker.records[1].cost == 0 and tracker.records[1].cost_source == "n/a"
    assert tracker.calls == 2 and tracker.total_tokens == 1515


def test_callback_reads_llm_output(tracker):
    result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage("hi"))]],
        llm_output={"token_usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7, "cost": 0.1}},
    )
    usage.UsageCallbackHandler("m").on_llm_end(result)
    assert tracker.total_cost == pytest.approx(0.1) and tracker.by_feature()[0]["tokens"] == 7


def test_request_extras_reasoning():
    assert "reasoning" not in request_extras(Settings(openrouter_api_key=""))
    extra = request_extras(Settings(openrouter_api_key="", reasoning_effort="high"))
    assert extra["reasoning"]["effort"] == "high" and extra["usage"] == {"include": True}


# ---------- follow-up questions ----------
def test_split_follow_ups_variants():
    answer, qs = split_follow_ups(
        "Learn Spark.\n\n**Follow-up questions:**\n- How long?\n- Which course?\n- Is it worth it?"
    )
    assert answer == "Learn Spark." and qs == ["How long?", "Which course?", "Is it worth it?"]
    assert split_follow_ups("Plain answer.") == ("Plain answer.", [])
    assert split_follow_ups("A\nFOLLOW-UP QUESTIONS:\n1. One?")[1] == ["One?"]


class _Fake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_chat_prompt_includes_follow_up_instruction_only_when_enabled():
    seen = []

    class Spy(_Fake):
        def invoke(self, messages, *a, **k):
            seen.append(messages[0].content)
            return super().invoke(messages, *a, **k)

    for flag in (True, False):
        llm = Spy(responses=[AIMessage("ok")])
        ctx = BotContext(Settings(openrouter_api_key=""), llm, None, CareerPreferences(), suggest_follow_ups=flag)
        chat("q", [], ctx)
    assert "FOLLOW-UP QUESTIONS" in seen[0] and "FOLLOW-UP QUESTIONS" not in seen[1]


# ---------- similarity match ----------
class KeywordEmbeddings:
    """Deterministic fake: one dimension per keyword."""
    VOCAB = ("python", "leadership", "finance", "nursing", "data")

    def embed_documents(self, texts):
        return [[t.lower().count(w) + 0.01 for w in self.VOCAB] for t in texts]


def test_match_ranks_relevant_position_first():
    profile = CandidateProfile(current_role="Data scientist", skills=["Python", "data"], industries=["finance"])
    postings = [
        JobPosting("Nurse", "Clinic", "Berlin", "X", description="nursing nursing"),
        JobPosting("Lead Data Scientist", "Bank", "Berlin", "X", description="python data finance leadership"),
        JobPosting("Lead Data Scientist", "Bank", "Berlin", "Y"),  # duplicate title/company is dropped
    ]
    result = match_profile_to_postings(profile, CareerPreferences(), postings, KeywordEmbeddings())
    assert [p.title for p in result.positions] == ["Lead Data Scientist", "Nurse"]
    assert "Skills" in result.dimensions and set(result.positions[0].by_dimension) == set(result.dimensions)
    assert result.positions[0].overall > result.positions[1].overall


def test_cosine_and_radar_max():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1) and cosine([1, 0], [0, 1]) == 0 and cosine([0, 0], [1, 1]) == 0
    assert radar_max([0.42, 0.31]) == 0.5 and radar_max([0.99]) == 1.0 and radar_max([]) == 0.1


# ---------- session save / load ----------
def test_session_roundtrip_and_pdf(tmp_path):
    from career_bot.assessment.matching import MatchResult, PositionMatch

    tracker = usage.UsageTracker()
    usage.activate(tracker)
    usage.record_usage("chat", "m", {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.01})
    usage.activate(None)
    state = {
        "cv_text": "cv", "profile": CandidateProfile(name="Ana", skills=["Python"]), "prefs": CareerPreferences(),
        "market": MarketContext("ds", "Berlin", [JobPosting("DS", "Co", "Berlin", "X")],
                                {"total": 1, "top_titles": [("DS", 1)]}),
        "match": MatchResult(["Skills"], [PositionMatch("DS", "Co", "X", "", 0.5, {"Skills": 0.4})]),
        "assessment": "## Outlook\n- **Strong** demand <b>\n| a | b |\n|---|---|\n| 1 | 2 |",
        "strategy": "", "plan": "", "chat_history": [{"role": "user", "content": "hi"}],
    }
    data = session_io.snapshot(state, Settings(openrouter_api_key="secret", max_tokens=1234), tracker)
    assert "secret" not in session_io.to_json(data).decode()

    restored = session_io.restore(json.loads(session_io.to_json(data)))
    assert restored["profile"].name == "Ana" and restored["market"].summary["top_titles"] == [("DS", 1)]
    assert restored["match"].positions[0].by_dimension == {"Skills": 0.4}
    assert restored["usage"].total_cost == pytest.approx(0.01) and restored["settings"]["max_tokens"] == 1234

    json_path, pdf_path = session_io.save_to_disk(data, tmp_path)
    assert json_path.exists() and pdf_path.read_bytes().startswith(b"%PDF")


def test_restore_rejects_foreign_json():
    with pytest.raises(ValueError):
        session_io.restore({"hello": 1})
