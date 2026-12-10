"""End-to-end tests of main.py with Streamlit's headless AppTest. The LLM and the pipelines are faked."""
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from career_bot.assessment import analysis
from career_bot.assessment.analysis import JobMarketResult, MarketContext
from career_bot.core.config import Settings
from career_bot.data.market_data import JobPosting
from career_bot.data.models import CandidateProfile
from career_bot.ui import state

MAIN = str(Path(__file__).resolve().parents[1] / "main.py")


class ToolFake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def app(**session) -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=60)
    at.session_state["settings"] = Settings(openrouter_api_key="test-key")
    for key, value in session.items():
        at.session_state[key] = value
    return at.run()


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_app_renders_all_tabs_without_errors():
    at = app()
    assert not at.exception
    labels = [t.label.split(": ", 1)[-1] for t in at.tabs]  # labels start with a :material/...: icon
    assert labels == [
        "User information", "Job market analysis", "Strategic development", "Personal development",
        "Career chat", "Settings",
    ]
    assert at.title[0].value == "Career Consultant Bot"


def test_assessment_button_disabled_until_profile_exists():
    assert button(app(), "Generate assessment").disabled
    assert not button(app(profile=CandidateProfile(skills=["Python"])), "Generate assessment").disabled


def test_chat_answers_with_tool_call_and_follow_ups(monkeypatch):
    llm = ToolFake(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "skill_gap_analysis", "args": {"target_skills": ["Python", "MLOps"]}, "id": "1"}
        ]),
        AIMessage(content="You have Python; add MLOps.\nFOLLOW-UP QUESTIONS:\n- How do I learn MLOps?"),
    ])
    monkeypatch.setattr(state, "get_llm", lambda: llm)
    at = app(profile=CandidateProfile(skills=["Python"]))
    at.chat_input[0].set_value("What am I missing for an ML engineer role?").run()

    assert not at.exception
    reply = at.session_state.chat_history[-1]
    assert reply["content"] == "You have Python; add MLOps."
    assert reply["tools"][0]["name"] == "skill_gap_analysis"
    assert '"missing": ["MLOps"]' in reply["tools"][0]["output"]
    assert reply["follow_ups"] == ["How do I learn MLOps?"]


def test_chat_shows_error_when_api_key_missing():
    at = AppTest.from_file(MAIN, default_timeout=60)
    at.session_state["settings"] = Settings(openrouter_api_key="")
    at.run()
    at.chat_input[0].set_value("Hello").run()
    assert any("OPENROUTER_API_KEY" in e.value for e in at.error)
    assert at.session_state.chat_history == []
    assert any("OPENROUTER_API_KEY" in w.value for w in at.warning)  # banner under the title


def test_no_key_banner_and_starter_questions_when_key_set():
    at = app()
    assert not any("OPENROUTER_API_KEY" in w.value for w in at.warning)
    assert "Which skills will matter most for my role by 2030?" in at.pills[0].options


def test_progress_strip_and_markdown_downloads():
    at = app(profile=CandidateProfile(), assessment="## A", strategy="## S", plan="## P")
    assert not at.exception
    assert any("green-badge[✓ 2 Assessment]" in m.value for m in at.markdown)
    labels = {b.label for b in at.get("download_button")}
    assert {"Download analysis (Markdown)", "Download projection (Markdown)", "Download plan (Markdown)"} <= labels


def test_generate_assessment_fills_all_three_tabs(monkeypatch):
    ctx = MarketContext("Data Scientist", "Berlin", [JobPosting("Data Scientist", "Acme", "Berlin", "LinkedIn")],
                        {"total": 1, "by_source": {"LinkedIn": 1}, "top_titles": [("Data Scientist", 1)]})
    monkeypatch.setattr(state, "get_llm", lambda: object())
    monkeypatch.setattr(analysis, "run_job_market_step",
                        lambda *a, **k: JobMarketResult(ctx, "## Market snapshot\nStrong demand.", None))
    monkeypatch.setattr(analysis, "project_strategy", lambda *a, **k: "## Strategic paths\nLead a team.")
    monkeypatch.setattr(analysis, "build_development_plan", lambda *a, **k: "## First 3 months\nShip a project.")

    at = app(profile=CandidateProfile(skills=["Python"], years_of_experience=6))
    button(at, "Generate assessment").click().run()

    assert not at.exception
    assert at.session_state.assessment.startswith("## Market snapshot")
    assert at.session_state.strategy.startswith("## Strategic paths")
    assert at.session_state.plan.startswith("## First 3 months")
    assert at.session_state.market.postings[0].company == "Acme"


def test_failed_assessment_step_is_reported(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(state, "get_llm", lambda: object())
    monkeypatch.setattr(analysis, "run_job_market_step", boom)
    at = app(profile=CandidateProfile())
    button(at, "Generate assessment").click().run()
    assert any("Job market analysis failed: network down" in e.value for e in at.error)


@pytest.mark.parametrize("label", ["Reset session (keeps settings and costs)"])
def test_reset_session_clears_results(label):
    at = app(profile=CandidateProfile(), assessment="old", chat_history=[{"role": "user", "content": "hi"}])
    button(at, label).click().run()
    assert at.session_state.profile is None
    assert at.session_state.assessment == ""
    assert at.session_state.chat_history == []
