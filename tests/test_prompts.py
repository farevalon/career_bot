import pytest

from career_bot.core.prompts import get_prompt, load_prompt_text

EXPECTED = {
    "cv_extraction": {"cv_text"},
    "query_translation": {"question", "n"},
    "industry_assessment": {"profile", "keywords", "location", "market_summary", "wef_context", "detail", "language"},
    "strategic_projection": {"profile", "assessment", "detail", "language"},
    "development_plan": {"profile", "years", "seniority", "assessment", "strategy", "detail", "language"},
    "rerank": {"query", "passages"},
    "judge_fit_answer": {"position", "profile", "question", "expected_recommendation", "expected_points",
                         "must_avoid", "human_centered_notes", "context", "answer"},
}


@pytest.mark.parametrize("name,variables", EXPECTED.items())
def test_prompt_variables(name, variables):
    assert set(get_prompt(name).input_variables) == variables


def test_chat_system_formats():
    text = load_prompt_text("chat_system").format(
        profile="P", assessment="A", follow_up_instructions="F", language="Deutsch"
    )
    assert "P" in text and "A" in text and "Answer in Deutsch" in text


def test_prompts_dir_is_found():
    from career_bot.core.config import PROMPTS_DIR
    assert (PROMPTS_DIR / "cv_extraction.md").is_file()


def test_missing_prompt_has_helpful_error():
    with pytest.raises(FileNotFoundError, match="CAREER_BOT_ROOT"):
        load_prompt_text("does_not_exist")
