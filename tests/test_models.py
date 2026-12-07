from career_bot.data.models import (
    CandidateProfile,
    CareerPreferences,
    compute_skill_gap,
    profile_to_text,
    search_keywords,
    seniority_level,
)


def test_seniority_levels():
    assert [seniority_level(y) for y in (0.5, 3, 7, 12)] == ["Junior", "Mid-level", "Senior", "Lead / Expert"]


def test_skill_gap_case_insensitive():
    gap = compute_skill_gap(["Python", "sql"], ["python", "SQL", "Spark", ""])
    assert gap == {"matched": ["python", "SQL"], "missing": ["Spark"], "coverage": 0.67}


def test_skill_gap_empty_target():
    assert compute_skill_gap(["Python"], [])["coverage"] == 0.0


def test_search_keywords_prefers_target_role():
    profile = CandidateProfile(current_role="Analyst")
    assert search_keywords(profile, CareerPreferences(target_role="")) == "Analyst"
    assert search_keywords(profile, CareerPreferences(target_role="ML Engineer")) == "ML Engineer"


def test_profile_to_text_contains_prefs():
    text = profile_to_text(CandidateProfile(name="Jane", years_of_experience=4), CareerPreferences(location="Berlin"))
    assert "Jane" in text and "Mid-level" in text and "Berlin" in text


def test_preference_defaults():
    prefs = CareerPreferences()
    assert prefs.target_role == "Head of Data Science"
    assert prefs.career_goal  # example goal is pre-filled
