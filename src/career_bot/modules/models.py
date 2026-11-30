"""Data models and small pure helpers shared across modules."""
from __future__ import annotations

from pydantic import BaseModel, Field

from career_bot.modules.config import DEFAULT_CAREER_GOAL, TARGET_ROLES


class CandidateProfile(BaseModel):
    """Structured candidate profile extracted from a CV."""

    name: str = Field("", description="Full name of the candidate")
    current_role: str = Field("", description="Most recent or current job title")
    years_of_experience: float = Field(0, description="Total years of professional experience")
    industries: list[str] = Field(default_factory=list, description="Industries the candidate has worked in")
    skills: list[str] = Field(default_factory=list, description="Technical and soft skills, tools, methods")
    education: list[str] = Field(default_factory=list, description="Degrees with institution")
    certifications: list[str] = Field(default_factory=list, description="Professional certifications")
    languages: list[str] = Field(default_factory=list, description="Spoken languages with level if given")
    experience_summary: str = Field("", description="3-5 sentence summary of the career history")


class CareerPreferences(BaseModel):
    target_role: str = TARGET_ROLES[0]
    location: str = "Germany"
    career_goal: str = DEFAULT_CAREER_GOAL


def search_keywords(profile: CandidateProfile, prefs: CareerPreferences) -> str:
    return (prefs.target_role or profile.current_role or "data scientist").strip()


def seniority_level(years: float) -> str:
    if years < 2:
        return "Junior"
    if years < 5:
        return "Mid-level"
    if years < 10:
        return "Senior"
    return "Lead / Expert"


def profile_to_text(profile: CandidateProfile, prefs: CareerPreferences | None = None) -> str:
    lines = [
        f"Name: {profile.name or 'n/a'}",
        f"Current role: {profile.current_role or 'n/a'}",
        f"Years of experience: {profile.years_of_experience:g} ({seniority_level(profile.years_of_experience)})",
        f"Industries: {', '.join(profile.industries) or 'n/a'}",
        f"Skills: {', '.join(profile.skills) or 'n/a'}",
        f"Education: {'; '.join(profile.education) or 'n/a'}",
        f"Certifications: {', '.join(profile.certifications) or 'n/a'}",
        f"Languages: {', '.join(profile.languages) or 'n/a'}",
        f"Experience summary: {profile.experience_summary or 'n/a'}",
    ]
    if prefs:
        lines += [
            f"Target role: {prefs.target_role or 'same as current role'}",
            f"Preferred location: {prefs.location or 'n/a'}",
            f"Career goal: {prefs.career_goal or 'n/a'}",
        ]
    return "\n".join(lines)


def compute_skill_gap(have: list[str], want: list[str]) -> dict:
    owned = {s.strip().lower() for s in have if s.strip()}
    wanted = [s.strip() for s in want if s.strip()]
    matched = [s for s in wanted if s.lower() in owned]
    missing = [s for s in wanted if s.lower() not in owned]
    coverage = round(len(matched) / len(wanted), 2) if wanted else 0.0
    return {"matched": matched, "missing": missing, "coverage": coverage}
