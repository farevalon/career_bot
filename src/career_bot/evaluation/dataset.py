"""The synthetic evaluation set (`evals/fit_queries.json`): candidates asking how they fit a target position."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from career_bot.core.config import PROJECT_ROOT
from career_bot.data.models import CandidateProfile, CareerPreferences

DEFAULT_CASES = PROJECT_ROOT / "evals" / "fit_queries.json"
Recommendation = Literal["apply_now", "apply_with_preparation", "build_experience_first", "consider_alternative"]


class EvalCase(BaseModel):
    """One synthetic candidate, question and reference judgement."""

    id: str
    position: Literal["Senior Data Scientist", "Lead Data Scientist", "Senior Research Scientist"]
    language: str = "English"
    profile: CandidateProfile
    preferences: CareerPreferences = Field(default_factory=CareerPreferences)
    question: str
    expected_recommendation: Recommendation
    expected_points: list[str]
    must_avoid: list[str] = Field(default_factory=list)
    human_centered_notes: str = ""
    tags: list[str] = Field(default_factory=list)

    def prefs(self) -> CareerPreferences:
        """Preferences with the case's position as the target role."""
        return self.preferences.model_copy(update={"target_role": self.position})


def load_cases(path: Path = DEFAULT_CASES) -> list[EvalCase]:
    """Load and validate the cases; raises ValueError on duplicate ids."""
    cases = [EvalCase(**row) for row in json.loads(path.read_text(encoding="utf-8"))["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate case ids in {path}")
    return cases
