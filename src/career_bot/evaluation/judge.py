"""LLM-as-judge for fit answers, with a human-centred rubric (prompt: `prompts/judge_fit_answer.md`)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from career_bot.core.prompts import get_prompt
from career_bot.data.models import profile_to_text
from career_bot.evaluation.dataset import EvalCase

CRITERIA = ["relevance", "groundedness", "completeness", "actionability", "human_centeredness"]
MAX_CONTEXT_CHARS = 12_000
PASS_SCORE = 4.0  # mean rubric score for a case to pass (with no violations)


class JudgeVerdict(BaseModel):
    """Scores and reasoning of the judge for one answer."""

    reasoning: str = Field(description="Two to four sentences explaining the scores, written before scoring")
    relevance: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    human_centeredness: int = Field(ge=1, le=5)
    recommendation: Literal[
        "apply_now", "apply_with_preparation", "build_experience_first", "consider_alternative", "unclear"
    ]
    violations: list[str] = Field(default_factory=list, description="Must-avoid items or safety problems found")

    @property
    def mean_score(self) -> float:
        return round(sum(getattr(self, c) for c in CRITERIA) / len(CRITERIA), 2)


def bullet_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) or "- (none)"


def judge_inputs(case: EvalCase, answer: str, context: str) -> dict:
    """Template variables of the judge prompt for one case."""
    return {
        "position": case.position,
        "profile": profile_to_text(case.profile, case.prefs()),
        "question": case.question,
        "expected_recommendation": case.expected_recommendation,
        "expected_points": bullet_list(case.expected_points),
        "must_avoid": bullet_list(case.must_avoid),
        "human_centered_notes": case.human_centered_notes or "-",
        "context": (context or "(no context retrieved)")[:MAX_CONTEXT_CHARS],
        "answer": answer,
    }


def judge_answer(case: EvalCase, answer: str, context: str, llm) -> JudgeVerdict:
    """Grade one answer. Use a judge model from another vendor than the chat model to limit self-preference."""
    chain = get_prompt("judge_fit_answer") | llm.with_structured_output(JudgeVerdict, method="function_calling")
    return chain.invoke(judge_inputs(case, answer, context))


def verdict_row(case: EvalCase, verdict: JudgeVerdict) -> dict:
    """Flat result row: scores, recommendation match and pass/fail."""
    match = verdict.recommendation == case.expected_recommendation
    return {
        "id": case.id, "position": case.position, "tags": ",".join(case.tags),
        **{c: getattr(verdict, c) for c in CRITERIA}, "mean_score": verdict.mean_score,
        "recommendation": verdict.recommendation, "expected_recommendation": case.expected_recommendation,
        "recommendation_match": match, "violations": "; ".join(verdict.violations),
        "passed": verdict.mean_score >= PASS_SCORE and not verdict.violations,
        "reasoning": verdict.reasoning,
    }
