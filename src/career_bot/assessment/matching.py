"""Embedding similarity between the candidate profile and job-market postings (cosine similarity).

Produces an overall match per position plus a breakdown per profile dimension (skills, experience, ...),
which the Job market analysis tab draws as radar (spider) charts.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from career_bot.data.market_data import JobPosting
from career_bot.data.models import CandidateProfile, CareerPreferences, profile_to_text


@dataclass
class PositionMatch:
    title: str
    company: str
    source: str
    url: str
    overall: float
    by_dimension: dict[str, float] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.title} — {self.company}" if self.company else self.title


@dataclass
class MatchResult:
    dimensions: list[str]
    positions: list[PositionMatch]  # sorted by overall match, best first

    def to_dict(self) -> dict:
        return {"dimensions": self.dimensions, "positions": [asdict(p) for p in self.positions]}

    @classmethod
    def from_dict(cls, data: dict) -> MatchResult:
        return cls(data["dimensions"], [PositionMatch(**p) for p in data["positions"]])


def profile_dimensions(profile: CandidateProfile, prefs: CareerPreferences) -> dict[str, str]:
    """Texts for each profile dimension; empty dimensions are dropped."""
    dims = {
        "Skills": ", ".join(profile.skills),
        "Experience": " ".join(filter(None, [profile.current_role, profile.experience_summary])),
        "Industries": ", ".join(profile.industries),
        "Education & certifications": "; ".join([*profile.education, *profile.certifications]),
        "Target role & goal": " ".join(filter(None, [prefs.target_role, prefs.career_goal])),
    }
    return {name: text for name, text in dims.items() if text.strip()}


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def unique_postings(postings: list[JobPosting]) -> list[JobPosting]:
    seen: dict[tuple[str, str], JobPosting] = {}
    for p in postings:
        seen.setdefault((p.title.strip().lower(), p.company.strip().lower()), p)
    return list(seen.values())


def match_profile_to_postings(
    profile: CandidateProfile, prefs: CareerPreferences, postings: list[JobPosting], embeddings
) -> MatchResult:
    """Embed the profile (whole + per dimension) and every posting in one batch, then score by cosine similarity."""
    postings = unique_postings(postings)
    dims = profile_dimensions(profile, prefs)
    if not postings:
        return MatchResult(list(dims), [])
    texts = [profile_to_text(profile, prefs), *dims.values(), *(p.to_text() for p in postings)]
    vectors = embeddings.embed_documents(texts)
    profile_vec, dim_vecs, post_vecs = vectors[0], vectors[1:1 + len(dims)], vectors[1 + len(dims):]

    matches = [
        PositionMatch(
            title=p.title, company=p.company, source=p.source, url=p.url,
            overall=round(cosine(profile_vec, vec), 4),
            by_dimension={name: round(cosine(dvec, vec), 4) for name, dvec in zip(dims, dim_vecs, strict=True)},
        )
        for p, vec in zip(postings, post_vecs, strict=True)
    ]
    return MatchResult(list(dims), sorted(matches, key=lambda m: -m.overall))


def radar_max(values: list[float]) -> float:
    """Upper bound for the radar axes: a little above the best score, rounded up to 0.1 (max 1)."""
    return min(1.0, math.ceil((max(values, default=0) + 0.05) * 10) / 10) or 1.0
