"""Retrieval metrics and judge-versus-human agreement. Pure functions, no API calls."""
from __future__ import annotations

import math
from collections.abc import Sequence


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    """Share of the first k results that are relevant (missing results count as not relevant)."""
    return sum(relevant[:k]) / k if k else 0.0


def hit_at_k(relevant: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevant[:k]) else 0.0


def reciprocal_rank(relevant: Sequence[bool]) -> float:
    """1 / rank of the first relevant result, 0 when none is relevant."""
    return next((1.0 / rank for rank, rel in enumerate(relevant, start=1) if rel), 0.0)


def ndcg_at_k(relevant: Sequence[bool], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    dcg = sum(1.0 / math.log2(rank + 1) for rank, rel in enumerate(relevant[:k], start=1) if rel)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, sum(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(relevant: Sequence[bool], k: int) -> dict[str, float]:
    return {
        f"precision@{k}": precision_at_k(relevant, k), f"hit@{k}": hit_at_k(relevant, k),
        "mrr": reciprocal_rank(relevant), f"ndcg@{k}": ndcg_at_k(relevant, k),
    }


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    """Column means of metric dicts with the same keys."""
    if not rows:
        return {}
    return {key: round(sum(r[key] for r in rows) / len(rows), 3) for key in rows[0]}


def weighted_kappa(a: Sequence[int], b: Sequence[int], low: int = 1, high: int = 5) -> float:
    """Quadratic weighted Cohen's kappa for two raters' integer scores on the same items (1.0 = full agreement)."""
    if len(a) != len(b) or not a:
        raise ValueError("Both raters need the same, non-empty list of items.")
    cats = range(low, high + 1)
    n = len(a)
    observed = {(i, j): 0 for i in cats for j in cats}
    for x, y in zip(a, b, strict=True):
        observed[(x, y)] += 1
    row = {i: sum(observed[(i, j)] for j in cats) for i in cats}
    col = {j: sum(observed[(i, j)] for i in cats) for j in cats}
    span = (high - low) ** 2 or 1
    weight = {(i, j): (i - j) ** 2 / span for i in cats for j in cats}
    obs = sum(weight[c] * observed[c] for c in observed) / n
    exp = sum(weight[(i, j)] * row[i] * col[j] for i in cats for j in cats) / (n * n)
    return 1.0 if exp == 0 else round(1 - obs / exp, 3)


def agreement(a: Sequence[int], b: Sequence[int]) -> dict[str, float]:
    """Exact agreement, agreement within one point, and quadratic weighted kappa."""
    pairs = list(zip(a, b, strict=True))
    return {
        "items": len(pairs),
        "exact": round(sum(x == y for x, y in pairs) / len(pairs), 3),
        "within_1": round(sum(abs(x - y) <= 1 for x, y in pairs) / len(pairs), 3),
        "weighted_kappa": weighted_kappa(a, b),
    }
