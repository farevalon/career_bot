"""Token and cost tracking for every OpenRouter API call (chat completions and embeddings).

The active tracker lives in a ContextVar so library code (LLM callbacks, the embeddings client) can record
usage without knowing about Streamlit. The app activates the session's tracker at the start of every run.
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache

import requests
from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger(__name__)
_LOCK = threading.Lock()  # records can arrive from several worker threads at once
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class UsageRecord:
    timestamp: str
    feature: str
    kind: str  # "chat", "embedding" or "rerank"
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    cost_source: str = "n/a"  # "openrouter" (reported), "estimated" (from price list) or "n/a"


@dataclass
class UsageTracker:
    records: list[UsageRecord] = field(default_factory=list)

    def add(self, record: UsageRecord) -> None:
        with _LOCK:
            self.records.append(record)

    def reset(self) -> None:
        self.records.clear()

    @property
    def total_cost(self) -> float:
        return sum(r.cost for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def calls(self) -> int:
        return len(self.records)

    def by_feature(self) -> list[dict]:
        groups: dict[str, dict] = {}
        for r in self.records:
            g = groups.setdefault(r.feature, {"feature": r.feature, "calls": 0, "tokens": 0, "cost": 0.0})
            g["calls"] += 1
            g["tokens"] += r.total_tokens
            g["cost"] += r.cost
        return sorted(groups.values(), key=lambda g: -g["cost"])

    def to_dicts(self) -> list[dict]:
        return [asdict(r) for r in self.records]

    @classmethod
    def from_dicts(cls, rows: list[dict]) -> UsageTracker:
        return cls([UsageRecord(**row) for row in rows])


_DEFAULT_TRACKER = UsageTracker()  # used outside Streamlit (scripts, tests)
_active: ContextVar[UsageTracker | None] = ContextVar("usage_tracker", default=None)
_feature: ContextVar[str] = ContextVar("usage_feature", default="Other")


def activate(tracker: UsageTracker) -> None:
    _active.set(tracker)


def current() -> UsageTracker:
    return _active.get() or _DEFAULT_TRACKER


@contextmanager
def feature(name: str):
    """Label every API call made inside the block, e.g. `with usage.feature("Career chat"): ...`."""
    token = _feature.set(name)
    try:
        yield
    finally:
        _feature.reset(token)


# ---------- pricing ----------
@lru_cache(maxsize=2)
def _price_list(base_url: str) -> dict[str, tuple[float, float]]:
    """USD per token (prompt, completion) for every OpenRouter model. Empty dict if the lookup fails."""
    prices: dict[str, tuple[float, float]] = {}
    for path in ("/models", "/embeddings/models", "/rerank/models"):
        try:
            resp = requests.get(base_url + path, timeout=15)
            resp.raise_for_status()
            for m in resp.json().get("data", []):
                p = m.get("pricing") or {}
                prices[m["id"]] = (float(p.get("prompt") or 0), float(p.get("completion") or 0))
        except Exception as exc:  # pricing is best effort
            log.info("Price lookup %s failed: %s", path, exc)
    return prices


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int, base_url: str = OPENROUTER_BASE_URL):
    """Return the estimated USD cost, or None when the model's price is unknown."""
    price = _price_list(base_url).get(model)
    if price is None:
        return None
    return prompt_tokens * price[0] + completion_tokens * price[1]


# ---------- recording ----------
def record_usage(kind: str, model: str, usage: dict | None) -> UsageRecord | None:
    """Normalise an OpenAI/OpenRouter `usage` object and add it to the active tracker."""
    if not usage:
        return None
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("completion_tokens_details") or usage.get("output_token_details") or {}
    reasoning = int(details.get("reasoning_tokens") or details.get("reasoning") or 0)
    total = int(usage.get("total_tokens") or prompt + completion)

    cost, source = usage.get("cost"), "openrouter"
    if cost is None:
        cost, source = estimate_cost(model, prompt, completion), "estimated"
    if cost is None:
        cost, source = 0.0, "n/a"

    record = UsageRecord(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        feature=_feature.get(),
        kind=kind,
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        total_tokens=total,
        cost=float(cost),
        cost_source=source,
    )
    current().add(record)
    return record


class UsageCallbackHandler(BaseCallbackHandler):
    """LangChain callback that records the usage of every chat-completion call."""

    run_inline = True

    def __init__(self, model: str):
        self.model = model

    def on_llm_end(self, response, **kwargs) -> None:
        usage = (response.llm_output or {}).get("token_usage")
        if not usage:  # fall back to the message's usage metadata
            try:
                usage = dict(response.generations[0][0].message.usage_metadata or {})
            except (IndexError, AttributeError):
                usage = None
        try:
            record_usage("chat", self.model, usage)
        except Exception as exc:  # tracking must never break a request
            log.warning("Could not record usage: %s", exc)
