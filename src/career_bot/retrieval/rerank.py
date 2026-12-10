"""Second-stage reranking: a cross-encoder through OpenRouter's /rerank endpoint, or the chat model as a reranker.

Vector search and BM25 score the query and each chunk separately; a cross-encoder reads them together and gives a
better relevance score. Retrieval therefore fetches a wider candidate pool (`settings.rag_candidates`), fuses it,
and lets the reranker pick the passages that reach the LLM. `LLM_RERANKER` uses the chat model instead (one call
per search): slower and dearer than a cross-encoder, but available where an account's guardrails block the
rerank models.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import requests
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from career_bot.core import usage
from career_bot.core.config import LLM_RERANKER, Settings
from career_bot.core.prompts import get_prompt

MAX_DOC_CHARS = 4000  # per document sent to the reranker; chunks are far shorter, this only bounds odd inputs
Reranker = Callable[[str, list[Document]], list[Document]]


def rerank(query: str, docs: list[Document], settings: Settings, timeout: int = 30) -> list[Document]:
    """Return `docs` ordered by the reranker's relevance score, stored as `metadata["rerank_score"]`."""
    if not docs:
        return []
    resp = requests.post(
        f"{settings.base_url}/rerank",
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}", "X-Title": "Career Consultant Bot"},
        json={
            "model": settings.rerank_model,
            "query": query,
            "documents": [d.page_content[:MAX_DOC_CHARS] for d in docs],
            "top_n": len(docs),
        },
        timeout=timeout,
    )
    if not resp.ok:
        try:
            reason = resp.json()["error"]["message"]
        except Exception:
            reason = resp.text[:300]
        raise RuntimeError(f"Reranking with {settings.rerank_model} failed ({resp.status_code}): {reason}")
    data = resp.json()
    used = data.get("usage") or {}
    usage.record_usage("rerank", settings.rerank_model, {
        "prompt_tokens": used.get("total_tokens", 0), "total_tokens": used.get("total_tokens", 0),
        "cost": used.get("cost"),
    } if used else None)
    ranked = []
    for item in data.get("results", []):
        doc = docs[item["index"]]
        ranked.append(Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "rerank_score": round(float(item["relevance_score"]), 4)},
        ))
    return ranked


class PassageScore(BaseModel):
    index: int = Field(description="Passage number as given in the list")
    score: int = Field(ge=0, le=10, description="Relevance to the query, 0-10")


class PassageScores(BaseModel):
    scores: list[PassageScore]


def llm_rerank(query: str, docs: list[Document], llm, max_chars: int = 1200) -> list[Document]:
    """Order `docs` by relevance scores from the chat model; unscored passages keep their order at the end."""
    if not docs:
        return []
    passages = "\n\n".join(f"[{i}] {d.page_content[:max_chars]}" for i, d in enumerate(docs))
    chain = get_prompt("rerank") | llm.with_structured_output(PassageScores, method="function_calling")
    result: PassageScores = chain.invoke({"query": query, "passages": passages})
    scores = {s.index: s.score for s in result.scores if 0 <= s.index < len(docs)}
    order = sorted(range(len(docs)), key=lambda i: -scores.get(i, -1))  # stable: ties keep the fused order
    return [
        Document(page_content=docs[i].page_content,
                 metadata={**docs[i].metadata, "rerank_score": scores[i] / 10} if i in scores else docs[i].metadata)
        for i in order
    ]


def get_reranker(settings: Settings, llm=None) -> Reranker | None:
    """The reranker to use, or None when reranking is off or no API key is set. With `LLM_RERANKER` as the model,
    `llm` (or a new chat model at temperature 0) scores the passages."""
    if not settings.rag_rerank or not settings.openrouter_api_key:
        return None
    if settings.rerank_model == LLM_RERANKER:
        from career_bot.core.llm import get_llm

        return partial(llm_rerank, llm=llm or get_llm(settings, temperature=0.0))
    return partial(rerank, settings=settings)
