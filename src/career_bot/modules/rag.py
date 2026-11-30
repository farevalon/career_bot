"""Advanced RAG: query translation (multi-query + step-back) and Reciprocal Rank Fusion."""
from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from career_bot.modules.prompts import get_prompt

_BULLET = re.compile(r"^\s*(\d+[.)]|[-*•])\s*")


def parse_queries(raw: str, limit: int) -> list[str]:
    """One item per non-empty line, without list markers (1. / 1) / - / * / •)."""
    queries = [_BULLET.sub("", line).strip() for line in raw.splitlines()]
    return [q for q in queries if q][:limit]


def translate_query(question: str, llm, n: int = 3) -> list[str]:
    """Return the original question plus n reformulations (incl. one broader step-back question)."""
    raw = (get_prompt("query_translation") | llm | StrOutputParser()).invoke({"question": question, "n": n})
    extra = [q for q in parse_queries(raw, n) if q.lower() != question.lower()]
    return [question, *extra]


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60, top_n: int = 6) -> list[Document]:
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = doc.page_content
            docs[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ranked[:top_n]]


def retrieve(question: str, store, llm, translate: bool = True, k: int = 4, top_n: int = 6) -> list[Document]:
    queries = translate_query(question, llm) if translate else [question]
    embeddings = getattr(store, "embeddings", None)
    if len(queries) > 1 and embeddings is not None:
        # One embeddings request for all query variants instead of one request per query.
        results = [store.similarity_search_by_vector(v, k=k) for v in embeddings.embed_documents(queries)]
    else:
        results = [store.similarity_search(q, k=k) for q in queries]
    return reciprocal_rank_fusion(results, top_n=top_n)


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata.get('source', 'unknown')}, p. {d.metadata.get('page', '-')}) {d.page_content}"
        for i, d in enumerate(docs, start=1)
    )
