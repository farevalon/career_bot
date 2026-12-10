"""Advanced RAG: query translation (multi-query + step-back), hybrid search (vectors + BM25 keywords),
Reciprocal Rank Fusion, cross-encoder reranking and a per-document diversity cap."""
from __future__ import annotations

import logging
import math
import re
from collections import Counter

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from career_bot.core.prompts import get_prompt

log = logging.getLogger(__name__)
_BULLET = re.compile(r"^\s*(\d+[.)]|[-*•])\s*")
_TOKEN = re.compile(r"\w+", re.UNICODE)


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


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens (Unicode-aware, so German or Spanish words stay whole); single characters dropped."""
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1]


class BM25:
    """Okapi BM25 keyword ranking over a fixed list of documents (the keyword half of hybrid search).

    Exact terms such as "MLOps", "SAP" or "green skills" can rank low in embedding space; BM25 scores them by term
    frequency, rarity across the corpus (IDF) and document length.
    """

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tokens = [Counter(tokenize(d.page_content)) for d in docs]
        self.lengths = [sum(t.values()) for t in self.tokens]
        self.avg_length = sum(self.lengths) / len(docs) if docs else 0.0
        df = Counter(term for t in self.tokens for term in t)
        n = len(docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def score(self, query: str, i: int) -> float:
        tf, length = self.tokens[i], self.lengths[i]
        norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
        return sum(
            self.idf[term] * tf[term] * (self.k1 + 1) / (tf[term] + norm)
            for term in set(tokenize(query)) if term in tf
        )

    def search(self, query: str, k: int = 4, where: dict | None = None) -> list[Document]:
        """Top-k documents with a positive score, optionally restricted to metadata equal to `where`."""
        candidates = [
            i for i, d in enumerate(self.docs)
            if not where or all(d.metadata.get(key) == value for key, value in where.items())
        ]
        scored = sorted(((self.score(query, i), i) for i in candidates), reverse=True)
        return [self.docs[i] for score, i in scored[:k] if score > 0]


_BM25_CACHE: dict[tuple[str, int], BM25] = {}


def keyword_index(store) -> BM25:
    """BM25 index over every chunk in a Chroma store, rebuilt only when the collection changes size."""
    data = store.get(include=["documents", "metadatas"])
    key = (getattr(store, "_collection_name", str(id(store))), len(data["ids"]))
    if key not in _BM25_CACHE:
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"], strict=True)
        ]
        _BM25_CACHE[key] = BM25(docs)
    return _BM25_CACHE[key]


def chroma_filter(where: dict | None) -> dict | None:
    """Chroma needs `$and` to combine several equality conditions; one condition stays as it is."""
    if not where or len(where) == 1:
        return where or None
    return {"$and": [{key: value} for key, value in where.items()]}


def limit_per_doc(docs: list[Document], max_per_doc: int | None, key: str = "job_id") -> list[Document]:
    """Keep at most `max_per_doc` chunks with the same `metadata[key]`, so one long posting can't fill the context.
    Chunks without the key are always kept."""
    if not max_per_doc:
        return docs
    counts: Counter = Counter()
    kept = []
    for doc in docs:
        doc_id = doc.metadata.get(key)
        if doc_id is None or counts[doc_id] < max_per_doc:
            kept.append(doc)
            if doc_id is not None:
                counts[doc_id] += 1
    return kept


def retrieve(
    question: str, store, llm, translate: bool = True, k: int = 4, top_n: int = 6, where: dict | None = None,
    hybrid: bool = False, reranker=None, candidates: int = 20, max_per_doc: int | None = None, fallback: bool = True,
) -> list[Document]:
    """Query translation -> per variant: vector search, plus BM25 keyword search when `hybrid` -> RRF
    -> optional reranking of the fused candidates -> per-document cap -> top_n.

    `where` restricts both searches to chunks whose metadata matches (structured retrieval). With a `reranker`,
    every search fetches more results so the reranker has `candidates` passages to choose from; if the reranker
    fails, the RRF order is used (or the error is raised with `fallback=False`, e.g. in evaluations).
    """
    queries = translate_query(question, llm) if translate else [question]
    if reranker:
        k = max(k, candidates // len(queries))
    # One embeddings request for all query variants instead of one request per query.
    vectors = store.embeddings.embed_documents(queries)
    results = [store.similarity_search_by_vector(v, k=k, filter=chroma_filter(where)) for v in vectors]
    if hybrid:
        index = keyword_index(store)
        results += [index.search(q, k=k, where=where) for q in queries]
    fused = reciprocal_rank_fusion(results, top_n=candidates if reranker else top_n * 3)
    if reranker:
        try:
            fused = reranker(question, fused)
        except Exception as exc:  # reranking improves the order but is not required for an answer
            if not fallback:
                raise
            log.warning("Reranking failed, using the fused order: %s", exc)
    return limit_per_doc(fused, max_per_doc)[:top_n]


def doc_label(doc: Document) -> str:
    """Citation label: title and employer for job descriptions, source and page for report chunks."""
    meta = doc.metadata
    if meta.get("title"):
        return ", ".join(x for x in (meta["title"], meta.get("company"), meta.get("source")) if x)
    return f"{meta.get('source', 'unknown')}, p. {meta.get('page', '-')}"


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] ({doc_label(d)}) {d.page_content}" for i, d in enumerate(docs, start=1))
