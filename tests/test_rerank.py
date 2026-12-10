"""Reranking through OpenRouter's /rerank endpoint, and its place in the retrieval pipeline."""
import pytest
from langchain_core.documents import Document

from career_bot.core import usage
from career_bot.core.config import Settings
from career_bot.retrieval import rag, rerank

DOCS = [Document(page_content=f"chunk {i}", metadata={"job_id": f"j{i // 2}"}) for i in range(6)]


class Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code, self.ok, self.text = data, status, status < 400, str(data)

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_rerank_orders_by_score_and_records_cost(monkeypatch):
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, auth=headers["Authorization"], **json)
        return Resp({"results": [{"index": 2, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.12}],
                     "usage": {"total_tokens": 300, "cost": 0.000006}})

    tracker = usage.UsageTracker()
    usage.activate(tracker)
    monkeypatch.setattr(rerank.requests, "post", fake_post)
    settings = Settings(openrouter_api_key="sk-test", rerank_model="cohere/rerank-5-fast")
    ranked = rerank.rerank("lead a team", DOCS[:3], settings)
    assert [d.page_content for d in ranked] == ["chunk 2", "chunk 0"]
    assert ranked[0].metadata["rerank_score"] == 0.91 and "rerank_score" not in DOCS[2].metadata
    assert sent["url"].endswith("/rerank") and sent["auth"] == "Bearer sk-test"
    assert sent["model"] == "cohere/rerank-5-fast" and sent["top_n"] == 3
    record = tracker.records[-1]
    assert (record.kind, record.total_tokens, record.cost) == ("rerank", 300, 0.000006)
    assert record.cost_source == "openrouter"
    usage.activate(usage.UsageTracker())


def test_rerank_empty_input_makes_no_call(monkeypatch):
    monkeypatch.setattr(rerank.requests, "post", lambda *a, **k: pytest.fail("no request expected"))
    assert rerank.rerank("q", [], Settings(openrouter_api_key="k")) == []


def test_get_reranker_needs_toggle_and_key():
    assert rerank.get_reranker(Settings(openrouter_api_key="k", rag_rerank=True)) is not None
    assert rerank.get_reranker(Settings(openrouter_api_key="k", rag_rerank=False)) is None
    assert rerank.get_reranker(Settings(openrouter_api_key="", rag_rerank=True)) is None


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]


class FakeStore:
    embeddings = FakeEmbeddings()

    def __init__(self):
        self.calls = []

    def similarity_search_by_vector(self, vector, k, filter):
        self.calls.append((k, filter))
        return DOCS[:k]


def test_retrieve_widens_the_pool_reranks_and_caps_chunks_per_doc():
    store = FakeStore()
    reranker_input = {}

    def reverse(query, docs):
        reranker_input["n"] = len(docs)
        return list(reversed(docs))

    docs = rag.retrieve("q", store, None, translate=False, top_n=3, reranker=reverse, candidates=6, max_per_doc=1)
    assert store.calls[0][0] == 6  # k raised to the candidate pool
    assert reranker_input["n"] == 6
    assert [d.page_content for d in docs] == ["chunk 5", "chunk 3", "chunk 1"]  # one chunk per job


def test_retrieve_falls_back_to_fused_order_when_reranker_fails():
    def broken(query, docs):
        raise RuntimeError("rerank down")

    docs = rag.retrieve("q", FakeStore(), None, translate=False, top_n=2, reranker=broken, candidates=4)
    assert [d.page_content for d in docs] == ["chunk 0", "chunk 1"]


def test_chroma_filter_combines_conditions():
    assert rag.chroma_filter(None) is None
    assert rag.chroma_filter({"source": "X"}) == {"source": "X"}
    assert rag.chroma_filter({"a": 1, "b": 2}) == {"$and": [{"a": 1}, {"b": 2}]}


def test_limit_per_doc_keeps_docs_without_key():
    docs = [*DOCS, Document(page_content="report", metadata={"source": "WEF"})]
    assert len(rag.limit_per_doc(docs, 1)) == 4
    assert rag.limit_per_doc(docs, None) == docs


def test_doc_label_for_postings_and_reports():
    assert rag.doc_label(Document(page_content="", metadata={"title": "Lead DS", "company": "Acme"})) == "Lead DS, Acme"
    assert rag.doc_label(Document(page_content="", metadata={"source": "WEF", "page": 4})) == "WEF, p. 4"


def test_rerank_error_names_the_reason(monkeypatch):
    blocked = {"error": {"message": "Model blocked by guardrail"}}
    monkeypatch.setattr(rerank.requests, "post", lambda *a, **k: Resp(blocked, status=404))
    with pytest.raises(RuntimeError, match="cohere/rerank-5-fast failed \\(404\\): Model blocked by guardrail"):
        rerank.rerank("q", DOCS[:2], Settings(openrouter_api_key="k", rerank_model="cohere/rerank-5-fast"))


class FakeScorer:
    """Chat-model stand-in for the LLM reranker: scores passages from a fixed table."""

    def __init__(self, scores):
        self.scores, self.prompts = scores, []

    def with_structured_output(self, schema, method):
        from langchain_core.runnables import RunnableLambda

        def run(prompt_value):
            self.prompts.append(prompt_value.to_string())
            return schema(scores=[{"index": i, "score": s} for i, s in self.scores.items()])

        return RunnableLambda(run)


def test_llm_rerank_orders_by_score_and_keeps_unscored_last():
    scorer = FakeScorer({0: 2, 1: 9, 2: 9, 7: 10})  # index 7 does not exist and is ignored
    ranked = rerank.llm_rerank("lead a team", DOCS[:4], scorer)
    assert [d.page_content for d in ranked] == ["chunk 1", "chunk 2", "chunk 0", "chunk 3"]
    assert ranked[0].metadata["rerank_score"] == 0.9 and "rerank_score" not in ranked[-1].metadata
    assert "[3] chunk 3" in scorer.prompts[0] and "lead a team" in scorer.prompts[0]
    assert rerank.llm_rerank("q", [], scorer) == []


def test_get_reranker_llm_option_uses_given_model():
    scorer = FakeScorer({0: 1})
    reranker = rerank.get_reranker(Settings(openrouter_api_key="k", rerank_model=rerank.LLM_RERANKER), scorer)
    assert reranker("q", DOCS[:1])[0].metadata["rerank_score"] == 0.1


def test_retrieve_without_fallback_raises():
    def broken(query, docs):
        raise RuntimeError("rerank down")

    with pytest.raises(RuntimeError, match="rerank down"):
        rag.retrieve("q", FakeStore(), None, translate=False, reranker=broken, fallback=False)
