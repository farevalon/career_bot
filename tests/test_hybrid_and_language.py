"""Hybrid search (BM25 + vectors fused by RRF) and multi-language answers."""
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel, FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from career_bot.assessment import analysis
from career_bot.chat.chatbot import BotContext, chat
from career_bot.core.config import LANGUAGES, Settings
from career_bot.data.models import CandidateProfile, CareerPreferences
from career_bot.data.session_io import SAVED_SETTINGS
from career_bot.retrieval import rag

DOCS = [
    Document(page_content="Analytical thinking is the top core skill employers name.", metadata={"source": "WEF"}),
    Document(page_content="MLOps engineers deploy and monitor ML models.", metadata={"source": "StepStone"}),
    Document(page_content="Green skills and environmental stewardship grow fastest.", metadata={"source": "WEF"}),
    Document(page_content="Datenanalyse und Führungskompetenz sind gefragt.", metadata={"source": "Arbeitsagentur"}),
]


# ---------- BM25 ----------
def test_tokenize_keeps_unicode_words():
    assert rag.tokenize("Führungskompetenz, MLOps & AI!") == ["führungskompetenz", "mlops", "ai"]


def test_bm25_ranks_exact_keyword_first_and_drops_non_matches():
    index = rag.BM25(DOCS)
    hits = index.search("MLOps monitoring", k=4)
    assert hits[0].metadata["source"] == "StepStone"
    assert len(hits) == 1  # documents without any query term are not returned


def test_bm25_rare_terms_weigh_more():
    index = rag.BM25(DOCS)
    assert index.score("green", 2) > index.score("skill", 0)  # "green" is in one doc; "skill" is common-ish


def test_bm25_respects_metadata_filter():
    index = rag.BM25(DOCS)
    assert index.search("skills", k=4, where={"source": "StepStone"}) == []
    assert all(d.metadata["source"] == "WEF" for d in index.search("skills", k=4, where={"source": "WEF"}))


# ---------- hybrid retrieve ----------
class Store:
    """Fake Chroma store: vector search always returns the first document; `get` exposes every chunk."""

    _collection_name = "fake"

    class embeddings:
        @staticmethod
        def embed_documents(texts):
            return [[0.0] for _ in texts]

    def __init__(self, docs):
        self.docs, self.get_calls = docs, 0

    def similarity_search_by_vector(self, vector, k, filter=None):
        return self.docs[:1]

    def get(self, include):
        self.get_calls += 1
        return {"ids": [str(i) for i in range(len(self.docs))], "documents": [d.page_content for d in self.docs],
                "metadatas": [d.metadata for d in self.docs]}


def test_hybrid_adds_keyword_hits_that_vector_search_missed():
    rag._BM25_CACHE.clear()
    store = Store(DOCS)
    vector_only = rag.retrieve("MLOps", store, llm=None, translate=False)
    hybrid = rag.retrieve("MLOps", store, llm=None, translate=False, hybrid=True)
    assert [d.metadata["source"] for d in vector_only] == ["WEF"]
    assert "StepStone" in [d.metadata["source"] for d in hybrid]


def test_keyword_index_is_cached_until_the_collection_changes():
    rag._BM25_CACHE.clear()
    store = Store(DOCS)
    first = rag.keyword_index(store)
    assert rag.keyword_index(store) is first
    store.docs = [*DOCS, Document(page_content="new chunk", metadata={})]
    assert rag.keyword_index(store) is not first


# ---------- multi-language ----------
def test_assessment_prompts_receive_the_language():
    seen = []

    class Spy(FakeListChatModel):
        def invoke(self, value, *a, **k):
            seen.append(value.to_string())
            return super().invoke(value, *a, **k)

    profile, prefs = CandidateProfile(), CareerPreferences()
    analysis.project_strategy(profile, prefs, "assessment", Spy(responses=["x"]), "Concise", "Español")
    assert "in Español" in seen[0]


def test_chat_system_prompt_uses_the_settings_language():
    seen = []

    class Spy(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, messages, *a, **k):
            seen.append(messages[0].content)
            return super().invoke(messages, *a, **k)

    settings = Settings(openrouter_api_key="", language="Deutsch")
    chat("Welche Fähigkeiten brauche ich?", [], BotContext(settings, Spy(responses=[AIMessage("ok")]), None,
                                                          CareerPreferences()))
    assert "Answer in Deutsch" in seen[0]


def test_language_and_hybrid_are_saved_with_sessions():
    assert {"language", "rag_hybrid"} <= set(SAVED_SETTINGS)
    assert Settings().language == LANGUAGES[0] == "English"
    assert Settings().rag_hybrid is True
