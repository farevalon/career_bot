from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from career_bot.retrieval import rag
from career_bot.retrieval.rag import format_docs, parse_queries, reciprocal_rank_fusion, translate_query


def test_parse_queries_strips_bullets():
    raw = "1. skills 2030\n- AI jobs\n\n• green economy"
    assert parse_queries(raw, 5) == ["skills 2030", "AI jobs", "green economy"]


def test_translate_query_keeps_original_first():
    llm = FakeListChatModel(responses=["fastest growing skills\nWhat drives labour-market change?"])
    queries = translate_query("Which skills grow?", llm, n=3)
    assert queries[0] == "Which skills grow?" and len(queries) == 3


def test_rrf_rewards_consensus():
    a, b, c = Document(page_content="a"), Document(page_content="b"), Document(page_content="c")
    fused = reciprocal_rank_fusion([[a, b], [b, c], [b, a]], top_n=2)
    assert [d.page_content for d in fused] == ["b", "a"]


def test_format_docs_numbers_sources():
    text = format_docs([Document(page_content="x", metadata={"source": "WEF", "page": 3})])
    assert text.startswith("[1] (WEF, p. 3) x")


def test_retrieve_passes_metadata_filter():
    from career_bot.retrieval.rag import retrieve

    class Store:
        class embeddings:
            @staticmethod
            def embed_documents(texts):
                return [[0.0] for _ in texts]

        def __init__(self):
            self.filters = []

        def similarity_search_by_vector(self, vector, k, filter=None):
            self.filters.append(filter)
            return [Document(page_content="Data Scientist at Acme", metadata={"source": "LinkedIn"})]

    store = Store()
    docs = retrieve("data jobs", store, llm=None, translate=False, where={"source": "LinkedIn"})
    assert store.filters == [{"source": "LinkedIn"}]
    assert docs[0].metadata["source"] == "LinkedIn"


# ---------- diversity cap, metadata filters, citation labels ----------
CHUNKS = [Document(page_content=f"chunk {i}", metadata={"job_id": f"j{i // 2}"}) for i in range(6)]


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0] for _ in texts]


class FakeStore:
    embeddings = FakeEmbeddings()

    def __init__(self):
        self.filters = []

    def similarity_search_by_vector(self, vector, k, filter):
        self.filters.append(filter)
        return CHUNKS[:k]


def test_retrieve_caps_chunks_per_doc_and_combines_filters():
    store = FakeStore()
    docs = rag.retrieve("q", store, None, translate=False, k=6, top_n=3, max_per_doc=1,
                        where={"position": "Lead Data Scientist", "source": "Arbeitsagentur"})
    assert [d.page_content for d in docs] == ["chunk 0", "chunk 2", "chunk 4"]  # one chunk per job
    assert store.filters[0] == {"$and": [{"position": "Lead Data Scientist"}, {"source": "Arbeitsagentur"}]}


def test_chroma_filter_combines_conditions():
    assert rag.chroma_filter(None) is None
    assert rag.chroma_filter({"source": "X"}) == {"source": "X"}
    assert rag.chroma_filter({"a": 1, "b": 2}) == {"$and": [{"a": 1}, {"b": 2}]}


def test_limit_per_doc_keeps_docs_without_key():
    docs = [*CHUNKS, Document(page_content="report", metadata={"source": "WEF"})]
    assert len(rag.limit_per_doc(docs, 1)) == 4
    assert rag.limit_per_doc(docs, None) == docs


def test_doc_label_for_postings_and_reports():
    assert rag.doc_label(Document(page_content="", metadata={"title": "Lead DS", "company": "Acme"})) == "Lead DS, Acme"
    assert rag.doc_label(Document(page_content="", metadata={"source": "WEF", "page": 4})) == "WEF, p. 4"
