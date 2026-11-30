from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from career_bot.modules.rag import format_docs, parse_queries, reciprocal_rank_fusion, translate_query


def test_parse_queries_strips_bullets():
    assert parse_queries("1. skills 2030\n- AI jobs\n\n• green economy", 5) == ["skills 2030", "AI jobs", "green economy"]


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
