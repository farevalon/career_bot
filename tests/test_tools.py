"""The chatbot tools, with the vector store and job sources faked."""
import json

from langchain_core.documents import Document

from career_bot.chat import tools
from career_bot.chat.chatbot import BotContext
from career_bot.core.config import Settings
from career_bot.data.market_data import JobPosting
from career_bot.data.models import CandidateProfile, CareerPreferences
from career_bot.retrieval import knowledge_base as kb


def make_tools(profile=None):
    ctx = BotContext(Settings(openrouter_api_key="", parallel=False), None, profile, CareerPreferences(location="Bonn"))
    return {t.name: t for t in tools.build_tools(ctx)}


def test_there_are_five_tools_with_descriptions():
    built = make_tools()
    assert set(built) == {
        "search_wef_reports", "search_collected_jobs", "search_job_descriptions", "live_job_search",
        "skill_gap_analysis",
    }
    assert all(t.description for t in built.values())


def test_search_reports_empty_knowledge_base(monkeypatch):
    monkeypatch.setattr(kb, "collection_size", lambda *a: 0)
    assert "empty" in make_tools()["search_wef_reports"].invoke({"query": "AI skills"})


def test_search_collected_jobs_passes_source_filter(monkeypatch):
    seen = {}

    def fake_retrieve(query, store, llm, translate, top_n, where, hybrid, **kwargs):
        seen.update(query=query, where=where, hybrid=hybrid, **kwargs)
        return [Document(page_content="ML Engineer at Acme", metadata={"source": "StepStone"})]

    monkeypatch.setattr(kb, "collection_size", lambda *a: 5)
    monkeypatch.setattr(kb, "get_store", lambda *a: "store")
    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    out = make_tools()["search_collected_jobs"].invoke({"query": "ml " * 200, "source": "StepStone"})
    assert seen["where"] == {"source": "StepStone"}
    assert seen["hybrid"] is True  # hybrid search is on by default
    assert len(seen["query"]) <= tools.MAX_TOOL_INPUT  # model-generated input is clipped
    assert out.startswith("[1] (StepStone")


def test_live_job_search_uses_profile_location_and_survives_index_failure(monkeypatch):
    calls = {}

    def fake_fetch(keywords, location, sources, limit, max_workers):
        calls.update(keywords=keywords, location=location)
        return [JobPosting("Data Engineer", "Beta", "Bonn", "Arbeitsagentur", "https://x")], {"linkedin": "blocked"}

    def broken_index(*a):
        raise RuntimeError("chroma down")

    monkeypatch.setattr(tools, "fetch_job_market", fake_fetch)
    monkeypatch.setattr(kb, "index_postings", broken_index)
    out = make_tools()["live_job_search"].invoke({"keywords": "data engineer"})
    assert calls == {"keywords": "data engineer", "location": "Bonn"}
    assert "Data Engineer | Beta" in out and "Sources with problems: linkedin" in out


def test_live_job_search_rejects_empty_keywords():
    assert "keywords" in make_tools()["live_job_search"].invoke({"keywords": "  "})


def test_skill_gap_analysis_uses_cv_skills():
    out = make_tools(CandidateProfile(skills=["Python", "SQL"]))["skill_gap_analysis"].invoke(
        {"target_skills": ["python", "Spark"]}
    )
    assert json.loads(out) == {"matched": ["python"], "missing": ["Spark"], "coverage": 0.5}


def test_search_job_descriptions_filters_by_position_and_reranks(monkeypatch):
    seen = {}

    def fake_retrieve(query, store, llm, translate, top_n, where, hybrid, reranker, candidates, max_per_doc):
        seen.update(store=store, where=where, reranker=reranker, candidates=candidates, max_per_doc=max_per_doc)
        return [Document(page_content="Lead a team of 5", metadata={"title": "Lead DS", "company": "Acme",
                                                                    "source": "Arbeitsagentur"})]

    monkeypatch.setattr(kb, "collection_size", lambda *a: 5)
    monkeypatch.setattr(kb, "get_store", lambda name, settings: name)
    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    ctx = BotContext(Settings(openrouter_api_key="k", parallel=False), None, None, CareerPreferences())
    tool = {t.name: t for t in tools.build_tools(ctx)}["search_job_descriptions"]
    out = tool.invoke({"query": "team leadership", "position": "Lead Data Scientist"})
    assert seen["store"] == kb.JD_COLLECTION and seen["where"] == {"position": "Lead Data Scientist"}
    assert seen["reranker"] is not None  # reranking is on by default when a key is set
    assert (seen["candidates"], seen["max_per_doc"]) == (20, 2)
    assert out.startswith("[1] (Lead DS, Acme, Arbeitsagentur)")


def test_search_job_descriptions_empty_corpus(monkeypatch):
    monkeypatch.setattr(kb, "collection_size", lambda *a: 0)
    assert "Knowledge base" in make_tools()["search_job_descriptions"].invoke({"query": "skills"})
