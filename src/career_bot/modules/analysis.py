"""Generation pipelines behind the Industry Analysis, Strategic Development and Personal Development tabs."""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from career_bot.modules import knowledge_base as kb
from career_bot.modules.config import DETAIL_LEVELS, Settings
from career_bot.modules.market_data import JobPosting, fetch_job_market, summarize_postings, summary_to_text
from career_bot.modules.models import (
    CandidateProfile,
    CareerPreferences,
    profile_to_text,
    search_keywords,
    seniority_level,
)
from career_bot.modules.prompts import get_prompt
from career_bot.modules.rag import format_docs, retrieve


@dataclass
class MarketContext:
    keywords: str
    location: str
    postings: list[JobPosting] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    wef_docs: list[Document] = field(default_factory=list)


def _run(prompt_name: str, llm, detail: str = "Detailed", **variables) -> str:
    variables["detail"] = DETAIL_LEVELS.get(detail, DETAIL_LEVELS["Detailed"])
    return (get_prompt(prompt_name) | llm | StrOutputParser()).invoke(variables)


def gather_market_context(profile: CandidateProfile, prefs: CareerPreferences, settings: Settings, llm) -> MarketContext:
    """Step 1: retrieve job postings (scraping / APIs) and WEF passages (RAG)."""
    keywords = search_keywords(profile, prefs)
    postings, errors = fetch_job_market(keywords, prefs.location, settings.job_sources, settings.max_jobs_per_source)
    ctx = MarketContext(keywords, prefs.location, postings, summarize_postings(postings, profile.skills), errors)

    if settings.sources.get("wef"):
        try:
            if kb.collection_size(kb.WEF_COLLECTION, settings) == 0:
                kb.ingest_wef_reports(settings)
            question = (
                f"Future demand, fastest-growing skills and job growth or decline for {keywords} "
                f"in {', '.join(profile.industries) or 'the candidate industry'}"
            )
            ctx.wef_docs = retrieve(
                question, kb.get_store(kb.WEF_COLLECTION, settings), llm,
                translate=settings.rag_query_translation, top_n=settings.rag_top_n,
            )
        except Exception as exc:
            ctx.errors["wef"] = f"WEF retrieval failed: {exc}"

    try:
        kb.index_postings(postings, settings)
    except Exception as exc:
        ctx.errors["indexing"] = f"Postings not indexed for chat: {exc}"
    return ctx


def assess_industry(
    ctx: MarketContext, profile: CandidateProfile, prefs: CareerPreferences, llm, detail: str = "Detailed"
) -> str:
    """Step 2: LLM assessment of the retrieved information."""
    return _run(
        "industry_assessment", llm, detail,
        profile=profile_to_text(profile, prefs),
        keywords=ctx.keywords,
        location=ctx.location,
        market_summary=summary_to_text(ctx.summary),
        wef_context=format_docs(ctx.wef_docs) or "No WEF context available.",
    )


def project_strategy(
    profile: CandidateProfile, prefs: CareerPreferences, assessment: str, llm, detail: str = "Detailed"
) -> str:
    return _run(
        "strategic_projection", llm, detail,
        profile=profile_to_text(profile, prefs),
        assessment=assessment or "Not generated yet; rely on the profile and general WEF trends.",
    )


def build_development_plan(
    profile: CandidateProfile, prefs: CareerPreferences, assessment: str, strategy: str, llm,
    detail: str = "Detailed",
) -> str:
    return _run(
        "development_plan", llm, detail,
        profile=profile_to_text(profile, prefs),
        years=f"{profile.years_of_experience:g}",
        seniority=seniority_level(profile.years_of_experience),
        assessment=assessment or "Not generated yet.",
        strategy=strategy or "Not generated yet.",
    )
