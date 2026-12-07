"""Generation pipelines behind the Job Market Analysis, Strategic Development and Personal Development tabs."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from career_bot.assessment.matching import MatchResult, match_profile_to_postings
from career_bot.core.config import DETAIL_LEVELS, Settings
from career_bot.core.parallel import TaskGroup
from career_bot.core.prompts import get_prompt
from career_bot.data.market_data import JobPosting, fetch_job_market, summarize_postings, summary_to_text
from career_bot.data.models import (
    CandidateProfile,
    CareerPreferences,
    profile_to_text,
    search_keywords,
    seniority_level,
)
from career_bot.retrieval import knowledge_base as kb
from career_bot.retrieval.rag import format_docs, retrieve


@dataclass
class MarketContext:
    keywords: str
    location: str
    postings: list[JobPosting] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    wef_docs: list[Document] = field(default_factory=list)


def _run(prompt_name: str, llm, detail: str = "Detailed", language: str = "English", **variables) -> str:
    variables["detail"] = DETAIL_LEVELS.get(detail, DETAIL_LEVELS["Detailed"])
    variables["language"] = language
    return (get_prompt(prompt_name) | llm | StrOutputParser()).invoke(variables)


def _wef_passages(keywords: str, profile: CandidateProfile, settings: Settings, llm) -> tuple[list[Document], str]:
    """Returns (documents, error message or "")."""
    if not settings.sources.get("wef"):
        return [], ""
    try:
        if kb.collection_size(kb.WEF_COLLECTION, settings) == 0:
            kb.ingest_wef_reports(settings)
        question = (
            f"Future demand, fastest-growing skills and job growth or decline for {keywords} "
            f"in {', '.join(profile.industries) or 'the candidate industry'}"
        )
        docs = retrieve(
            question, kb.get_store(kb.WEF_COLLECTION, settings), llm,
            translate=settings.rag_query_translation, top_n=settings.rag_top_n, hybrid=settings.rag_hybrid,
        )
        return docs, ""
    except Exception as exc:
        return [], f"WEF retrieval failed: {exc}"


def match_profile(
    profile: CandidateProfile, prefs: CareerPreferences, postings: list[JobPosting], settings: Settings
) -> MatchResult | None:
    """Embedding similarity between the profile and the postings (None when there are no postings)."""
    if not postings:
        return None
    return match_profile_to_postings(profile, prefs, postings, kb.get_embeddings(settings))


def _safe(fn, *args) -> tuple:
    """Run fn and return (result, "") or (None, error message), so one side task cannot sink the step."""
    try:
        return fn(*args), ""
    except Exception as exc:
        return None, str(exc)


@dataclass
class JobMarketResult:
    ctx: MarketContext
    assessment: str
    match: MatchResult | None
    match_error: str = ""


def run_job_market_step(
    profile: CandidateProfile, prefs: CareerPreferences, settings: Settings, llm, detail: str = "Detailed",
    on_progress: Callable[[str], None] = lambda message: None,
) -> JobMarketResult:
    """Job market analysis, with every task started as soon as its inputs are ready:

        job postings ──┬─> profile match (embeddings) ──────────────┐
                       ├─> index postings for the chat ─────────────┤
        WEF passages ──┴─> LLM job market assessment ───────────────┴─> result

    With parallelism off (settings.workers == 1) the same tasks run one after another.
    on_progress is only called from the calling thread, so it may write to the UI.
    """
    keywords = search_keywords(profile, prefs)
    with TaskGroup(settings.workers) as tasks:
        on_progress("Collecting job postings and WEF insights…")
        jobs = tasks.submit(
            fetch_job_market, keywords, prefs.location, settings.job_sources, settings.max_jobs_per_source,
            settings.workers,
        )
        wef = tasks.submit(_wef_passages, keywords, profile, settings, llm)

        postings, errors = jobs.result()
        on_progress(f"{len(postings)} postings collected. Matching your profile and indexing them for the chat…")
        match = tasks.submit(_safe, match_profile, profile, prefs, postings, settings)
        index = tasks.submit(_safe, kb.index_postings, postings, settings)

        wef_docs, wef_error = wef.result()
        ctx = MarketContext(
            keywords, prefs.location, postings, summarize_postings(postings, profile.skills), errors, wef_docs
        )
        if wef_error:
            ctx.errors["wef"] = wef_error
        on_progress(f"{len(wef_docs)} WEF passages retrieved. Writing the job market analysis…")
        assessment = assess_industry(ctx, profile, prefs, llm, detail, settings.language)

        match_result, match_error = match.result()
        _, index_error = index.result()
    if index_error:
        ctx.errors["indexing"] = f"Postings not indexed for chat: {index_error}"
    return JobMarketResult(ctx, assessment, match_result, match_error)


def assess_industry(
    ctx: MarketContext, profile: CandidateProfile, prefs: CareerPreferences, llm, detail: str = "Detailed",
    language: str = "English",
) -> str:
    """Step 2: LLM assessment of the retrieved information."""
    return _run(
        "industry_assessment", llm, detail, language,
        profile=profile_to_text(profile, prefs),
        keywords=ctx.keywords,
        location=ctx.location,
        market_summary=summary_to_text(ctx.summary),
        wef_context=format_docs(ctx.wef_docs) or "No WEF context available.",
    )


def project_strategy(
    profile: CandidateProfile, prefs: CareerPreferences, assessment: str, llm, detail: str = "Detailed",
    language: str = "English",
) -> str:
    return _run(
        "strategic_projection", llm, detail, language,
        profile=profile_to_text(profile, prefs),
        assessment=assessment or "Not generated yet; rely on the profile and general WEF trends.",
    )


def build_development_plan(
    profile: CandidateProfile, prefs: CareerPreferences, assessment: str, strategy: str, llm,
    detail: str = "Detailed", language: str = "English",
) -> str:
    return _run(
        "development_plan", llm, detail, language,
        profile=profile_to_text(profile, prefs),
        years=f"{profile.years_of_experience:g}",
        seniority=seniority_level(profile.years_of_experience),
        assessment=assessment or "Not generated yet.",
        strategy=strategy or "Not generated yet.",
    )
