"""Tools the chatbot can call. Built per request so they can read the current session context."""
from __future__ import annotations

import contextlib
import json
from typing import TYPE_CHECKING, Literal

from langchain_core.tools import tool

from career_bot.data.job_descriptions import POSITIONS
from career_bot.data.market_data import fetch_job_market
from career_bot.data.models import compute_skill_gap
from career_bot.retrieval import knowledge_base as kb
from career_bot.retrieval.rag import format_docs, retrieve
from career_bot.retrieval.rerank import get_reranker

if TYPE_CHECKING:
    from career_bot.chat.chatbot import BotContext

MAX_TOOL_INPUT = 200  # characters; tool arguments are model-generated, so keep them bounded


def _clip(text: str) -> str:
    return (text or "").strip()[:MAX_TOOL_INPUT]


def build_tools(ctx: BotContext) -> list:
    def _search(collection: str, query: str, empty_msg: str, where: dict | None = None) -> str:
        if kb.collection_size(collection, ctx.settings) == 0:
            return empty_msg
        s = ctx.settings
        docs = retrieve(
            _clip(query), kb.get_store(collection, s), ctx.llm,
            translate=s.rag_query_translation, top_n=s.rag_top_n, where=where, hybrid=s.rag_hybrid,
            reranker=get_reranker(s, ctx.llm), candidates=s.rag_candidates, max_per_doc=s.max_chunks_per_doc,
        )
        return format_docs(docs) or "No relevant passages found."

    @tool
    def search_wef_reports(query: str) -> str:
        """Search World Economic Forum Future of Jobs reports for trends on skills, job growth and decline,
        technology adoption and workforce strategies. Use for questions about future demand or macro trends."""
        return _search(kb.WEF_COLLECTION, query, "The WEF knowledge base is empty. Build it in the Settings tab.")

    @tool
    def search_collected_jobs(
        query: str, source: Literal["LinkedIn", "StepStone", "Arbeitsagentur"] | None = None
    ) -> str:
        """Semantic search over job postings collected earlier (LinkedIn, StepStone, Arbeitsagentur).
        Use to find example roles, employers, titles or locations. Pass `source` to search one job board only."""
        where = {"source": source} if source else None
        return _search(kb.JOBS_COLLECTION, query, "No postings collected yet. Run the assessment first.", where)

    @tool
    def search_job_descriptions(
        query: str, position: Literal["Senior Data Scientist", "Lead Data Scientist", "Senior Research Scientist"]
        | None = None,
    ) -> str:
        """Semantic search over about 100 full job descriptions for Senior Data Scientist, Lead Data Scientist and
        Senior Research Scientist roles in Germany (tasks, required skills, qualifications, seniority signals).
        Use to judge how the candidate's background fits one of these positions. Pass `position` to search one
        position only."""
        where = {"position": position} if position in POSITIONS else None
        return _search(
            kb.JD_COLLECTION, query,
            "The job-description corpus is empty. Download it in Settings -> Knowledge base.", where,
        )

    @tool
    def live_job_search(keywords: str, location: str = "") -> str:
        """Fetch current job openings live from LinkedIn, StepStone and the Bundesagentur für Arbeit
        for the given keywords and location. Use when the user wants fresh openings."""
        if not _clip(keywords):
            return "Give the job title or keywords to search for."
        postings, errors = fetch_job_market(
            _clip(keywords), _clip(location) or ctx.prefs.location, ctx.settings.job_sources, limit=5,
            max_workers=ctx.settings.workers,
        )
        with contextlib.suppress(Exception):  # indexing for later searches is optional
            kb.index_postings(postings, ctx.settings)
        lines = [f"- {p.title} | {p.company} | {p.location} | {p.source} | {p.url}" for p in postings[:15]]
        if errors:
            lines.append(f"Sources with problems: {', '.join(errors)}")
        return "\n".join(lines) or "No postings found."

    @tool
    def skill_gap_analysis(target_skills: list[str]) -> str:
        """Compare the candidate's CV skills with the skills required for a target role.
        Returns matched skills, missing skills and coverage (0-1)."""
        have = ctx.profile.skills if ctx.profile else []
        return json.dumps(compute_skill_gap(have, [_clip(s) for s in target_skills[:50]]))

    return [
        search_wef_reports, search_collected_jobs, search_job_descriptions, live_job_search, skill_gap_analysis,
    ]
