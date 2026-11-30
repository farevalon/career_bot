"""Tools the chatbot can call. Built per request so they can read the current session context."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from langchain_core.tools import tool

from career_bot.modules.market_data import fetch_job_market
from career_bot.modules.models import compute_skill_gap
from career_bot.modules.rag import format_docs, retrieve

if TYPE_CHECKING:
    from career_bot.modules.chatbot import BotContext


def build_tools(ctx: "BotContext") -> list:
    from career_bot.modules import knowledge_base as kb

    def _search(collection: str, query: str, empty_msg: str) -> str:
        if kb.collection_size(collection, ctx.settings) == 0:
            return empty_msg
        docs = retrieve(
            query, kb.get_store(collection, ctx.settings), ctx.llm,
            translate=ctx.settings.rag_query_translation, top_n=ctx.settings.rag_top_n,
        )
        return format_docs(docs) or "No relevant passages found."

    @tool
    def search_wef_reports(query: str) -> str:
        """Search World Economic Forum Future of Jobs reports for trends on skills, job growth and decline,
        technology adoption and workforce strategies. Use for questions about future demand or macro trends."""
        return _search(kb.WEF_COLLECTION, query, "The WEF knowledge base is empty. Build it in the Settings tab.")

    @tool
    def search_collected_jobs(query: str) -> str:
        """Semantic search over job postings collected earlier (LinkedIn, StepStone, Arbeitsagentur).
        Use to find example roles, employers, titles or locations."""
        return _search(kb.JOBS_COLLECTION, query, "No postings collected yet. Run the industry assessment first.")

    @tool
    def live_job_search(keywords: str, location: str = "") -> str:
        """Fetch current job openings live from LinkedIn, StepStone and the Bundesagentur für Arbeit
        for the given keywords and location. Use when the user wants fresh openings."""
        postings, errors = fetch_job_market(
            keywords, location or ctx.prefs.location, ctx.settings.job_sources, limit=5,
            max_workers=ctx.settings.workers,
        )
        try:
            kb.index_postings(postings, ctx.settings)
        except Exception:
            pass
        lines = [f"- {p.title} | {p.company} | {p.location} | {p.source} | {p.url}" for p in postings[:15]]
        if errors:
            lines.append(f"Sources with problems: {', '.join(errors)}")
        return "\n".join(lines) or "No postings found."

    @tool
    def skill_gap_analysis(target_skills: list[str]) -> str:
        """Compare the candidate's CV skills with the skills required for a target role.
        Returns matched skills, missing skills and coverage (0-1)."""
        have = ctx.profile.skills if ctx.profile else []
        return json.dumps(compute_skill_gap(have, target_skills))

    return [search_wef_reports, search_collected_jobs, live_job_search, skill_gap_analysis]
