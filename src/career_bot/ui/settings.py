"""Settings tab: model, performance, sources, retrieval, knowledge base, usage and cost, session."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from career_bot.core import usage
from career_bot.core.config import EMBEDDING_OPTIONS, LANGUAGES, MODEL_OPTIONS, REASONING_OPTIONS, RERANK_OPTIONS
from career_bot.data import job_descriptions as jd
from career_bot.data import session_io
from career_bot.retrieval import knowledge_base as kb
from career_bot.ui import state
from career_bot.ui.common import SOURCE_LABELS, money, select


def settings_tab() -> None:
    st.subheader("Settings")
    s = st.session_state.settings

    with st.expander("Model", icon=":material/smart_toy:", expanded=True):
        _model_section(s)
    with st.expander("Performance", icon=":material/speed:"):
        _performance_section(s)
    with st.expander("Data sources", icon=":material/database:"):
        for key, label in SOURCE_LABELS.items():
            s.sources[key] = st.checkbox(label, s.sources.get(key, True), key=f"src_{key}")
        s.max_jobs_per_source = st.slider("Postings per source", 5, 50, s.max_jobs_per_source, 5)
    with st.expander("Retrieval", icon=":material/manage_search:"):
        _retrieval_section(s)
    with st.expander("Knowledge base", icon=":material/library_books:"):
        _knowledge_base_section(s)
    with st.expander("Usage and cost", icon=":material/payments:"):
        _usage_settings_section()
    with st.expander("Session", icon=":material/save:"):
        _session_section(s)


def _model_section(s) -> None:
    c1, c2 = st.columns(2)
    s.model = select(c1, "Chat model", MODEL_OPTIONS, s.model)
    s.embedding_model = select(
        c2, "Embedding model", EMBEDDING_OPTIONS, s.embedding_model,
        help="Each embedding model has its own knowledge base; rebuild WEF after switching.",
    )
    s.temperature = st.slider("Temperature", 0.0, 1.0, s.temperature, 0.05)
    c1, c2 = st.columns(2)
    s.max_tokens = int(c1.number_input(
        "Maximum tokens per response", min_value=256, max_value=32000, value=s.max_tokens, step=256,
        help="Upper limit for each answer. With reasoning on, reasoning tokens count toward this limit, so raise "
             "it for detailed assessments.",
    ))
    s.reasoning_effort = select(
        c2, "Reasoning effort", REASONING_OPTIONS, s.reasoning_effort,
        help="Sent to OpenRouter as reasoning.effort. 'default' lets the model decide; 'none' disables reasoning. "
             "Ignored by models without reasoning support. Higher effort means deeper analysis, more tokens and cost.",
    )

    s.language = select(
        st, "Answer language", LANGUAGES, s.language, accept_new_options=True,
        help="Language of the assessments and chat answers. Pick one or type another. The WEF report is English; "
             "searches are translated automatically, so questions in any language work.",
    )


def _performance_section(s) -> None:
    c1, c2 = st.columns(2, vertical_alignment="bottom")
    s.parallel = c1.toggle(
        "Run independent operations in parallel", s.parallel,
        help="Job sources and WEF retrieval are fetched together, the assessment and profile match run together, "
             "the chat runs several tool calls at once, and embedding batches and report downloads are sent "
             "concurrently. Turn off to run everything one step at a time (easier to debug).",
    )
    s.max_workers = c2.slider(
        "Maximum parallel workers", 2, 8, s.max_workers, disabled=not s.parallel,
        help="How many requests may run at the same time. Higher is faster but can hit OpenRouter or job-site "
             "rate limits.",
    )


def _retrieval_section(s) -> None:
    s.rag_query_translation = st.toggle("Query translation (multi-query + step-back)", s.rag_query_translation)
    s.rag_hybrid = st.toggle(
        "Hybrid search (vectors + BM25 keywords)", s.rag_hybrid,
        help="Adds keyword (BM25) results to the vector results and fuses both lists by rank. Helps with exact terms "
             "such as tool names or acronyms.",
    )
    s.rag_top_n = st.slider("Passages passed to the LLM", 2, 12, s.rag_top_n)
    c1, c2 = st.columns(2, vertical_alignment="bottom")
    s.rag_rerank = c1.toggle(
        "Rerank results", s.rag_rerank,
        help="A cross-encoder re-scores the fused candidates and keeps the most relevant passages. One small extra "
             "call per search.",
    )
    s.rerank_model = select(c2, "Reranker", RERANK_OPTIONS, s.rerank_model, disabled=not s.rag_rerank)


def _knowledge_base_section(s) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("WEF chunks", kb.collection_size(kb.WEF_COLLECTION, s))
    c2.metric("Indexed postings", kb.collection_size(kb.JOBS_COLLECTION, s))
    c3.metric("Job-description chunks", kb.collection_size(kb.JD_COLLECTION, s))
    urls = st.text_area("WEF report PDF URLs (one per line)", "\n".join(s.wef_report_urls), height=80)
    s.wef_report_urls = [u.strip() for u in urls.splitlines() if u.strip()]
    if st.button("Build WEF knowledge base"):
        spinner = st.spinner("Downloading, chunking and embedding reports — this can take a few minutes…")
        with usage.feature("Knowledge base"), spinner:
            try:
                st.success(f"Indexed {kb.ingest_wef_reports(s)} chunks.")
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")
    if st.button(
        "Download and index job descriptions", help="About 100 full postings for Senior Data Scientist, Lead Data "
        "Scientist and Senior Research Scientist from the Bundesagentur für Arbeit, used by the chat.",
    ):
        with usage.feature("Knowledge base"), st.spinner("Downloading about 100 job descriptions and embedding them…"):
            try:
                jobs = jd.collect(max_workers=s.workers)
                jd.save(jobs, s.job_descriptions_path)
                st.success(f"Indexed {len(jobs)} job descriptions ({kb.index_job_descriptions(jobs, s)} chunks).")
            except Exception as exc:
                st.error(f"Download or indexing failed: {exc}")


def _session_section(s) -> None:
    st.caption("Save the session from the sidebar. Load a saved session (.json) here to continue where you left off.")
    uploaded = st.file_uploader("Load a saved session", type=["json"], key="session_upload")
    c1, c2 = st.columns(2)
    if c1.button("Restore session", disabled=uploaded is None, icon=":material/upload:"):
        try:
            restored = session_io.restore(json.loads(uploaded.getvalue()))
            session_io.apply_settings(s, restored.pop("settings"))
            st.session_state.usage = restored.pop("usage")
            for key, value in restored.items():
                st.session_state[key] = value
            st.toast("Session restored.", icon=":material/check:")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not restore the session: {exc}")
    if c2.button("Reset session (keeps settings and costs)"):
        state.reset()
        st.rerun()


def _usage_settings_section() -> None:
    tracker: usage.UsageTracker = st.session_state.usage
    c1, c2, c3 = st.columns(3)
    c1.metric("Total cost", money(tracker.total_cost))
    c2.metric("Total tokens", f"{tracker.total_tokens:,}")
    c3.metric("API calls", tracker.calls)
    if not tracker.calls:
        st.caption("No API calls yet in this session.")
        return
    st.dataframe(
        pd.DataFrame(tracker.by_feature()),
        hide_index=True,
        column_config={
            "feature": "Feature",
            "calls": "Calls",
            "tokens": st.column_config.NumberColumn("Tokens", format="localized"),
            "cost": st.column_config.NumberColumn("Cost (USD)", format="$%.4f"),
        },
        alt="Token usage and cost per app feature.",
    )
    calls = pd.DataFrame(tracker.to_dicts()).iloc[::-1]
    if st.toggle(f"Show per-call log ({tracker.calls})", key="show_call_log"):
        st.dataframe(
            calls,
            hide_index=True,
            column_config={"cost": st.column_config.NumberColumn("cost", format="$%.6f")},
            alt="Every API call with its token counts and cost.",
        )
        st.caption(
            "cost_source: *openrouter* = reported by OpenRouter, *estimated* = from the model price list, "
            "*n/a* = price unknown."
        )
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download usage (CSV)", calls.to_csv(index=False), "api_usage.csv", "text/csv", icon=":material/download:"
    )
    if c2.button("Reset cost counter"):
        tracker.reset()
        st.rerun()
