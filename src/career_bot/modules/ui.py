"""Streamlit tabs. Each tab is one function; business logic lives in the other modules."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from career_bot.modules import analysis, chatbot, matching, session_io, state, usage
from career_bot.modules import knowledge_base as kb
from career_bot.modules.config import DETAIL_LEVELS, EMBEDDING_OPTIONS, MODEL_OPTIONS, REASONING_OPTIONS, TARGET_ROLES
from career_bot.modules.cv_parser import extract_text, parse_profile
from career_bot.modules.models import seniority_level

SOURCE_LABELS = {
    "wef": "World Economic Forum reports (RAG)",
    "linkedin": "LinkedIn",
    "stepstone": "StepStone",
    "arbeitsagentur": "Bundesagentur für Arbeit Jobbörse",
}


# ---------- helpers ----------
def _llm():
    try:
        return state.get_llm()
    except ValueError as exc:
        st.error(str(exc))
        return None


def _require_profile() -> bool:
    if st.session_state.profile is None:
        st.info("Upload your CV and extract your profile in the User information tab, then click **Generate assessment** at the top.")
        return False
    return True


def _select(container, label: str, options: list[str], current: str, **kwargs) -> str:
    """Selectbox that keeps a current value even if it is not one of the predefined options."""
    choices = options if current in options or not current else [current, *options]
    return container.selectbox(label, choices, index=choices.index(current) if current in choices else 0, **kwargs)


def _chips(label: str, items: list[str]) -> None:
    if items:
        st.markdown(f"**{label}:** " + " · ".join(items))


def _detail_level(container) -> str:
    """Concise / detailed switch applied to all three assessments."""
    return container.segmented_control(
        "Detail level", list(DETAIL_LEVELS), default="Detailed", required=True, key="detail_level",
        help="Concise: short bullet points per section. Detailed: full explanations with evidence.",
    ) or "Detailed"


def _money(value: float) -> str:
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


def _compute_match() -> None:
    st.session_state.match = analysis.match_profile(
        st.session_state.profile, st.session_state.prefs, st.session_state.market.postings,
        st.session_state.settings,
    )


def _radar(indicators: list[str], series: list[tuple[str, list[float]]], max_value: float, alt: str) -> None:
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item", "valueFormatter": "percent"},
            "legend": {"bottom": 0, "type": "scroll"},
            "radar": {
                "indicator": [
                    {"name": name if len(name) <= 38 else name[:36] + "…", "max": max_value} for name in indicators
                ],
                "radius": "62%",
                "axisName": {"fontSize": 11},
            },
            "series": [{
                "type": "radar",
                "areaStyle": {"opacity": 0.15},
                "data": [{"name": name, "value": values} for name, values in series],
            }],
        },
        height=460,
        alt=alt,
    )


def _match_section() -> None:
    st.markdown("#### Profile match with the job market")
    st.caption(
        "Cosine similarity between embeddings of your profile and of each posting (title, company, location and "
        "snippet where the source provides one). Scores are relative: compare positions with each other, not with 100%."
    )
    result = st.session_state.match
    if result is None:
        if st.button("Compute profile match", icon=":material/radar:"):
            with usage.feature("Job market analysis"), st.spinner("Embedding your profile and the postings…"):
                try:
                    _compute_match()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Match failed: {exc}")
        return
    if not result.positions:
        st.info("No postings to compare with. Generate the analysis with at least one job source enabled.")
        return

    positions = result.positions
    c1, c2 = st.columns(2, gap="large")
    with c1:
        n = len(positions)
        if n > 3:
            n = st.slider("Positions on the chart", 3, min(12, n), min(8, n), key="match_top_n")
        top = positions[:n]
        _radar(
            [p.label for p in top],
            [("Your profile", [p.overall for p in top])],
            matching.radar_max([p.overall for p in top]),
            alt="Radar chart of the overall similarity between the candidate profile and the best-matching positions.",
        )
    with c2:
        labels = {p.label: p for p in positions}
        chosen = st.multiselect(
            "Compare positions by profile dimension", list(labels), default=list(labels)[:3],
            max_selections=5, key="match_compare",
        )
        if chosen and result.dimensions:
            values = [v for label in chosen for v in labels[label].by_dimension.values()]
            _radar(
                result.dimensions,
                [(label, [labels[label].by_dimension.get(d, 0) for d in result.dimensions]) for label in chosen],
                matching.radar_max(values),
                alt="Radar chart comparing selected positions across the candidate's profile dimensions.",
            )

    table = pd.DataFrame([
        {"Position": p.title, "Company": p.company, "Source": p.source, "Match": p.overall, **p.by_dimension,
         "Link": p.url}
        for p in positions
    ])
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Match": st.column_config.ProgressColumn(
                "Match", format="percent", min_value=0.0, max_value=max(p.overall for p in positions) or 1.0
            ),
            **{d: st.column_config.NumberColumn(d, format="percent") for d in result.dimensions},
            "Link": st.column_config.LinkColumn("Link"),
        },
        alt="Table of all postings with their overall and per-dimension similarity to the candidate profile.",
    )
    if st.button("Recompute match", icon=":material/refresh:"):
        st.session_state.match = None
        st.rerun()


# ---------- one button for all assessments ----------
CV_KEY = "cv_file"  # key of the CV uploader in the User information tab


def assessment_panel() -> None:
    """Rendered above the tabs, so the tabs below show the new results in the same run.
    The button becomes available once the profile has been extracted from the CV."""
    ready = st.session_state.profile is not None
    with st.container(border=True, horizontal=True, vertical_alignment="bottom"):
        detail = _detail_level(st)
        clicked = st.button(
            "Generate assessment", type="primary", icon=":material/insights:", disabled=not ready,
            help="Runs the job market analysis, the strategic development projection and the personal "
                 "development plan, in that order.",
        )
    if not ready:
        st.caption("Upload your CV and extract your profile in the User information tab to enable the assessment.")
    if clicked:
        _run_all_assessments(detail)


def _run_all_assessments(detail: str) -> None:
    """Job market analysis -> strategic development -> personal development.

    The tabs run sequentially on purpose: the strategic projection uses the job market analysis, and the
    development plan uses both. Inside the job market step, independent tasks run in parallel
    (see analysis.run_job_market_step).
    """
    llm = _llm()
    if not llm:
        return
    profile, prefs, settings = st.session_state.profile, st.session_state.prefs, st.session_state.settings
    for key in ("market", "match"):
        st.session_state[key] = None
    for key in ("assessment", "strategy", "plan"):
        st.session_state[key] = ""

    step = "Job market analysis"
    with st.status("Generating assessments…", expanded=True) as status:
        try:
            with usage.feature(step):
                st.write("**1/3 Job market analysis**" + (" (independent tasks in parallel)" if
                                                           settings.workers > 1 else ""))
                result = analysis.run_job_market_step(
                    profile, prefs, settings, llm, detail, on_progress=lambda msg: st.write(f"- {msg}")
                )
                st.session_state.market = result.ctx
                st.session_state.assessment = result.assessment
                st.session_state.match = result.match
                if result.match_error:
                    st.warning(f"Profile match skipped: {result.match_error}")

            step = "Strategic development"
            with usage.feature(step):
                st.write("**2/3 Strategic development** (uses the job market analysis)…")
                st.session_state.strategy = analysis.project_strategy(profile, prefs, result.assessment, llm, detail)

            step = "Personal development"
            with usage.feature(step):
                st.write("**3/3 Personal development plan** (uses both previous results)…")
                st.session_state.plan = analysis.build_development_plan(
                    profile, prefs, result.assessment, st.session_state.strategy, llm, detail
                )
            status.update(label="Assessments ready. Open the tabs below to read them.", state="complete",
                          expanded=False)
        except Exception as exc:
            status.update(label=f"Stopped at: {step}", state="error")
            st.error(f"{step} failed: {exc}")


# ---------- tabs ----------
def user_information_tab() -> None:
    st.subheader("User information")
    uploaded = st.file_uploader("Upload your CV", type=["pdf", "docx", "txt", "md"], key=CV_KEY)
    if uploaded is not None and st.session_state.profile is not None and st.session_state.cv_name != uploaded.name:
        st.caption(f"The current profile comes from another file. Extract again to use {uploaded.name}.")
    if st.session_state.pop("_profile_extracted", False):
        st.success("Profile extracted. **Generate assessment** at the top is now available.")
    if st.button("Extract profile from CV", type="primary", disabled=uploaded is None):
        llm = _llm()
        if llm:
            with usage.feature("CV extraction"), st.spinner("Reading your CV…"):
                try:
                    st.session_state.cv_text = extract_text(uploaded.name, uploaded.getvalue())
                    st.session_state.profile = parse_profile(st.session_state.cv_text, llm)
                    st.session_state.cv_name = uploaded.name
                    st.session_state._profile_extracted = True
                except Exception as exc:
                    st.error(f"Could not extract the profile: {exc}")
            if st.session_state.get("_profile_extracted"):
                st.rerun()  # the button above the tabs was drawn before extraction; redraw it enabled

    profile = st.session_state.profile
    if profile:
        c1, c2, c3 = st.columns(3)
        c1.metric("Name", profile.name or "—")
        c2.metric("Current role", profile.current_role or "—")
        c3.metric("Experience", f"{profile.years_of_experience:g} yrs", seniority_level(profile.years_of_experience))
        _chips("Skills", profile.skills)
        _chips("Industries", profile.industries)
        _chips("Education", profile.education)
        _chips("Certifications", profile.certifications)
        _chips("Languages", profile.languages)
        if profile.experience_summary:
            st.markdown(f"**Summary:** {profile.experience_summary}")
        with st.expander("Extracted CV text"):
            st.text(st.session_state.cv_text[:5000])

    st.markdown("#### Career preferences")
    prefs = st.session_state.prefs
    c1, c2 = st.columns(2)
    prefs.target_role = _select(
        c1, "Target role", TARGET_ROLES, prefs.target_role,
        accept_new_options=True, help="Pick a role or type your own.",
    )
    prefs.location = c2.text_input("Preferred location", prefs.location)
    prefs.career_goal = st.text_area("Career goal", prefs.career_goal, height=90, help="Edit the example to match your goal.")


def job_market_analysis_tab() -> None:
    st.subheader("Job market analysis")
    active = [SOURCE_LABELS[s] for s, on in st.session_state.settings.sources.items() if on]
    st.caption("Sources: " + ", ".join(active))
    if not _require_profile():
        return

    if not st.session_state.market:
        st.info("Click **Generate assessment** at the top to analyse the job market.")
    ctx = st.session_state.market
    if ctx:
        for source, error in ctx.errors.items():
            st.warning(f"{SOURCE_LABELS.get(source, source)}: {error}")
        by_source = ctx.summary.get("by_source", {})
        cols = st.columns(len(by_source) + 1)
        cols[0].metric("Postings", ctx.summary.get("total", 0))
        for col, (source, count) in zip(cols[1:], by_source.items()):
            col.metric(source, count)
        if ctx.summary.get("top_titles"):
            df = pd.DataFrame(ctx.summary["top_titles"], columns=["Title", "Postings"]).set_index("Title")
            st.bar_chart(df, horizontal=True)

    if st.session_state.assessment:
        st.markdown(st.session_state.assessment)

    if ctx:
        _match_section()
        with st.expander(f"Job postings ({len(ctx.postings)})"):
            st.dataframe(
                pd.DataFrame([vars(p) for p in ctx.postings]),
                column_config={"url": st.column_config.LinkColumn("Link")},
                hide_index=True,
            )
        with st.expander(f"WEF passages used ({len(ctx.wef_docs)})"):
            for i, doc in enumerate(ctx.wef_docs, start=1):
                st.markdown(f"**[{i}] {doc.metadata.get('source')} — p. {doc.metadata.get('page')}**")
                st.caption(doc.page_content[:800])


def strategic_development_tab() -> None:
    st.subheader("Strategic development — future projection")
    st.caption("Projects future demand and emerging positions from your profile and the industry assessment.")
    if not _require_profile():
        return
    if st.session_state.strategy:
        st.markdown(st.session_state.strategy)
    else:
        st.info("Click **Generate assessment** at the top. The projection builds on the job market analysis.")


def personal_development_tab() -> None:
    st.subheader("Personal development plan")
    if not _require_profile():
        return
    profile = st.session_state.profile
    st.caption(
        f"Tailored to {profile.years_of_experience:g} years of experience "
        f"({seniority_level(profile.years_of_experience)}) and the previous tabs."
    )
    if st.session_state.plan:
        st.markdown(st.session_state.plan)
        st.download_button("Download plan (Markdown)", st.session_state.plan, "development_plan.md", "text/markdown")
    else:
        st.info("Click **Generate assessment** at the top. The plan builds on the job market analysis and the "
                "strategic projection.")


def career_chat_tab() -> None:
    st.subheader("Career consultant chat")
    st.caption(
        "Answers with advanced RAG (multi-query + step-back, rank fusion) over WEF reports and collected job "
        "postings, and calls tools for live job search and skill-gap analysis."
    )
    history = st.session_state.chat_history
    suggest = st.toggle(
        "Suggest follow-up questions", value=True, key="suggest_follow_ups",
        help="After each answer the consultant proposes three questions you can ask next.",
    )
    # Fit the box to its content until the conversation is long enough to need scrolling.
    box = st.container(height=420 if len(history) > 2 else "content", border=True)
    with box:
        if not history:
            st.markdown("Ask something like *Which skills will matter most for my role by 2030?*")
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("tools"):
                    with st.expander(f"Tools used ({len(msg['tools'])})"):
                        for t in msg["tools"]:
                            st.markdown(f"**{t['name']}** `{t['args']}`")
                            st.caption(t["output"][:600])

    follow_ups = history[-1].get("follow_ups", []) if history and history[-1]["role"] == "assistant" else []
    picked = None
    if suggest and follow_ups:
        picked = st.pills("Suggested follow-up questions", follow_ups, key=f"follow_up_{len(history)}")
    question = st.chat_input("Ask about careers, skills or the job market…") or picked
    if question:
        llm = _llm()
        if llm:
            ctx = chatbot.BotContext(
                settings=st.session_state.settings, llm=llm, profile=st.session_state.profile,
                prefs=st.session_state.prefs, assessment=st.session_state.assessment, suggest_follow_ups=suggest,
            )
            with box, st.chat_message("user"):
                st.markdown(question)
            with box, st.chat_message("assistant"), usage.feature("Career chat"), st.spinner("Thinking…"):
                try:
                    answer, tools_used = chatbot.chat(question, history, ctx)
                except Exception as exc:
                    answer, tools_used = f"Something went wrong: {exc}", []
            answer, suggestions = chatbot.split_follow_ups(answer)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer, "tools": tools_used, "follow_ups": suggestions})
            st.rerun()

    if history and st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()


def settings_tab() -> None:
    st.subheader("Settings")
    s = st.session_state.settings

    st.markdown("#### Model")
    if not s.openrouter_api_key:
        st.error("OPENROUTER_API_KEY is missing. Add it to the .env file in the project root and restart the app.")
    c1, c2 = st.columns(2)
    s.model = _select(c1, "Chat model", MODEL_OPTIONS, s.model)
    s.embedding_model = _select(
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
    s.reasoning_effort = _select(
        c2, "Reasoning effort", REASONING_OPTIONS, s.reasoning_effort,
        help="Sent to OpenRouter as reasoning.effort. 'default' lets the model decide; 'none' disables reasoning. "
             "Ignored by models without reasoning support. Higher effort means deeper analysis, more tokens and cost.",
    )

    st.markdown("#### Performance")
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

    st.markdown("#### Data sources")
    for key, label in SOURCE_LABELS.items():
        s.sources[key] = st.checkbox(label, s.sources.get(key, True), key=f"src_{key}")
    s.max_jobs_per_source = st.slider("Postings per source", 5, 50, s.max_jobs_per_source, 5)

    st.markdown("#### Retrieval")
    s.rag_query_translation = st.toggle("Query translation (multi-query + step-back)", s.rag_query_translation)
    s.rag_top_n = st.slider("Passages passed to the LLM", 2, 12, s.rag_top_n)

    st.markdown("#### Knowledge base")
    c1, c2 = st.columns(2)
    c1.metric("WEF chunks", kb.collection_size(kb.WEF_COLLECTION, s))
    c2.metric("Indexed postings", kb.collection_size(kb.JOBS_COLLECTION, s))
    urls = st.text_area("WEF report PDF URLs (one per line)", "\n".join(s.wef_report_urls), height=80)
    s.wef_report_urls = [u.strip() for u in urls.splitlines() if u.strip()]
    if st.button("Build WEF knowledge base"):
        with usage.feature("Knowledge base"), st.spinner("Downloading, chunking and embedding reports — this can take a few minutes…"):
            try:
                st.success(f"Indexed {kb.ingest_wef_reports(s)} chunks.")
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    _usage_settings_section()

    st.markdown("#### Session")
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
    st.markdown("#### Usage and cost")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total cost", _money(tracker.total_cost))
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
    with st.expander(f"Per-call log ({tracker.calls})"):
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


# ---------- sidebar ----------
def sidebar() -> None:
    tracker: usage.UsageTracker = st.session_state.usage
    with st.sidebar:
        st.markdown("### :material/payments: Cost tracker")
        c1, c2 = st.columns(2)
        c1.metric("Cost", _money(tracker.total_cost))
        c2.metric("Calls", tracker.calls)
        st.caption(f"{tracker.total_tokens:,} tokens · model `{st.session_state.settings.model}`")
        lines = [
            f"{r.timestamp[11:]} {r.feature[:16]:<16} {r.total_tokens:>6} tok {_money(r.cost)}"
            for r in reversed(tracker.records[-50:])
        ]
        st.code("\n".join(lines) or "No API calls yet.", language="text", height=240)

        st.markdown("### :material/save: Session")
        st.caption("Saves profile, analyses, match scores, chat and costs to docs/ (contains personal data).")
        if st.button("Save session", type="primary", width="stretch", icon=":material/save:"):
            try:
                data = session_io.snapshot(st.session_state, st.session_state.settings, tracker)
                json_path, pdf_path = session_io.save_to_disk(data)
                st.session_state.saved_session = {"json": json_path, "pdf": pdf_path}
                st.success(f"Saved {json_path.name} and {pdf_path.name} in docs/.")
            except Exception as exc:
                st.error(f"Could not save the session: {exc}")
        saved = st.session_state.get("saved_session")
        if saved:
            st.download_button(
                "Download JSON (restorable)", saved["json"].read_bytes(), saved["json"].name, "application/json",
                width="stretch", icon=":material/download:",
            )
            st.download_button(
                "Download PDF report", saved["pdf"].read_bytes(), saved["pdf"].name, "application/pdf",
                width="stretch", icon=":material/picture_as_pdf:",
            )
