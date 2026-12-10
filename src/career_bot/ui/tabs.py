"""User information and the three assessment tabs (results only; generation lives in assessment.py)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from career_bot.core import usage
from career_bot.core.config import TARGET_ROLES
from career_bot.data.cv_parser import extract_text, parse_profile
from career_bot.data.models import seniority_level
from career_bot.ui.common import SOURCE_LABELS, chips, download_markdown, llm_or_warn, require_profile, select
from career_bot.ui.match_view import match_section

CV_KEY = "cv_file"  # key of the CV uploader in the User information tab


def user_information_tab() -> None:
    st.subheader("User information")
    uploaded = st.file_uploader("Upload your CV", type=["pdf", "docx", "txt", "md"], key=CV_KEY)
    if uploaded is not None and st.session_state.profile is not None and st.session_state.cv_name != uploaded.name:
        st.caption(f"The current profile comes from another file. Extract again to use {uploaded.name}.")
    if st.session_state.pop("_profile_extracted", False):
        st.success("Profile extracted. **Generate assessment** at the top is now available.")
    if st.button("Extract profile from CV", type="primary", disabled=uploaded is None):
        llm = llm_or_warn()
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
        chips("Skills", profile.skills)
        chips("Industries", profile.industries)
        chips("Education", profile.education)
        chips("Certifications", profile.certifications)
        chips("Languages", profile.languages)
        if profile.experience_summary:
            st.markdown(f"**Summary:** {profile.experience_summary}")
        with st.expander("Extracted CV text"):
            st.text(st.session_state.cv_text[:5000])

    st.markdown("#### Career preferences")
    prefs = st.session_state.prefs
    c1, c2 = st.columns(2)
    prefs.target_role = select(
        c1, "Target role", TARGET_ROLES, prefs.target_role,
        accept_new_options=True, help="Pick a role or type your own.",
    )
    prefs.location = c2.text_input("Preferred location", prefs.location)
    prefs.career_goal = st.text_area(
        "Career goal", prefs.career_goal, height=90, help="Edit the example to match your goal."
    )


def job_market_analysis_tab() -> None:
    st.subheader("Job market analysis")
    active = [SOURCE_LABELS[s] for s, on in st.session_state.settings.sources.items() if on]
    st.caption("Sources: " + ", ".join(active))
    if not require_profile():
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
        for col, (source, count) in zip(cols[1:], by_source.items(), strict=True):
            col.metric(source, count)
        if ctx.summary.get("top_titles"):
            df = pd.DataFrame(ctx.summary["top_titles"], columns=["Title", "Postings"]).set_index("Title")
            st.bar_chart(df, horizontal=True)

    if st.session_state.assessment:
        st.markdown(st.session_state.assessment)
        download_markdown("Download analysis (Markdown)", st.session_state.assessment, "job_market_analysis.md")

    if ctx:
        match_section()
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
    if not require_profile():
        return
    if st.session_state.strategy:
        st.markdown(st.session_state.strategy)
        download_markdown("Download projection (Markdown)", st.session_state.strategy, "strategic_development.md")
    else:
        st.info("Click **Generate assessment** at the top. The projection builds on the job market analysis.")


def personal_development_tab() -> None:
    st.subheader("Personal development plan")
    if not require_profile():
        return
    profile = st.session_state.profile
    st.caption(
        f"Tailored to {profile.years_of_experience:g} years of experience "
        f"({seniority_level(profile.years_of_experience)}) and the previous tabs."
    )
    if st.session_state.plan:
        st.markdown(st.session_state.plan)
        download_markdown("Download plan (Markdown)", st.session_state.plan, "development_plan.md")
    else:
        st.info("Click **Generate assessment** at the top. The plan builds on the job market analysis and the "
                "strategic projection.")
