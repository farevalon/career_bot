"""The single "Generate assessment" button and the pipeline it runs across the three tabs."""
from __future__ import annotations

import streamlit as st

from career_bot.assessment import analysis
from career_bot.core import usage
from career_bot.ui.common import detail_level, llm_or_warn


def assessment_panel() -> None:
    """Rendered above the tabs, so the tabs below show the new results in the same run.
    The button becomes available once the profile has been extracted from the CV."""
    ready = st.session_state.profile is not None
    with st.container(border=True, horizontal=True, vertical_alignment="bottom"):
        detail = detail_level(st)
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
    llm = llm_or_warn()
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
                st.session_state.strategy = analysis.project_strategy(
                    profile, prefs, result.assessment, llm, detail, settings.language
                )

            step = "Personal development"
            with usage.feature(step):
                st.write("**3/3 Personal development plan** (uses both previous results)…")
                st.session_state.plan = analysis.build_development_plan(
                    profile, prefs, result.assessment, st.session_state.strategy, llm, detail, settings.language
                )
            status.update(label="Assessments ready. Open the tabs below to read them.", state="complete",
                          expanded=False)
        except Exception as exc:
            status.update(label=f"Stopped at: {step}", state="error")
            st.error(f"{step} failed: {exc}")
