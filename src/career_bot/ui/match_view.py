"""Profile-match section of the Job market analysis tab: radar (spider) charts and score table."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from career_bot.assessment import analysis, matching
from career_bot.core import usage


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


def match_section() -> None:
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
