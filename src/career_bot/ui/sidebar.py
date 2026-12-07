"""Sidebar: running cost tracker and session saving."""
from __future__ import annotations

import streamlit as st

from career_bot.core import usage
from career_bot.data import session_io
from career_bot.ui.common import money


def sidebar() -> None:
    tracker: usage.UsageTracker = st.session_state.usage
    with st.sidebar:
        st.markdown("### :material/payments: Cost tracker")
        c1, c2 = st.columns(2)
        c1.metric("Cost", money(tracker.total_cost))
        c2.metric("Calls", tracker.calls)
        st.caption(f"{tracker.total_tokens:,} tokens · model `{st.session_state.settings.model}`")
        lines = [
            f"{r.timestamp[11:]} {r.feature[:16]:<16} {r.total_tokens:>6} tok {money(r.cost)}"
            for r in reversed(tracker.records[-50:])
        ]
        st.code("\n".join(lines) or "No API calls yet.", language="text", height=240)

        st.markdown("### :material/save: Session")
        st.caption("Saves profile, analyses, match scores, chat and costs to sessions/ (contains personal data).")
        if st.button("Save session", type="primary", width="stretch", icon=":material/save:"):
            try:
                data = session_io.snapshot(st.session_state, st.session_state.settings, tracker)
                json_path, pdf_path = session_io.save_to_disk(data)
                st.session_state.saved_session = {"json": json_path, "pdf": pdf_path}
                st.success(f"Saved {json_path.name} and {pdf_path.name} in sessions/.")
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
