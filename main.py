"""Entry point: `streamlit run main.py` (from the project root)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works even without `uv sync`

import streamlit as st

from career_bot import ui
from career_bot.core import usage
from career_bot.ui import state

TABS = {
    "User information": ui.user_information_tab,
    "Job market analysis": ui.job_market_analysis_tab,
    "Strategic development": ui.strategic_development_tab,
    "Personal development": ui.personal_development_tab,
    "Career chat": ui.career_chat_tab,
    "Settings": ui.settings_tab,
}


def main() -> None:
    st.set_page_config(page_title="Career Consultant Bot", page_icon="🧭", layout="wide")
    state.init()
    usage.activate(st.session_state.usage)  # every API call in this run is recorded for this session
    st.title("Career Consultant Bot")
    st.caption("Career advice grounded in World Economic Forum reports and live job-market data.")
    ui.assessment_panel()
    for tab, render in zip(st.tabs(list(TABS)), TABS.values(), strict=True):
        with tab:
            render()
    ui.sidebar()  # rendered last so it includes the calls made during this run


if __name__ == "__main__":
    main()
