"""Entry point: `streamlit run src/career_bot/main.py`"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from career_bot.modules import state, ui, usage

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
    for tab, render in zip(st.tabs(list(TABS)), TABS.values()):
        with tab:
            render()
    ui.sidebar()  # rendered last so it includes the calls made during this run


if __name__ == "__main__":
    main()
