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
    ":material/person: User information": ui.user_information_tab,
    ":material/work: Job market analysis": ui.job_market_analysis_tab,
    ":material/trending_up: Strategic development": ui.strategic_development_tab,
    ":material/school: Personal development": ui.personal_development_tab,
    ":material/forum: Career chat": ui.career_chat_tab,
    ":material/settings: Settings": ui.settings_tab,
}


def main() -> None:
    st.set_page_config(page_title="Career Consultant Bot", page_icon="🧭", layout="wide")
    state.init()
    usage.activate(st.session_state.usage)  # every API call in this run is recorded for this session
    st.title("Career Consultant Bot")
    st.caption("Career advice grounded in World Economic Forum reports and live job-market data.")
    if not st.session_state.settings.openrouter_api_key:
        st.warning("OPENROUTER_API_KEY is missing. Add it to the .env file in the project root and restart the app.",
                   icon=":material/key_off:")
    ui.assessment_panel()
    for tab, render in zip(st.tabs(list(TABS)), TABS.values(), strict=True):
        with tab:
            render()
    ui.sidebar()  # rendered last so it includes the calls made during this run


if __name__ == "__main__":
    main()
