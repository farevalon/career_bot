"""Helpers shared by the tabs, the assessment panel and the sidebar."""
from __future__ import annotations

import streamlit as st

from career_bot.core.config import DETAIL_LEVELS
from career_bot.ui import state

SOURCE_LABELS = {
    "wef": "World Economic Forum reports (RAG)",
    "linkedin": "LinkedIn",
    "stepstone": "StepStone",
    "arbeitsagentur": "Bundesagentur für Arbeit Jobbörse",
}


def llm_or_warn():
    try:
        return state.get_llm()
    except ValueError as exc:
        st.error(str(exc))
        return None


def require_profile() -> bool:
    if st.session_state.profile is None:
        st.info(
            "Upload your CV and extract your profile in the User information tab, then click **Generate assessment** "
            "at the top."
        )
        return False
    return True


def select(container, label: str, options: list[str], current: str, **kwargs) -> str:
    """Selectbox that keeps a current value even if it is not one of the predefined options."""
    choices = options if current in options or not current else [current, *options]
    return container.selectbox(label, choices, index=choices.index(current) if current in choices else 0, **kwargs)


def chips(label: str, items: list[str]) -> None:
    if items:
        st.markdown(f"**{label}:** " + " · ".join(items))


def detail_level(container) -> str:
    """Concise / detailed switch applied to all three assessments."""
    return container.segmented_control(
        "Detail level", list(DETAIL_LEVELS), default="Detailed", required=True, key="detail_level",
        help="Concise: short bullet points per section. Detailed: full explanations with evidence.",
    ) or "Detailed"


def money(value: float) -> str:
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


def progress_strip() -> None:
    """One line of badges: green for finished steps, gray for the ones still to do."""
    ss = st.session_state
    steps = {"1 Profile": ss.profile is not None, "2 Assessment": bool(ss.plan), "3 Chat": bool(ss.chat_history)}
    st.markdown(" → ".join(f":{'green' if done else 'gray'}-badge[{'✓ ' if done else ''}{name}]"
                           for name, done in steps.items()))


def download_markdown(label: str, text: str, filename: str) -> None:
    st.download_button(label, text, filename, "text/markdown", icon=":material/download:")
