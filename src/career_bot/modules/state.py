"""Streamlit session-state helpers."""
from __future__ import annotations

import copy

import streamlit as st

from career_bot.modules.config import Settings
from career_bot.modules.llm import get_llm as _get_llm
from career_bot.modules.models import CareerPreferences
from career_bot.modules.usage import UsageTracker

DEFAULTS = {
    "cv_text": "",
    "cv_name": "",  # file the current profile was extracted from
    "profile": None,
    "prefs": CareerPreferences(),
    "market": None,
    "match": None,
    "assessment": "",
    "strategy": "",
    "plan": "",
    "chat_history": [],
}


def init() -> None:
    st.session_state.setdefault("settings", Settings())
    st.session_state.setdefault("usage", UsageTracker())  # kept across "Reset session": it tracks real spend
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, copy.deepcopy(value))


def reset() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = copy.deepcopy(value)


def get_llm():
    return _get_llm(st.session_state.settings)
