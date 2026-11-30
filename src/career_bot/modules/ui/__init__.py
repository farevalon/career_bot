"""Streamlit UI. One module per area; business logic lives in the other career_bot.modules."""
from career_bot.modules.ui.assessment import assessment_panel
from career_bot.modules.ui.chat import career_chat_tab
from career_bot.modules.ui.settings import settings_tab
from career_bot.modules.ui.sidebar import sidebar
from career_bot.modules.ui.tabs import (
    job_market_analysis_tab,
    personal_development_tab,
    strategic_development_tab,
    user_information_tab,
)

__all__ = [
    "assessment_panel", "career_chat_tab", "job_market_analysis_tab", "personal_development_tab",
    "settings_tab", "sidebar", "strategic_development_tab", "user_information_tab",
]
