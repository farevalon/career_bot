"""Career chat tab with suggested follow-up questions."""
from __future__ import annotations

import streamlit as st

from career_bot.chat import chatbot
from career_bot.core import usage
from career_bot.ui.common import llm_or_warn

STARTER_QUESTIONS = [
    "Which skills will matter most for my role by 2030?",
    "What am I missing for my target role?",
    "Find current job openings for my target role.",
]


def career_chat_tab() -> None:
    st.subheader("Career consultant chat")
    st.caption(
        "Answers with advanced RAG (multi-query + step-back, rank fusion) over WEF reports and collected job "
        "postings, and calls tools for live job search and skill-gap analysis."
    )
    history = st.session_state.chat_history
    suggest = st.toggle(
        "Suggest follow-up questions", value=True, key="suggest_follow_ups",
        help="After each answer the consultant proposes three questions you can ask next.",
    )
    # Fit the box to its content until the conversation is long enough to need scrolling.
    box = st.container(height=420 if len(history) > 2 else "content", border=True)
    with box:
        if not history:
            st.caption("Ask anything about your career, or pick a question below.")
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("tools"):
                    with st.expander(f"Tools used ({len(msg['tools'])})"):
                        for t in msg["tools"]:
                            st.markdown(f"**{t['name']}** `{t['args']}`")
                            st.caption(t["output"][:600])

    follow_ups = history[-1].get("follow_ups", []) if history and history[-1]["role"] == "assistant" else []
    picked = None
    options = follow_ups if suggest else []
    if options or not history:
        label = "Suggested follow-up questions" if history else "Try one of these"
        picked = st.pills(label, options or STARTER_QUESTIONS, key=f"follow_up_{len(history)}")
    question = st.chat_input(
        "Ask about careers, skills or the job market…", max_chars=chatbot.MAX_QUESTION_CHARS
    ) or picked
    if question:
        try:
            question = chatbot.validate_question(question)
        except ValueError as exc:
            st.warning(str(exc))
            return
        llm = llm_or_warn()
        if llm:
            ctx = chatbot.BotContext(
                settings=st.session_state.settings, llm=llm, profile=st.session_state.profile,
                prefs=st.session_state.prefs, assessment=st.session_state.assessment, suggest_follow_ups=suggest,
            )
            with box, st.chat_message("user"):
                st.markdown(question)
            with box, st.chat_message("assistant"), usage.feature("Career chat"), st.spinner("Thinking…"):
                try:
                    answer, tools_used = chatbot.chat(question, history, ctx)
                except Exception as exc:
                    answer, tools_used = f"Something went wrong: {exc}", []
            answer, suggestions = chatbot.split_follow_ups(answer)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer, "tools": tools_used, "follow_ups": suggestions})
            st.rerun()

    if history and st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()
