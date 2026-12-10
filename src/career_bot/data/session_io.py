"""Save and restore a session: a JSON snapshot (restorable) and a PDF report (readable).

Session files contain CV/personal data. They are written to sessions/, which is gitignored on purpose.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, fields
from datetime import datetime
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document

from career_bot.assessment.analysis import MarketContext
from career_bot.core.config import PROJECT_ROOT, Settings
from career_bot.data.market_data import JobPosting
from career_bot.assessment.matching import MatchResult
from career_bot.data.models import CandidateProfile, CareerPreferences, profile_to_text
from career_bot.core.usage import UsageTracker

FORMAT_VERSION = 1
SESSIONS_DIR = PROJECT_ROOT / "sessions"
# Settings that are restored from a session file. The API key and data folder are never stored.
SAVED_SETTINGS = [
    "model", "embedding_model", "temperature", "max_tokens", "reasoning_effort", "max_jobs_per_source",
    "rag_query_translation", "rag_hybrid", "rag_top_n", "language", "sources", "wef_report_urls", "parallel",
    "max_workers", "rag_rerank", "rerank_model", "rag_candidates", "max_chunks_per_doc",
]


# ---------- JSON ----------
def _market_to_dict(ctx: MarketContext | None) -> dict | None:
    if ctx is None:
        return None
    return {
        "keywords": ctx.keywords,
        "location": ctx.location,
        "postings": [asdict(p) for p in ctx.postings],
        "summary": ctx.summary,
        "errors": ctx.errors,
        "wef_docs": [{"page_content": d.page_content, "metadata": d.metadata} for d in ctx.wef_docs],
    }


def _market_from_dict(data: dict | None) -> MarketContext | None:
    if not data:
        return None
    summary = dict(data.get("summary") or {})
    for key in ("top_titles", "top_companies", "top_locations"):  # JSON turns tuples into lists
        summary[key] = [tuple(pair) for pair in summary.get(key, [])]
    return MarketContext(
        keywords=data["keywords"],
        location=data["location"],
        postings=[JobPosting(**p) for p in data.get("postings", [])],
        summary=summary,
        errors=data.get("errors", {}),
        wef_docs=[Document(**d) for d in data.get("wef_docs", [])],
    )


def snapshot(state, settings: Settings, tracker: UsageTracker) -> dict:
    """Collect everything worth keeping from the session state (a mapping such as st.session_state)."""
    return {
        "format_version": FORMAT_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {name: getattr(settings, name) for name in SAVED_SETTINGS},
        "cv_text": state.get("cv_text", ""),
        "profile": state["profile"].model_dump() if state.get("profile") else None,
        "prefs": state["prefs"].model_dump() if state.get("prefs") else None,
        "market": _market_to_dict(state.get("market")),
        "match": state["match"].to_dict() if state.get("match") else None,
        "assessment": state.get("assessment", ""),
        "strategy": state.get("strategy", ""),
        "plan": state.get("plan", ""),
        "chat_history": state.get("chat_history", []),
        "usage": tracker.to_dicts(),
    }


def to_json(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def restore(data: dict) -> dict:
    """Turn a snapshot back into session-state values. Keys: state values plus 'settings' and 'usage'."""
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError("This file is not a Career Consultant Bot session (or was saved by an incompatible version).")
    return {
        "cv_text": data.get("cv_text", ""),
        "profile": CandidateProfile(**data["profile"]) if data.get("profile") else None,
        "prefs": CareerPreferences(**data["prefs"]) if data.get("prefs") else CareerPreferences(),
        "market": _market_from_dict(data.get("market")),
        "match": MatchResult.from_dict(data["match"]) if data.get("match") else None,
        "assessment": data.get("assessment", ""),
        "strategy": data.get("strategy", ""),
        "plan": data.get("plan", ""),
        "chat_history": data.get("chat_history", []),
        "settings": {k: v for k, v in (data.get("settings") or {}).items() if k in SAVED_SETTINGS},
        "usage": UsageTracker.from_dicts(data.get("usage", [])),
    }


def apply_settings(settings: Settings, values: dict) -> None:
    known = {f.name for f in fields(settings)}
    for name, value in values.items():
        if name in known:
            setattr(settings, name, value)


# ---------- PDF ----------
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def _inline(text: str) -> str:
    """Escape for ReportLab's mini-markup, keeping bold, inline code and links."""
    text = html.escape(text, quote=False)
    text = _LINK.sub(r'<link href="\2" color="blue">\1</link>', text)
    text = _BOLD.sub(r"<b>\1</b>", text)
    return _CODE.sub(r'<font face="Courier">\1</font>', text)


def _markdown_flowables(md: str, styles) -> list:
    from reportlab.platypus import Paragraph

    out = []
    for raw in md.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 3)
            out.append(Paragraph(_inline(line.lstrip("# ")), styles[f"Heading{level + 1}"]))
        elif re.match(r"^([-*•]|\d+[.)])\s+", line):
            out.append(Paragraph(_inline(re.sub(r"^([-*•]|\d+[.)])\s+", "", line)), styles["Bullet"], bulletText="•"))
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue  # table separator row
            out.append(Paragraph(_inline(" | ".join(cells)), styles["BodyText"]))
        else:
            out.append(Paragraph(_inline(line), styles["BodyText"]))
    return out


def to_pdf(data: dict) -> bytes:
    """Readable report of the session (profile, analyses, match scores, chat, costs)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    restored = restore(data)
    story = [
        Paragraph("Career Consultant Bot — session report", styles["Title"]),
        Paragraph(f"Saved {data['saved_at']} · model {data['settings'].get('model', '')}", styles["Italic"]),
        Spacer(1, 0.4 * cm),
    ]

    def section(title: str, body: str) -> None:
        if body:
            story.append(Paragraph(title, styles["Heading1"]))
            story.extend(_markdown_flowables(body, styles))
            story.append(Spacer(1, 0.3 * cm))

    if restored["profile"]:
        section("Candidate profile", "\n".join(
            f"- {line}" for line in profile_to_text(restored["profile"], restored["prefs"]).splitlines()
        ))
    section("Job market analysis", restored["assessment"])
    match = restored["match"]
    if match and match.positions:
        section("Profile match with job-market positions (cosine similarity)", "\n".join(
            f"- **{p.overall:.0%}** {p.label} ({p.source})" for p in match.positions[:15]
        ))
    section("Strategic development", restored["strategy"])
    section("Personal development plan", restored["plan"])
    if restored["chat_history"]:
        story.append(PageBreak())
        section("Career chat", "\n\n".join(
            f"**{'You' if m['role'] == 'user' else 'Consultant'}:** {m['content']}" for m in restored["chat_history"]
        ))
    tracker = restored["usage"]
    if tracker.calls:
        section("API usage and cost", "\n".join([
            f"- Calls: {tracker.calls}",
            f"- Tokens: {tracker.total_tokens:,}",
            f"- Cost: ${tracker.total_cost:.4f}",
            *(
                f"- {g['feature']}: {g['calls']} calls, {g['tokens']:,} tokens, ${g['cost']:.4f}"
                for g in tracker.by_feature()
            ),
        ]))

    buffer = BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title="Career session report",
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm).build(story)
    return buffer.getvalue()


def save_to_disk(data: dict, folder: Path = SESSIONS_DIR) -> tuple[Path, Path]:
    """Write <folder>/session_<timestamp>.json and .pdf. Returns both paths."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"session_{datetime.now():%Y%m%d_%H%M%S}"
    json_path, pdf_path = stem.with_suffix(".json"), stem.with_suffix(".pdf")
    json_path.write_bytes(to_json(data))
    pdf_path.write_bytes(to_pdf(data))
    return json_path, pdf_path
