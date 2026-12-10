"""Evaluation runs: retrieval A/B comparison, end-to-end answers graded by an LLM judge, and human review sheets."""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import replace

from career_bot.chat.chatbot import BotContext, chat
from career_bot.core import usage
from career_bot.core.config import Settings
from career_bot.data.models import profile_to_text
from career_bot.evaluation.dataset import EvalCase
from career_bot.evaluation.judge import CRITERIA, JudgeVerdict, judge_answer, verdict_row
from career_bot.evaluation.metrics import mean, retrieval_scores
from career_bot.retrieval.rag import retrieve
from career_bot.retrieval.rerank import get_reranker

# Retrieval strategies compared on the same questions (A/B test). Query translation is off so only the search
# stage differs and no chat-model calls are needed.
RETRIEVAL_CONFIGS = {
    "vector": {"hybrid": False, "rerank": False},
    "hybrid": {"hybrid": True, "rerank": False},
    "hybrid+rerank": {"hybrid": True, "rerank": True},
}


def search_query(case: EvalCase) -> str:
    """The query a fit question sends to the job-description search."""
    return f"{case.position}: {case.question}"


def compare_retrieval(
    cases: list[EvalCase], store, settings: Settings, k: int = 6, configs: dict | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Run every retrieval config on every case. A passage is relevant when it comes from a posting of the case's
    position (weak label from the corpus metadata). Returns (rows per case and config, mean metrics per config)."""
    rows = []
    for name, cfg in (configs or RETRIEVAL_CONFIGS).items():
        reranker = get_reranker(replace(settings, rag_rerank=True)) if cfg["rerank"] else None
        if cfg["rerank"] and reranker is None:
            raise ValueError("Reranking needs OPENROUTER_API_KEY.")
        for case in cases:
            with usage.feature(f"Eval retrieval: {name}"):
                docs = retrieve(
                    # Same candidate pool for every config (k per search), so only the ranking differs.
                    search_query(case), store, None, translate=False, k=settings.rag_candidates, top_n=k,
                    hybrid=cfg["hybrid"], fallback=False,  # a failing reranker must not pass as "reranked"
                    reranker=reranker, candidates=settings.rag_candidates, max_per_doc=settings.max_chunks_per_doc,
                )
            relevant = [d.metadata.get("position") == case.position for d in docs]
            rows.append({"config": name, "id": case.id, "position": case.position, **retrieval_scores(relevant, k),
                         "retrieved": " | ".join(d.metadata.get("title", "?") for d in docs)})
    metric_keys = [key for key in rows[0] if key not in {"config", "id", "position", "retrieved"}] if rows else []
    summary = {
        name: mean([{key: r[key] for key in metric_keys} for r in rows if r["config"] == name])
        for name in (configs or RETRIEVAL_CONFIGS)
    }
    return rows, summary


def answer_case(case: EvalCase, settings: Settings, llm) -> tuple[str, list[dict]]:
    """Ask the real chatbot (tools, retrieval, reranking) the case's question with the case's profile."""
    ctx = BotContext(
        settings=replace(settings, language=case.language), llm=llm, profile=case.profile, prefs=case.prefs(),
        suggest_follow_ups=False,
    )
    with usage.feature("Eval answers"):
        return chat(case.question, [], ctx)


def tool_context(tool_log: list[dict]) -> str:
    """The tool outputs the chatbot saw, as the judge's context."""
    return "\n\n".join(f"[{t['name']}({t['args']})]\n{t['output']}" for t in tool_log)


def run_answers(
    cases: list[EvalCase], settings: Settings, chat_llm, judge_llm,
    on_progress: Callable[[str], None] = lambda _: None,
) -> list[dict]:
    """Answer and judge every case. A failing case is recorded with its error instead of stopping the run."""
    results = []
    for i, case in enumerate(cases, start=1):
        on_progress(f"[{i}/{len(cases)}] {case.id}")
        try:
            answer, tool_log = answer_case(case, settings, chat_llm)
            context = tool_context(tool_log)
            with usage.feature("Eval judge"):
                verdict: JudgeVerdict = judge_answer(case, answer, context, judge_llm)
            row = verdict_row(case, verdict)
        except Exception as exc:  # one failing case must not lose the others
            answer, tool_log, row = "", [], {"id": case.id, "position": case.position, "error": str(exc)}
        results.append({**row, "question": case.question, "answer": answer,
                        "tools": ", ".join(t["name"] for t in tool_log)})
    return results


def summarize(results: list[dict]) -> dict:
    """Mean scores per criterion, pass rate, recommendation accuracy and violations, overall and per position."""
    graded = [r for r in results if "error" not in r]

    def block(rows: list[dict]) -> dict:
        if not rows:
            return {"cases": 0}
        return {
            "cases": len(rows),
            **{c: round(sum(r[c] for r in rows) / len(rows), 2) for c in [*CRITERIA, "mean_score"]},
            "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 2),
            "recommendation_accuracy": round(sum(r["recommendation_match"] for r in rows) / len(rows), 2),
            "cases_with_violations": sum(bool(r["violations"]) for r in rows),
        }

    positions = sorted({r["position"] for r in graded})
    return {
        "overall": block(graded), "errors": len(results) - len(graded),
        "by_position": {p: block([r for r in graded if r["position"] == p]) for p in positions},
    }


HUMAN_COLUMNS = [*CRITERIA, "recommendation", "would_trust_advice (yes/no)", "comments"]


def human_review_rows(results: list[dict], cases: list[EvalCase], seed: int = 7) -> list[dict]:
    """Blind review sheet: question, profile and answer in random order, without the judge's scores, with empty
    columns for a human rater (same rubric as the judge, so agreement can be measured)."""
    by_id = {c.id: c for c in cases}
    rows = [
        {"id": r["id"], "position": r["position"], "question": r["question"],
         "profile": profile_to_text(by_id[r["id"]].profile), "answer": r["answer"],
         **dict.fromkeys(HUMAN_COLUMNS, "")}
        for r in results if r.get("answer")
    ]
    random.Random(seed).shuffle(rows)
    return rows
