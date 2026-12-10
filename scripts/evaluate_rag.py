"""Evaluate retrieval and answers on the synthetic fit questions (evals/fit_queries.json).

    uv run python scripts/evaluate_rag.py retrieval            # A/B: vector vs hybrid vs hybrid+rerank (cheap)
    uv run python scripts/evaluate_rag.py answers [--limit 5]  # chatbot answers graded by an LLM judge
    uv run python scripts/evaluate_rag.py agreement data/evals/<run>/human_review.csv data/evals/<run>/judge.csv

Results go to data/evals/<timestamp>/ (gitignored). `answers` also writes human_review.csv: a blind sheet for
people to rate the same answers on the judge's rubric; `agreement` then compares human and judge scores.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from career_bot.core import usage
from career_bot.core.config import JUDGE_MODEL, Settings
from career_bot.core.llm import get_llm
from career_bot.evaluation import runner
from career_bot.evaluation.dataset import DEFAULT_CASES, load_cases
from career_bot.evaluation.judge import CRITERIA
from career_bot.evaluation.metrics import agreement
from career_bot.retrieval import knowledge_base as kb


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel opens umlauts correctly
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run_dir(settings: Settings) -> Path:
    path = settings.data_dir / "evals" / datetime.now().strftime("%Y%m%d-%H%M%S")
    path.mkdir(parents=True, exist_ok=True)
    return path


def cost_line() -> str:
    t = usage.current()
    return f"OpenRouter: {t.calls} calls, {t.total_tokens:,} tokens, ${t.total_cost:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--limit", type=int, default=0, help="only the first N cases (0 = all)")
    sub = parser.add_subparsers(dest="command", required=True)
    ret = sub.add_parser("retrieval")
    ret.add_argument("--k", type=int, default=6)
    ans = sub.add_parser("answers")
    ans.add_argument("--judge-model", default=JUDGE_MODEL)
    agr = sub.add_parser("agreement")
    agr.add_argument("human", type=Path)
    agr.add_argument("judge", type=Path)
    args = parser.parse_args()

    settings = Settings()
    cases = load_cases(args.cases)[: args.limit or None]

    if args.command == "agreement":
        human = {r["id"]: r for r in read_csv(args.human)}
        judge = {r["id"]: r for r in read_csv(args.judge) if r.get("id") in human}
        for criterion in CRITERIA:
            pairs = [(int(human[i][criterion]), int(judge[i][criterion]))
                     for i in judge if str(human[i].get(criterion, "")).strip()]
            if pairs:
                h, j = zip(*pairs, strict=True)
                print(f"{criterion:20} {agreement(h, j)}")
        return

    if kb.collection_size(kb.JD_COLLECTION, settings) == 0:
        sys.exit("The job-description collection is empty: run scripts/job_descriptions.py download, then index.")
    out = run_dir(settings)

    if args.command == "retrieval":
        rows, summary = runner.compare_retrieval(cases, kb.get_store(kb.JD_COLLECTION, settings), settings, k=args.k)
        write_csv(out / "retrieval.csv", rows)
        (out / "retrieval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name, scores in summary.items():
            print(f"{name:15} {scores}")
    else:
        chat_llm = get_llm(settings)
        judge_llm = get_llm(Settings(model=args.judge_model, temperature=0.0, reasoning_effort="default"))
        results = runner.run_answers(cases, settings, chat_llm, judge_llm, on_progress=print)
        (out / "results.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8"
        )
        write_csv(out / "judge.csv", results)
        write_csv(out / "human_review.csv", runner.human_review_rows(results, cases))
        summary = runner.summarize(results)
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary["overall"], indent=2))
        print(f"Chat model: {settings.model} · judge: {args.judge_model}")
    write_csv(out / "usage.csv", usage.current().to_dicts())
    print(f"{cost_line()}\nResults: {out}")


if __name__ == "__main__":
    main()
