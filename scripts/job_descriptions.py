"""Job-description corpus: download, index into Chroma, and semantic search.

    uv run python scripts/job_descriptions.py download [--total 100] [--location Berlin]   # free (public API)
    uv run python scripts/job_descriptions.py index                                         # embeddings (OpenRouter)
    uv run python scripts/job_descriptions.py search "MLOps and team leadership" [--position "Lead Data Scientist"]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from career_bot.core import usage
from career_bot.core.config import Settings
from career_bot.data import job_descriptions as jd
from career_bot.retrieval import knowledge_base as kb
from career_bot.retrieval.rag import doc_label, retrieve
from career_bot.retrieval.rerank import get_reranker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    down = sub.add_parser("download", help="download full postings from the Bundesagentur für Arbeit")
    down.add_argument("--total", type=int, default=100)
    down.add_argument("--location", default="", help="city or region; empty = all of Germany")
    sub.add_parser("index", help="chunk and embed the downloaded postings into Chroma")
    search = sub.add_parser("search", help="semantic search (hybrid + reranking)")
    search.add_argument("query")
    search.add_argument("--position", choices=jd.POSITIONS)
    search.add_argument("--top", type=int, default=5)
    search.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    settings = Settings()

    if args.command == "download":
        jobs = jd.collect(total=args.total, location=args.location, max_workers=settings.workers)
        path = jd.save(jobs, settings.job_descriptions_path)
        print(f"Saved {len(jobs)} job descriptions to {path}")
        for position, n in Counter(j.position for j in jobs).items():
            print(f"  {position}: {n}")
    elif args.command == "index":
        jobs = jd.load(settings.job_descriptions_path)
        if not jobs:
            sys.exit("No job descriptions found; run the download command first.")
        print(f"Indexed {kb.index_job_descriptions(jobs, settings)} chunks from {len(jobs)} job descriptions.")
    else:
        settings.rag_rerank = not args.no_rerank
        docs = retrieve(
            args.query, kb.get_store(kb.JD_COLLECTION, settings), None, translate=False, top_n=args.top,
            where={"position": args.position} if args.position else None, hybrid=True,
            reranker=get_reranker(settings), candidates=settings.rag_candidates,
            max_per_doc=settings.max_chunks_per_doc,
        )
        for i, doc in enumerate(docs, start=1):
            score = doc.metadata.get("rerank_score")
            print(f"[{i}] {doc_label(doc)}{f'  (score {score})' if score is not None else ''}")
            print(f"    {doc.metadata.get('url', '')}")
            print("    " + doc.page_content.split("\n", 1)[-1][:300].replace("\n", " ") + "…")
    tracker = usage.current()
    if tracker.calls:
        print(f"OpenRouter: {tracker.calls} calls, {tracker.total_tokens:,} tokens, ${tracker.total_cost:.4f}")


if __name__ == "__main__":
    main()
