"""Smoke-test the job sources: python scripts/fetch_jobs.py "data scientist" "Berlin" """
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from career_bot.modules.market_data import FETCHERS, fetch_job_market, summarize_postings, summary_to_text  # noqa: E402

if __name__ == "__main__":
    keywords = sys.argv[1] if len(sys.argv) > 1 else "data scientist"
    location = sys.argv[2] if len(sys.argv) > 2 else "Germany"
    postings, errors = fetch_job_market(keywords, location, list(FETCHERS), limit=10)
    print(summary_to_text(summarize_postings(postings)))
    for source, error in errors.items():
        print(f"[{source}] {error}")
