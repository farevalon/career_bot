"""Build the WEF vector store ahead of time: python scripts/ingest_wef.py [--url URL ...]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from career_bot.core.config import Settings
from career_bot.retrieval.knowledge_base import ingest_wef_reports

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", action="append", help="WEF report PDF URL (repeatable)")
    args = parser.parse_args()
    print(f"Indexed {ingest_wef_reports(Settings(), args.url)} chunks.")
