"""Build the WEF vector store ahead of time: python scripts/ingest_wef.py [--url URL ...]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from career_bot.modules.config import Settings  # noqa: E402
from career_bot.modules.knowledge_base import ingest_wef_reports  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", action="append", help="WEF report PDF URL (repeatable)")
    args = parser.parse_args()
    print(f"Indexed {ingest_wef_reports(Settings(), args.url)} chunks.")
