"""OpenRouter tokens and cost for a time window, as one line for CHANGELOG.md (one window per pull request).

    uv run python scripts/openrouter_usage.py                       # since the branch left origin/main, until now
    uv run python scripts/openrouter_usage.py --since 2026-11-30T21:22:16 --until 2026-11-30T21:48:24

Source, in order of preference:
1. OpenRouter's analytics API, when OPENROUTER_MANAGEMENT_KEY is set (a management key, not the app's API key):
   every call made with the account in the window, including ad-hoc testing.
2. The usage the app itself recorded (OpenRouter-reported cost per call) in saved sessions, sessions/*.json.
   Only calls from sessions that were saved are counted.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
API = "https://openrouter.ai/api/v1/analytics"


def local(ts: str) -> datetime:
    """Parse an ISO timestamp; naive values are local time. Returned as aware UTC."""
    dt = datetime.fromisoformat(ts)
    return (dt if dt.tzinfo else dt.astimezone()).astimezone(UTC)


def branch_start() -> str:
    """Time of the merge base with origin/main: when the current branch started."""
    git = ["git", "-C", str(ROOT)]
    base = subprocess.run([*git, "merge-base", "HEAD", "origin/main"], capture_output=True, text=True, check=True)
    out = subprocess.run([*git, "show", "-s", "--format=%cI", base.stdout.strip()],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def from_sessions(start: datetime, end: datetime, folder: Path = ROOT / "sessions") -> dict:
    """Sum usage records saved by the app. Sessions are cumulative, so records are de-duplicated."""
    seen = set()
    totals = {"calls": 0, "prompt": 0, "completion": 0, "cost": 0.0}
    for path in sorted(folder.glob("session_*.json")):
        for r in json.loads(path.read_text(encoding="utf-8")).get("usage", []):
            key = (r["timestamp"], r["feature"], r["model"], r["total_tokens"], r["cost"])
            if key in seen or not start <= local(r["timestamp"]) <= end:
                continue
            seen.add(key)
            totals["calls"] += 1
            totals["prompt"] += r["prompt_tokens"]
            totals["completion"] += r["completion_tokens"]
            totals["cost"] += r["cost"]
    return totals | {"source": "saved app sessions"}


def from_analytics(start: datetime, end: datetime, key: str) -> dict:
    headers = {"Authorization": f"Bearer {key}"}
    meta = requests.get(f"{API}/meta", headers=headers, timeout=30)
    meta.raise_for_status()
    names = {m["name"] if isinstance(m, dict) else m for m in meta.json()["data"]["metrics"]}
    wanted = {"request_count": "calls", "tokens_prompt": "prompt", "tokens_completion": "completion",
              "total_usage": "cost"}
    body = {
        "metrics": [m for m in wanted if m in names],
        "time_range": {"start": f"{start:%Y-%m-%dT%H:%M:%SZ}", "end": f"{end:%Y-%m-%dT%H:%M:%SZ}"},
    }
    resp = requests.post(f"{API}/query", headers=headers, json=body, timeout=60)
    resp.raise_for_status()
    rows = resp.json()["data"]["data"]
    totals = {"calls": 0, "prompt": 0, "completion": 0, "cost": 0.0}
    for row in rows:
        for metric, field in wanted.items():
            if metric in row:
                totals[field] += float(row[metric]) if field == "cost" else int(float(row[metric]))
    return totals | {"source": "OpenRouter analytics API"}


def changelog_line(t: dict) -> str:
    tokens = t["prompt"] + t["completion"]
    return (f"**OpenRouter usage:** {t['calls']} calls, {tokens:,} tokens ({t['prompt']:,} in / "
            f"{t['completion']:,} out), ${t['cost']:.4f} (source: {t['source']})")


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", help="ISO time; default: when the branch left origin/main")
    parser.add_argument("--until", help="ISO time; default: now")
    args = parser.parse_args()
    start = local(args.since or branch_start())
    end = local(args.until) if args.until else datetime.now(UTC)
    key = os.getenv("OPENROUTER_MANAGEMENT_KEY")
    print(changelog_line(from_analytics(start, end, key) if key else from_sessions(start, end)))


if __name__ == "__main__":
    main()
