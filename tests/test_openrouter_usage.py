"""scripts/openrouter_usage.py: the per-PR usage line for CHANGELOG.md."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "openrouter_usage", Path(__file__).resolve().parents[1] / "scripts" / "openrouter_usage.py"
)
usage_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(usage_script)


def record(ts, tokens=(100, 20), cost=0.001):
    return {"timestamp": ts, "feature": "Career chat", "model": "m", "prompt_tokens": tokens[0],
            "completion_tokens": tokens[1], "total_tokens": sum(tokens), "cost": cost}


def test_sessions_are_summed_once_within_the_window(tmp_path):
    first = [record("2026-11-30T21:00:00"), record("2026-11-30T21:10:00")]
    later = [*first, record("2026-11-30T23:00:00")]  # sessions are cumulative: the first two repeat
    (tmp_path / "session_1.json").write_text(json.dumps({"usage": first}))
    (tmp_path / "session_2.json").write_text(json.dumps({"usage": later}))
    t = usage_script.from_sessions(
        usage_script.local("2026-11-30T20:00:00"), usage_script.local("2026-11-30T22:00:00"), tmp_path
    )
    assert (t["calls"], t["prompt"], t["completion"]) == (2, 200, 40)
    assert abs(t["cost"] - 0.002) < 1e-12


def test_changelog_line_format():
    line = usage_script.changelog_line(
        {"calls": 3, "prompt": 1000, "completion": 250, "cost": 0.01234, "source": "saved app sessions"}
    )
    assert line == ("**OpenRouter usage:** 3 calls, 1,250 tokens (1,000 in / 250 out), $0.0123 "
                    "(source: saved app sessions)")
