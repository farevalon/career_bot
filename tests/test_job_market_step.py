import threading
import time

import pytest

from career_bot.modules import analysis
from career_bot.modules.config import Settings
from career_bot.modules.market_data import JobPosting
from career_bot.modules.models import CandidateProfile, CareerPreferences
from career_bot.modules.parallel import TaskGroup

DELAY = 0.2


@pytest.fixture
def fake_step(monkeypatch):
    """Replace every network/LLM call in the job market step with a timed fake that logs start/end."""
    log: list[tuple[str, str, float]] = []
    lock = threading.Lock()

    def timed(name, result):
        def fn(*args, **kwargs):
            with lock:
                log.append((name, "start", time.perf_counter()))
            time.sleep(DELAY)
            with lock:
                log.append((name, "end", time.perf_counter()))
            return result
        return fn

    postings = [JobPosting("Data Scientist", "Co", "Berlin", "LinkedIn")]
    monkeypatch.setattr(analysis, "fetch_job_market", timed("jobs", (postings, {})))
    monkeypatch.setattr(analysis, "_wef_passages", timed("wef", ([], "")))
    monkeypatch.setattr(analysis, "match_profile", timed("match", "MATCH"))
    monkeypatch.setattr(analysis.kb, "index_postings", timed("index", 1))
    monkeypatch.setattr(analysis, "assess_industry", timed("assess", "ASSESSMENT"))
    return log


def _when(log, name, event):
    return next(t for n, e, t in log if n == name and e == event)


def _run(workers):
    settings = Settings(openrouter_api_key="", parallel=workers > 1, max_workers=workers)
    messages = []
    start = time.perf_counter()
    result = analysis.run_job_market_step(
        CandidateProfile(skills=["Python"]), CareerPreferences(), settings, llm=None, on_progress=messages.append
    )
    return result, messages, time.perf_counter() - start


def test_parallel_step_overlaps_independent_tasks(fake_step):
    result, messages, elapsed = _run(workers=4)
    assert (result.assessment, result.match, result.match_error) == ("ASSESSMENT", "MATCH", "")
    # jobs and WEF start together; match, indexing and the assessment overlap.
    assert abs(_when(fake_step, "jobs", "start") - _when(fake_step, "wef", "start")) < DELAY / 2
    assert _when(fake_step, "match", "start") < _when(fake_step, "assess", "end")
    assert _when(fake_step, "index", "start") < _when(fake_step, "assess", "end")
    # dependencies still hold
    assert _when(fake_step, "match", "start") >= _when(fake_step, "jobs", "end")
    assert _when(fake_step, "assess", "start") >= _when(fake_step, "wef", "end")
    assert elapsed < 3 * DELAY + 0.15  # 5 tasks of DELAY each; sequential would take 5x
    assert len(messages) == 3


def test_sequential_step_runs_one_at_a_time(fake_step):
    result, _, elapsed = _run(workers=1)
    assert result.assessment == "ASSESSMENT"
    assert [n for n, e, _ in fake_step if e == "start"] == ["jobs", "wef", "match", "index", "assess"]
    assert elapsed >= 5 * DELAY


def test_failed_side_task_does_not_sink_the_step(fake_step, monkeypatch):
    def boom(*args):
        raise RuntimeError("embedding down")

    monkeypatch.setattr(analysis, "match_profile", boom)
    monkeypatch.setattr(analysis.kb, "index_postings", boom)
    result, _, _ = _run(workers=4)
    assert result.assessment == "ASSESSMENT" and result.match is None
    assert result.match_error == "embedding down" and "indexing" in result.ctx.errors


def test_task_group_sequential_propagates_errors():
    with TaskGroup(1) as tasks:
        ok = tasks.submit(lambda x: x * 2, 21)
        bad = tasks.submit(lambda: 1 / 0)
    assert ok.result() == 42
    with pytest.raises(ZeroDivisionError):
        bad.result()
