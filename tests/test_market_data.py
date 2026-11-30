from career_bot.modules import market_data
from career_bot.modules.market_data import JobPosting, fetch_job_market, summarize_postings, summary_to_text

JOBS = [
    JobPosting("Data Scientist", "Acme", "Berlin", "LinkedIn", description="Python and SQL"),
    JobPosting("Data Scientist", "Beta", "Munich", "StepStone", description="Python, Spark"),
]


def test_summarize_postings():
    summary = summarize_postings(JOBS, ["Python", "Spark", "Rust"])
    assert summary["total"] == 2
    assert summary["by_source"] == {"LinkedIn": 1, "StepStone": 1}
    assert summary["top_titles"][0] == ("Data Scientist", 2)
    assert summary["skill_mentions"] == {"Python": 2, "Spark": 1}
    assert "Total postings: 2" in summary_to_text(summary)


def test_fetch_job_market_isolates_failures(monkeypatch):
    def broken(*_):
        raise RuntimeError("blocked")

    monkeypatch.setitem(market_data.FETCHERS, "linkedin", lambda *_: JOBS[:1])
    monkeypatch.setitem(market_data.FETCHERS, "stepstone", broken)
    monkeypatch.setitem(market_data.FETCHERS, "arbeitsagentur", lambda *_: [])
    postings, errors = fetch_job_market("ds", "Berlin", ["linkedin", "stepstone", "arbeitsagentur"])
    assert len(postings) == 1
    assert errors["stepstone"] == "blocked"
    assert "arbeitsagentur" in errors


def test_parse_linkedin_html(monkeypatch):
    html = """<div class="base-search-card"><h3 class="base-search-card__title">ML Engineer</h3>
    <h4 class="base-search-card__subtitle">Acme</h4><span class="job-search-card__location">Berlin</span>
    <a class="base-card__full-link" href="https://linkedin.com/jobs/view/1?trk=x"></a></div>"""

    class Resp:
        text = html
        def raise_for_status(self): pass

    monkeypatch.setattr(market_data.requests, "get", lambda *a, **k: Resp())
    job = market_data.fetch_linkedin("ml", "Berlin")[0]
    assert (job.title, job.company, job.url) == ("ML Engineer", "Acme", "https://linkedin.com/jobs/view/1")
