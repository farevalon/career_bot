"""Job-market retrieval: LinkedIn (public guest endpoint), StepStone (web scraping) and the
Bundesagentur für Arbeit Jobbörse (public REST API). Every source fails independently.

Note: scraping is fragile and subject to each site's terms of use. Keep request volumes low.
"""
from __future__ import annotations

import base64
import logging
from collections import Counter
from dataclasses import dataclass
from functools import partial
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

from career_bot.core.parallel import run_parallel

log = logging.getLogger(__name__)
TIMEOUT = 15
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9,de;q=0.8",
}


@dataclass
class JobPosting:
    title: str
    company: str
    location: str
    source: str
    url: str = ""
    description: str = ""

    def to_text(self) -> str:
        return f"{self.title} at {self.company} ({self.location}) [{self.source}] {self.description}".strip()


def _text(node) -> str:
    return node.get_text(" ", strip=True) if node else ""


def _slug(value: str) -> str:
    return quote(value.strip().lower().replace(" ", "-"))


def fetch_linkedin(keywords: str, location: str, limit: int = 15) -> list[JobPosting]:
    resp = requests.get(
        "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search",
        params={"keywords": keywords, "location": location, "start": 0},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    jobs = []
    for card in BeautifulSoup(resp.text, "html.parser").select("div.base-search-card")[:limit]:
        title = _text(card.select_one(".base-search-card__title"))
        if not title:
            continue
        link = card.select_one("a.base-card__full-link")
        jobs.append(JobPosting(
            title=title,
            company=_text(card.select_one(".base-search-card__subtitle")),
            location=_text(card.select_one(".job-search-card__location")),
            source="LinkedIn",
            url=link["href"].split("?")[0] if link and link.has_attr("href") else "",
        ))
    return jobs


def fetch_stepstone(keywords: str, location: str, limit: int = 15) -> list[JobPosting]:
    resp = requests.get(
        f"https://www.stepstone.de/jobs/{_slug(keywords)}/in-{_slug(location)}", headers=HEADERS, timeout=TIMEOUT
    )
    resp.raise_for_status()
    jobs = []
    for item in BeautifulSoup(resp.text, "html.parser").select('article[data-at="job-item"]')[:limit]:
        title_node = item.select_one('[data-at="job-item-title"]')
        title = _text(title_node)
        if not title:
            continue
        href = title_node.get("href", "") if title_node else ""
        jobs.append(JobPosting(
            title=title,
            company=_text(item.select_one('[data-at="job-item-company-name"]')),
            location=_text(item.select_one('[data-at="job-item-location"]')),
            source="StepStone",
            url=f"https://www.stepstone.de{href}" if href.startswith("/") else href,
            description=_text(item.select_one('[data-at="jobcard-content"]'))[:400],
        ))
    return jobs


ARBEITSAGENTUR_API = "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service"
ARBEITSAGENTUR_HEADERS = {**HEADERS, "X-API-Key": "jobboerse-jobsuche"}  # the public key of the Jobbörse web app


def search_arbeitsagentur(keywords: str, location: str = "", size: int = 25, page: int = 1) -> list[dict]:
    """Raw search results (v6 API): title, employer, locations and reference number of each posting."""
    params = {"was": keywords, "size": size, "page": page}
    if location and location.strip().lower() not in {"germany", "deutschland"}:
        params["wo"] = location
    resp = requests.get(
        f"{ARBEITSAGENTUR_API}/pc/v6/jobs", params=params, headers=ARBEITSAGENTUR_HEADERS, timeout=TIMEOUT
    )
    resp.raise_for_status()
    return resp.json().get("ergebnisliste", [])


def arbeitsagentur_details(refnr: str) -> dict:
    """Full posting, including the description text (`stellenangebotsBeschreibung`)."""
    encoded = base64.b64encode(refnr.encode()).decode()
    resp = requests.get(
        f"{ARBEITSAGENTUR_API}/pc/v4/jobdetails/{encoded}", headers=ARBEITSAGENTUR_HEADERS, timeout=TIMEOUT
    )
    resp.raise_for_status()
    return resp.json()


def arbeitsagentur_location(job: dict) -> str:
    places = [(loc.get("adresse") or {}).get("ort", "") for loc in job.get("stellenlokationen") or []]
    return ", ".join(dict.fromkeys(p for p in places if p))


def arbeitsagentur_url(refnr: str) -> str:
    return f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{refnr}" if refnr else ""


def fetch_arbeitsagentur(keywords: str, location: str, limit: int = 15) -> list[JobPosting]:
    jobs = []
    for job in search_arbeitsagentur(keywords, location, size=limit)[:limit]:
        refnr = job.get("referenznummer", "")
        jobs.append(JobPosting(
            title=job.get("stellenangebotsTitel") or job.get("hauptberuf", ""),
            company=job.get("firma", ""),
            location=arbeitsagentur_location(job),
            source="Arbeitsagentur",
            url=arbeitsagentur_url(refnr),
            description=job.get("hauptberuf", ""),
        ))
    return jobs


FETCHERS = {"linkedin": fetch_linkedin, "stepstone": fetch_stepstone, "arbeitsagentur": fetch_arbeitsagentur}


def fetch_job_market(keywords: str, location: str, sources: list[str], limit: int = 15, max_workers: int = 4):
    """Fetch postings from the selected sources (in parallel unless max_workers is 1).
    Returns (postings, errors_by_source)."""
    def fetch(name: str) -> tuple[list[JobPosting], str]:
        try:
            found = FETCHERS[name](keywords, location, limit)
            return found, "" if found else "No postings returned (no matches, or the page layout changed)."
        except Exception as exc:  # network / parsing errors must not break the app
            log.warning("Source %s failed: %s", name, exc)
            return [], str(exc)

    active = [name for name in sources if name in FETCHERS]
    results = run_parallel([partial(fetch, name) for name in active], max_workers)
    postings = [p for found, _ in results for p in found]
    errors = {name: error for name, (_, error) in zip(active, results, strict=True) if error}
    return postings, errors


def summarize_postings(postings: list[JobPosting], skills: list[str] | tuple = ()) -> dict:
    blob = " ".join(p.to_text().lower() for p in postings)
    mentions = {s: blob.count(s.lower()) for s in skills if s.strip()}
    return {
        "total": len(postings),
        "by_source": dict(Counter(p.source for p in postings)),
        "top_titles": Counter(p.title for p in postings).most_common(10),
        "top_companies": Counter(p.company for p in postings if p.company).most_common(10),
        "top_locations": Counter(p.location for p in postings if p.location).most_common(5),
        "skill_mentions": {s: n for s, n in sorted(mentions.items(), key=lambda kv: -kv[1]) if n},
    }


def summary_to_text(summary: dict) -> str:
    def fmt(pairs):
        return ", ".join(f"{k} ({v})" for k, v in pairs) or "none"

    return "\n".join([
        f"Total postings: {summary['total']}",
        f"Postings by source: {fmt(summary['by_source'].items())}",
        f"Most frequent titles: {fmt(summary['top_titles'])}",
        f"Most active employers: {fmt(summary['top_companies'])}",
        f"Main locations: {fmt(summary['top_locations'])}",
        f"Candidate skills mentioned in postings: {fmt(summary['skill_mentions'].items())}",
    ])
