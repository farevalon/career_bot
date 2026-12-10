"""Job-description corpus for semantic search and evaluation.

Full postings for three target positions come from the Bundesagentur für Arbeit Jobbörse (public REST API: search,
then one details request per posting for the description). Postings are classified by title; plain "Data Scientist"
titles, common in German postings, are classified by seniority or leadership signals in the description. Postings
are deduplicated by reference number, balanced across the positions and saved as JSON Lines in
`data/job_descriptions/`.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

from career_bot.core.parallel import run_parallel
from career_bot.data import market_data

log = logging.getLogger(__name__)

SENIOR_DS = "Senior Data Scientist"
LEAD_DS = "Lead Data Scientist"
SENIOR_RS = "Senior Research Scientist"
POSITIONS = [SENIOR_DS, LEAD_DS, SENIOR_RS]

# Search terms per position. Results are pooled and classified by title, so a query may also feed other positions.
SEARCH_QUERIES = {
    SENIOR_DS: ["senior data scientist", "data scientist"],
    LEAD_DS: ["lead data scientist", "head of data science", "principal data scientist", "staff data scientist",
              "data science team lead", "teamleiter data science", "head of ai", "lead machine learning"],
    SENIOR_RS: ["senior research scientist", "research scientist", "applied scientist", "senior scientist",
                "machine learning scientist", "ai scientist"],
}
PAGES = 2  # result pages of 100 per query
MAX_PENDING = 150  # plain "Data Scientist" postings checked by their description
MAX_DESCRIPTION_CHARS = 12_000

_DS = re.compile(r"data scien|machine learning|\bml\b|\bai scientist|\bai\s*&\s*data|data\s*&\s*ai|\bki\b")
_LEAD = re.compile(r"\blead\b|\bhead\b|principal|\bstaff\b|leiter|leitung|team ?lead|teamleitung|director")
_SENIOR = re.compile(r"\bsenior\b|\bsr\.?\b")
_RESEARCH = re.compile(r"research scientist|applied scientist|\b(senior|principal|staff|lead)\s+(\w+\s+)?scientist")
# Description signals for plain "Data Scientist" titles (German and English postings).
_LEAD_TEXT = re.compile(
    r"führungsverantwortung|personalverantwortung|disziplinarisch|teamleitung|leitest (ein|das) team"
    r"|lead (a|the|our) team|leading a team|manage (a|the) team|people management", re.IGNORECASE,
)
_SENIOR_TEXT = re.compile(
    r"\bsenior\b|mehrjährige|langjährige|several years|many years|extensive experience"
    r"|\b([4-9]|1\d)\s*\+?\s*(jahre|years)", re.IGNORECASE,
)
_EXCLUDE = re.compile(
    r"consultant|consulting|berater|student|praktik|intern\b|werkstudent|junior|ausbildung|phd position|abschlussarbeit"
    r"|thesis|teaching|product owner|project manager|projektmanager|projektleiter"
)
# Titles with these terms are taken first when a position has more postings than its quota.
_ML_TERMS = re.compile(r"data|machine learning|\bml\b|\bai\b|\bki\b|computational|applied|in silico|model|llm|genai")


@dataclass
class JobDescription:
    """One full posting, classified into a target position."""

    id: str  # Arbeitsagentur reference number
    position: str  # one of POSITIONS, derived from the title
    title: str
    company: str
    location: str
    url: str
    published: str = ""
    description: str = ""
    source: str = "Arbeitsagentur"
    query: str = ""  # search term that found it
    classified_by: str = "title"  # "title", "description", or "pending" until the description is checked

    def header(self) -> str:
        """Short context line put in front of every chunk (contextual chunk header)."""
        return f"{self.title} | {self.company or 'n/a'} | {self.location or 'n/a'} | position: {self.position}"


def classify_title(title: str) -> str | None:
    """Target position for a posting title, or None when it fits none of them (most specific position first)."""
    t = title.lower()
    if _EXCLUDE.search(t):
        return None
    if _DS.search(t) and _LEAD.search(t):
        return LEAD_DS
    if "data scien" in t and _SENIOR.search(t):
        return SENIOR_DS
    if "data scien" not in t and _RESEARCH.search(t):
        return SENIOR_RS
    return None


def classify_description(text: str) -> str | None:
    """Position of a plain "Data Scientist" posting from its description: leadership, then seniority signals."""
    if _LEAD_TEXT.search(text):
        return LEAD_DS
    if _SENIOR_TEXT.search(text):
        return SENIOR_DS
    return None


def is_plain_data_scientist(title: str) -> bool:
    t = title.lower()
    return "data scien" in t and classify_title(title) is None and not _EXCLUDE.search(t)


def clean_description(text: str) -> str:
    """Collapse runs of blank lines and spaces; cap the length."""
    text = re.sub(r"[ \t ]+", " ", text or "")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()[:MAX_DESCRIPTION_CHARS]


def search_candidates(
    queries: dict[str, list[str]] | None = None, location: str = "", per_query: int = 100, pages: int = PAGES,
    search: Callable[..., list[dict]] = market_data.search_arbeitsagentur,
) -> tuple[dict[str, list[JobDescription]], list[JobDescription]]:
    """Run every search query. Returns the unique postings per position classified by title, and the plain
    "Data Scientist" postings whose position depends on the description ("pending"). No descriptions yet."""
    pools: dict[str, list[JobDescription]] = {p: [] for p in POSITIONS}
    pending: list[JobDescription] = []
    seen: set[str] = set()
    for query in [q for qs in (queries or SEARCH_QUERIES).values() for q in qs]:
        for page in range(1, pages + 1):
            try:
                results = search(query, location, size=per_query, page=page)
            except Exception as exc:  # one failing query must not stop the collection
                log.warning("Search %r page %d failed: %s", query, page, exc)
                break
            for job in results:
                refnr, title = job.get("referenznummer", ""), job.get("stellenangebotsTitel", "")
                if not refnr or refnr in seen:
                    continue
                position = classify_title(title)
                if position is None and not is_plain_data_scientist(title):
                    continue
                seen.add(refnr)
                record = JobDescription(
                    id=refnr, position=position or "", title=title, company=job.get("firma", ""),
                    location=market_data.arbeitsagentur_location(job), url=market_data.arbeitsagentur_url(refnr),
                    published=job.get("datumErsteVeroeffentlichung", ""), query=query,
                    classified_by="title" if position else "pending",
                )
                (pools[position] if position else pending).append(record)
            if len(results) < per_query:
                break
    return pools, pending


def quotas(available: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` as evenly as possible across positions; a position with too few postings gives its share away."""
    share = dict.fromkeys(available, 0)
    remaining = min(total, sum(available.values()))
    while remaining:
        open_ = [p for p in available if share[p] < available[p]]
        for p in open_[:remaining]:
            share[p] += 1
            remaining -= 1
    return share


def _with_description(job: JobDescription, details: Callable[[str], dict]) -> JobDescription | None:
    """Fetch the description (and classify pending postings by it); None if it fails or is too short."""
    if job.description:
        return job
    try:
        text = clean_description(details(job.id).get("stellenangebotsBeschreibung", ""))
    except Exception as exc:
        log.warning("Details for %s failed: %s", job.id, exc)
        return None
    if len(text) < 200:  # too short to say anything about the role
        return None
    job.description = text
    if job.classified_by == "pending":
        position = classify_description(text)
        if position is None:
            return None
        job.position, job.classified_by = position, "description"
    return job


def collect(
    total: int = 100, location: str = "", max_workers: int = 4,
    search: Callable[..., list[dict]] = market_data.search_arbeitsagentur,
    details: Callable[[str], dict] = market_data.arbeitsagentur_details,
) -> list[JobDescription]:
    """Download about `total` full postings, balanced across POSITIONS. Postings whose details fail are replaced.
    Postings classified by title come first; plain "Data Scientist" postings fill up by their description."""
    pools, pending = search_candidates(location=location, search=search)
    checked = run_parallel([partial(_with_description, job, details) for job in pending[:MAX_PENDING]], max_workers)
    for job in filter(None, checked):
        pools[job.position].append(job)
    for jobs in pools.values():  # title-classified first, then ML / data related titles (stable sort keeps order)
        jobs.sort(key=lambda j: (j.classified_by != "title", not _ML_TERMS.search(j.title.lower())))
    share = quotas({p: len(jobs) for p, jobs in pools.items()}, total)
    selected: list[JobDescription] = []
    for position, jobs in pools.items():
        kept: list[JobDescription] = []
        queue = list(jobs)
        while queue and len(kept) < share[position]:
            batch, queue = queue[:share[position] - len(kept)], queue[share[position] - len(kept):]
            results = run_parallel([partial(_with_description, job, details) for job in batch], max_workers)
            kept += [job for job in results if job]
        selected += kept
    return selected


def save(jobs: list[JobDescription], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(j), ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    return path


def load(path: Path) -> list[JobDescription]:
    if not path.is_file():
        return []
    return [JobDescription(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
