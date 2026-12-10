"""Job-description corpus: title and description classification, balancing, download with fakes, chunking."""
import pytest

from career_bot.core.config import Settings
from career_bot.data import job_descriptions as jd
from career_bot.data import market_data
from career_bot.retrieval import knowledge_base as kb


@pytest.mark.parametrize("title,position", [
    ("Senior Data Scientist (m/w/d)", jd.SENIOR_DS),
    ("(Senior) Data Scientist - Pricing", jd.SENIOR_DS),
    ("DVS Lead Data Scientist (m/w/d)", jd.LEAD_DS),
    ("Head of Data Science in Finance (w/m/d)", jd.LEAD_DS),
    ("Senior AI Scientist / Technical Lead (m/w/d)", jd.LEAD_DS),
    ("Senior Research Scientist - DMPK (m/f/d)", jd.SENIOR_RS),
    ("Senior Applied Scientist - Search", jd.SENIOR_RS),
    ("Principal Scientist - In Silico Research", jd.SENIOR_RS),
    ("Data Scientist (m/w/d)", None),  # decided by the description
    ("Junior Data Scientist", None),
    ("Senior Data Engineer (m/w/d)", None),
    ("Senior Data & AI Consultant", None),
    ("Studien-/ Abschlussarbeit im Bereich Data Science", None),
])
def test_classify_title(title, position):
    assert jd.classify_title(title) == position


def test_classify_description_and_plain_titles():
    assert jd.classify_description("Du hast Führungsverantwortung für 4 Personen.") == jd.LEAD_DS
    assert jd.classify_description("Mehrjährige Erfahrung mit Python.") == jd.SENIOR_DS
    assert jd.classify_description("You have 5+ years of experience.") == jd.SENIOR_DS
    assert jd.classify_description("Erste Erfahrungen mit SQL.") is None
    assert jd.is_plain_data_scientist("Data Scientist (m/w/d)")
    assert not jd.is_plain_data_scientist("Senior Data Scientist")
    assert not jd.is_plain_data_scientist("Werkstudent Data Science")


def test_clean_description_collapses_whitespace_and_caps_length():
    text = jd.clean_description("A  \t B\n\n\n\nC" + "x" * 20_000)
    assert text.startswith("A B\n\nC") and len(text) == jd.MAX_DESCRIPTION_CHARS


@pytest.mark.parametrize("available,total,expected", [
    ({"a": 50, "b": 50, "c": 50}, 99, {"a": 33, "b": 33, "c": 33}),
    ({"a": 50, "b": 10, "c": 50}, 100, {"a": 45, "b": 10, "c": 45}),  # a short position gives its share away
    ({"a": 3, "b": 2, "c": 0}, 100, {"a": 3, "b": 2, "c": 0}),  # never more than available
])
def test_quotas(available, total, expected):
    assert jd.quotas(available, total) == expected


def _hit(refnr, title):
    return {"referenznummer": refnr, "stellenangebotsTitel": title, "firma": "Acme",
            "stellenlokationen": [{"adresse": {"ort": "Berlin"}}]}


SEARCH_RESULTS = {
    "senior data scientist": [_hit("1", "Senior Data Scientist"), _hit("2", "Data Scientist (m/w/d)"),
                              _hit("3", "Senior Data Engineer")],
    "lead data scientist": [_hit("4", "Lead Data Scientist"), _hit("1", "Senior Data Scientist")],  # 1 = duplicate
    "research scientist": [_hit("5", "Research Scientist LLM"), _hit("6", "Senior Applied Scientist")],
}
DESCRIPTIONS = {
    "1": "Senior role. " * 30, "2": "Mehrjährige Erfahrung in ML. " * 20, "4": "Lead the team. " * 30,
    "5": "Research on reasoning. " * 20, "6": "too short",
}


def fake_search(query, location, size, page=1):
    if query == "broken":
        raise ConnectionError("down")
    return SEARCH_RESULTS.get(query, []) if page == 1 else []


def fake_details(refnr):
    return {"stellenangebotsBeschreibung": DESCRIPTIONS[refnr]}


QUERIES = {jd.SENIOR_DS: ["senior data scientist", "broken"], jd.LEAD_DS: ["lead data scientist"],
           jd.SENIOR_RS: ["research scientist"]}


def test_search_candidates_dedupes_classifies_and_survives_failing_queries():
    pools, pending = jd.search_candidates(QUERIES, search=fake_search)
    assert [j.id for j in pools[jd.SENIOR_DS]] == ["1"]
    assert [j.id for j in pools[jd.LEAD_DS]] == ["4"]
    assert [j.id for j in pools[jd.SENIOR_RS]] == ["5", "6"]
    assert [(j.id, j.classified_by) for j in pending] == [("2", "pending")]
    assert pools[jd.SENIOR_DS][0].location == "Berlin" and pools[jd.SENIOR_DS][0].url.endswith("/jobdetail/1")


def test_collect_balances_replaces_failures_and_classifies_by_description(monkeypatch):
    monkeypatch.setattr(jd, "SEARCH_QUERIES", QUERIES)
    jobs = jd.collect(total=10, max_workers=1, search=fake_search, details=fake_details)
    by_id = {j.id: j for j in jobs}
    assert set(by_id) == {"1", "2", "4", "5"}  # "6" has a too-short description
    assert (by_id["2"].position, by_id["2"].classified_by) == (jd.SENIOR_DS, "description")
    assert all(len(j.description) >= 200 for j in jobs)


def test_save_and_load_round_trip(tmp_path):
    job = jd.JobDescription("9", jd.LEAD_DS, "Lead DS", "Acme", "Bonn", "https://x", description="Lead.")
    path = jd.save([job], tmp_path / "jd" / "jobs.jsonl")
    assert jd.load(path) == [job]
    assert jd.load(tmp_path / "missing.jsonl") == []


def test_chunks_carry_header_metadata_and_stable_ids():
    job = jd.JobDescription("77", jd.SENIOR_RS, "Research Scientist", "Lab", "Munich", "https://x",
                            description="Paragraph one. " * 100)
    docs, ids = kb.job_description_chunks([job])
    assert len(docs) > 1 and ids[:2] == ["77-0", "77-1"]
    assert all(d.page_content.startswith("Research Scientist | Lab | Munich | position: Senior Research Scientist")
               for d in docs)
    assert docs[0].metadata["position"] == jd.SENIOR_RS and docs[0].metadata["job_id"] == "77"


def test_index_job_descriptions_upserts(monkeypatch):
    added = []

    class Store:
        def add_documents(self, docs, ids):
            added.extend(ids)

    monkeypatch.setattr(kb, "get_store", lambda name, settings: Store())
    job = jd.JobDescription("5", jd.SENIOR_DS, "Senior DS", "Acme", "Bonn", "", description="Text. " * 50)
    assert kb.index_job_descriptions([job], Settings()) == len(added) > 0
    assert kb.index_job_descriptions([], Settings()) == 0


def test_arbeitsagentur_details_encodes_reference_number(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"stellenangebotsBeschreibung": "Text"}

    monkeypatch.setattr(market_data.requests, "get", lambda url, **kw: seen.setdefault("url", url) and Resp())
    assert market_data.arbeitsagentur_details("12117-YF-1")["stellenangebotsBeschreibung"] == "Text"
    assert seen["url"].endswith("/pc/v4/jobdetails/MTIxMTctWUYtMQ==")


def test_search_arbeitsagentur_drops_country_wide_location(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ergebnisliste": []}

    def fake_get(url, params, **kw):
        seen.update(params)
        return Resp()

    monkeypatch.setattr(market_data.requests, "get", fake_get)
    market_data.search_arbeitsagentur("ds", "Germany")
    assert "wo" not in seen
    market_data.search_arbeitsagentur("ds", "Köln")
    assert seen["wo"] == "Köln"
