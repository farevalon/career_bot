"""Principal functions: LLM factory, CV parsing, knowledge-base ingestion, job sources and the assessment prompts."""
from io import BytesIO

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from career_bot.assessment import analysis
from career_bot.core import llm
from career_bot.core.config import Settings
from career_bot.data import cv_parser, market_data
from career_bot.data.market_data import JobPosting
from career_bot.data.models import CandidateProfile, CareerPreferences
from career_bot.retrieval import knowledge_base as kb


# ---------- LLM factory ----------
def test_get_llm_requires_api_key():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        llm.get_llm(Settings(openrouter_api_key=""))


def test_get_llm_points_at_openrouter():
    model = llm.get_llm(Settings(openrouter_api_key="k", model="anthropic/claude-sonnet-5.5", reasoning_effort="low"))
    assert model.model_name == "anthropic/claude-sonnet-5.5"
    assert "openrouter.ai" in str(model.openai_api_base)
    assert model.extra_body == {"usage": {"include": True}, "reasoning": {"effort": "low", "exclude": True}}


# ---------- CV parsing ----------
def _pdf_bytes(text: str) -> bytes:
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    pdf = canvas.Canvas(buf)
    pdf.drawString(72, 720, text)
    pdf.save()
    return buf.getvalue()


def test_extract_text_from_pdf_and_docx():
    from docx import Document as Docx

    assert "Data Scientist" in cv_parser.extract_text("cv.pdf", _pdf_bytes("Jane Doe, Data Scientist"))
    buf = BytesIO()
    doc = Docx()
    doc.add_paragraph("Senior ML Engineer")
    doc.save(buf)
    assert cv_parser.extract_text("cv.docx", buf.getvalue()) == "Senior ML Engineer"


def test_extract_text_rejects_bad_input():
    with pytest.raises(ValueError, match="Unsupported"):
        cv_parser.extract_text("cv.exe", b"x")
    with pytest.raises(ValueError, match="No text"):
        cv_parser.extract_text("cv.txt", b"   ")


def test_parse_profile_truncates_cv_and_returns_profile():
    seen = {}

    class StructuredFake:
        def with_structured_output(self, schema, method):
            assert schema is CandidateProfile and method == "function_calling"

            def run(prompt_value):
                seen["text"] = prompt_value.to_string()
                return CandidateProfile(name="Jane", skills=["Python"])

            return RunnableLambda(run)

    profile = cv_parser.parse_profile("A" * (cv_parser.MAX_CV_CHARS + 500), StructuredFake())
    assert profile.skills == ["Python"]
    assert "A" * cv_parser.MAX_CV_CHARS in seen["text"] and "A" * (cv_parser.MAX_CV_CHARS + 1) not in seen["text"]


# ---------- knowledge base ----------
class FakeStore:
    def __init__(self):
        self.added = []

    def add_documents(self, docs, ids):
        self.added += list(zip(ids, docs, strict=True))

    def add_texts(self, texts, metadatas, ids):
        self.added += list(zip(ids, texts, strict=True))


def test_ingest_wef_reports_chunks_pages_with_metadata(tmp_path, monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(kb, "get_store", lambda *a: store)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "report.pdf").write_bytes(_pdf_bytes("Analytical thinking remains the top core skill. " * 3))
    settings = Settings(openrouter_api_key="", data_dir=tmp_path, parallel=False)

    total = kb.ingest_wef_reports(settings, ["https://example.org/report.pdf"])  # file exists: no download
    assert total == len(store.added) >= 1
    doc_id, doc = store.added[0]
    assert doc_id == "report-0"
    assert doc.metadata == {"source": "report", "page": 1, "url": "https://example.org/report.pdf"}


def test_index_postings_deduplicates(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(kb, "get_store", lambda *a: store)
    job = JobPosting("Data Scientist", "Acme", "Berlin", "LinkedIn", "https://x")
    assert kb.index_postings([job, job], Settings(openrouter_api_key="")) == 1
    assert kb.index_postings([], Settings(openrouter_api_key="")) == 0


def test_collection_size_is_zero_when_store_unavailable():
    assert kb.collection_size(kb.WEF_COLLECTION, Settings(openrouter_api_key="")) == 0  # no key -> 0, no crash


# ---------- job sources ----------
class Resp:
    def __init__(self, text="", data=None):
        self.text, self._data = text, data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_parse_stepstone_html(monkeypatch):
    html = """<article data-at="job-item"><a data-at="job-item-title" href="/stellenangebote--ds-123">Data Scientist</a>
    <span data-at="job-item-company-name">Acme</span><span data-at="job-item-location">Köln</span>
    <div data-at="jobcard-content">Python, SQL</div></article>"""
    monkeypatch.setattr(market_data.requests, "get", lambda *a, **k: Resp(html))
    job = market_data.fetch_stepstone("data scientist", "Köln")[0]
    assert (job.title, job.company, job.location) == ("Data Scientist", "Acme", "Köln")
    assert job.url == "https://www.stepstone.de/stellenangebote--ds-123" and job.description == "Python, SQL"


def test_parse_arbeitsagentur_json(monkeypatch):
    data = {"ergebnisliste": [{
        "stellenangebotsTitel": "Data Analyst", "firma": "Stadt Bonn", "referenznummer": "10001-1",
        "stellenlokationen": [{"adresse": {"ort": "Bonn"}}, {"adresse": {"ort": "Bonn"}}],
    }]}
    monkeypatch.setattr(market_data.requests, "get", lambda *a, **k: Resp(data=data))
    job = market_data.fetch_arbeitsagentur("data analyst", "Bonn")[0]
    assert (job.title, job.company, job.location) == ("Data Analyst", "Stadt Bonn", "Bonn")
    assert job.url.endswith("/jobdetail/10001-1")


# ---------- assessment prompts ----------
def test_assessment_steps_fill_their_prompts():
    profile, prefs = CandidateProfile(current_role="Analyst", years_of_experience=3), CareerPreferences()
    fake = FakeListChatModel(responses=["assessment", "strategy", "plan"])
    ctx = analysis.MarketContext("Analyst", "Berlin", summary=market_data.summarize_postings([]))
    assert analysis.assess_industry(ctx, profile, prefs, fake, "Concise") == "assessment"
    assert analysis.project_strategy(profile, prefs, "assessment", fake) == "strategy"
    assert analysis.build_development_plan(profile, prefs, "assessment", "strategy", fake) == "plan"


def test_wef_passages_builds_store_once_and_reports_errors(monkeypatch):
    settings, profile = Settings(openrouter_api_key=""), CandidateProfile(industries=["Finance"])
    built = []
    monkeypatch.setattr(kb, "collection_size", lambda *a: 0)
    monkeypatch.setattr(kb, "ingest_wef_reports", lambda s: built.append(True))
    monkeypatch.setattr(kb, "get_store", lambda *a: "store")
    monkeypatch.setattr(analysis, "retrieve", lambda q, *a, **k: [Document(page_content=q)])
    docs, error = analysis._wef_passages("Analyst", profile, settings, None)
    assert built == [True] and error == "" and "Finance" in docs[0].page_content

    monkeypatch.setattr(analysis, "retrieve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("timeout")))
    assert analysis._wef_passages("Analyst", profile, settings, None) == ([], "WEF retrieval failed: timeout")

    settings.sources["wef"] = False
    assert analysis._wef_passages("Analyst", profile, settings, None) == ([], "")


def test_match_profile_without_postings_is_none():
    assert analysis.match_profile(CandidateProfile(), CareerPreferences(), [], Settings()) is None
