"""CV text extraction (PDF / DOCX / TXT) and LLM-based structured profile extraction."""
from __future__ import annotations

from io import BytesIO

from career_bot.data.models import CandidateProfile
from career_bot.core.prompts import get_prompt

MAX_CV_CHARS = 15_000


MAX_CV_BYTES = 5 * 1024 * 1024


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_CV_BYTES:
        raise ValueError(f"The file is larger than {MAX_CV_BYTES // (1024 * 1024)} MB. Upload a shorter CV.")
    suffix = filename.lower().rsplit(".", 1)[-1]
    if suffix == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == "docx":
        from docx import Document

        text = "\n".join(p.text for p in Document(BytesIO(data)).paragraphs)
    elif suffix in {"txt", "md"}:
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: .{suffix}. Use PDF, DOCX or TXT.")
    text = text.strip()
    if not text:
        raise ValueError("No text found in the file. Scanned PDFs need OCR first.")
    return text


def parse_profile(cv_text: str, llm) -> CandidateProfile:
    chain = get_prompt("cv_extraction") | llm.with_structured_output(CandidateProfile, method="function_calling")
    return chain.invoke({"cv_text": cv_text[:MAX_CV_CHARS]})
