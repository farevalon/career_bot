from io import BytesIO

import pytest
from docx import Document

from career_bot.data.cv_parser import extract_text


def test_extract_txt():
    assert extract_text("cv.txt", b"  Jane Doe\nData Scientist  ") == "Jane Doe\nData Scientist"


def test_extract_docx():
    doc = Document()
    doc.add_paragraph("Jane Doe")
    doc.add_paragraph("Python, SQL")
    buf = BytesIO()
    doc.save(buf)
    assert "Python, SQL" in extract_text("cv.docx", buf.getvalue())


def test_unsupported_type():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_text("cv.png", b"x")


def test_empty_file():
    with pytest.raises(ValueError, match="No text"):
        extract_text("cv.txt", b"   ")


def test_rejects_oversized_file():
    import pytest

    from career_bot.data.cv_parser import MAX_CV_BYTES, extract_text

    with pytest.raises(ValueError, match="larger than"):
        extract_text("cv.txt", b"x" * (MAX_CV_BYTES + 1))
