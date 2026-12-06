"""Tests for PDF resume parsing and error handling."""

from __future__ import annotations

from io import BytesIO

import pymupdf
import pytest

from src.resume_parser import ResumeParseError, extract_text_from_pdf


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_valid_pdf_bytes():
    sample_text = (
        "Alex Rivera\n"
        "alex@example.com\n"
        "Python Developer with experience in FastAPI, Docker, and PostgreSQL."
    )
    pdf_bytes = _make_pdf_bytes(sample_text)
    parsed = extract_text_from_pdf(pdf_bytes)

    assert parsed.page_count == 1
    assert "Alex Rivera" in parsed.cleaned_text
    assert "FastAPI" in parsed.cleaned_text
    assert parsed.word_count >= 10


def test_empty_pdf_bytes_raises():
    with pytest.raises(ResumeParseError, match="empty"):
        extract_text_from_pdf(b"")


def test_non_pdf_bytes_raises():
    with pytest.raises(ResumeParseError, match="valid PDF"):
        extract_text_from_pdf(b"This is plain text, not a PDF file.")


def test_corrupted_pdf_raises():
    with pytest.raises(ResumeParseError, match="corrupted|malformed"):
        extract_text_from_pdf(b"%PDF-1.4\n%corrupted-binary-garbage")


def test_blank_pdf_without_text_raises():
    blank_pdf = _make_pdf_bytes("")
    with pytest.raises(ResumeParseError, match="No selectable text"):
        extract_text_from_pdf(blank_pdf)


def test_wrong_extension_file_like_raises():
    fake_stream = BytesIO(b"hello world")
    fake_stream.name = "resume.docx"
    with pytest.raises(ResumeParseError, match="Unsupported file"):
        extract_text_from_pdf(fake_stream)


def test_password_protected_pdf_raises():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Protected resume content")
    encrypted_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()
    with pytest.raises(ResumeParseError, match="password-protected"):
        extract_text_from_pdf(encrypted_bytes)
