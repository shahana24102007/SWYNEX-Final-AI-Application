"""PDF resume parsing and validation using PyMuPDF (fitz)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Union

import pymupdf


class ResumeParseError(Exception):
    """Raised when a resume PDF cannot be validated or extracted."""


@dataclass
class ParsedResume:
    """Structured output from PDF resume text extraction."""

    raw_text: str
    cleaned_text: str
    page_count: int
    char_count: int
    word_count: int
    source_name: str = "uploaded_resume.pdf"
    warnings: list[str] = field(default_factory=list)


def _read_pdf_bytes(file_input: Union[bytes, bytearray, BinaryIO, str, Path]) -> tuple[bytes, str]:
    """Read raw bytes and determine a display filename from various input types."""
    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.exists():
            raise ResumeParseError(f"Resume file not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ResumeParseError(
                f"Unsupported file type '{path.suffix or 'unknown'}'. Please upload a PDF (.pdf) resume."
            )
        return path.read_bytes(), path.name

    if isinstance(file_input, (bytes, bytearray)):
        return bytes(file_input), "resume.pdf"

    if hasattr(file_input, "read"):
        source_name = getattr(file_input, "name", "uploaded_resume.pdf") or "uploaded_resume.pdf"
        if not str(source_name).lower().endswith(".pdf"):
            raise ResumeParseError(
                f"Unsupported file '{source_name}'. Please upload a valid PDF (.pdf) file."
            )
        current_pos = file_input.tell() if hasattr(file_input, "tell") else None
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        data = file_input.read()
        if current_pos is not None and hasattr(file_input, "seek"):
            try:
                file_input.seek(current_pos)
            except Exception:
                pass
        if isinstance(data, str):
            raise ResumeParseError("Uploaded file must be binary PDF content, not plain text.")
        return bytes(data), str(source_name)

    raise ResumeParseError("Unsupported resume input type. Expected a PDF file path, stream, or bytes.")


def _clean_extracted_text(text: str) -> str:
    """Normalize PDF text while preserving line breaks needed for section extraction."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # Normalize non-breaking spaces and tabs to regular spaces
    text = text.replace("\u00a0", " ").replace("\t", " ")
    # Collapse excessive spaces within lines while keeping line boundaries
    lines = [re.sub(r"[ ]{2,}", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive empty lines into at most one empty line
    cleaned_lines: list[str] = []
    empty_run = 0
    for line in lines:
        if not line:
            empty_run += 1
            if empty_run <= 1:
                cleaned_lines.append("")
        else:
            empty_run = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def extract_text_from_pdf(file_input: Union[bytes, bytearray, BinaryIO, str, Path]) -> ParsedResume:
    """Validate a PDF resume and extract text using PyMuPDF.

    Raises:
        ResumeParseError: If the file is empty, invalid/corrupted, encrypted,
            not a PDF, or contains no selectable text.
    """
    pdf_bytes, source_name = _read_pdf_bytes(file_input)

    if not pdf_bytes or len(pdf_bytes) == 0:
        raise ResumeParseError("The uploaded PDF file is empty (0 bytes). Please upload a valid resume PDF.")

    # Check PDF signature within first 1024 bytes (per PDF spec, header may follow leading whitespace)
    if b"%PDF" not in pdf_bytes[:1024]:
        raise ResumeParseError(
            "The uploaded file does not appear to be a valid PDF document (missing %PDF header)."
        )

    warnings: list[str] = []
    doc = None
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ResumeParseError(
            f"Unable to open '{source_name}'. The PDF may be corrupted or malformed ({exc})."
        ) from exc

    try:
        if doc.is_encrypted:
            # Attempt empty-password unlock for permission-locked PDFs
            unlocked = doc.authenticate("")
            if not unlocked:
                raise ResumeParseError(
                    f"'{source_name}' is password-protected. Please upload an unlocked PDF resume."
                )

        page_count = doc.page_count
        if page_count == 0:
            raise ResumeParseError(f"'{source_name}' contains 0 pages.")

        page_texts: list[str] = []
        for page_index in range(page_count):
            page = doc.load_page(page_index)
            # 'text' with sort=True keeps multi-column layouts in reading order better than unsorted output
            page_text = page.get_text("text", sort=True)
            if page_text and page_text.strip():
                page_texts.append(page_text.strip())

        raw_text = "\n\n".join(page_texts)
        cleaned_text = _clean_extracted_text(raw_text)

        if not cleaned_text or len(cleaned_text) < 20:
            raise ResumeParseError(
                f"No selectable text could be extracted from '{source_name}'. "
                "The PDF may be empty or scanned as an image. Please upload a text-based PDF."
            )

        words = re.findall(r"\S+", cleaned_text)
        if len(words) < 10:
            warnings.append(
                "Very little text was extracted from this PDF; extraction accuracy may be limited."
            )
        if page_count > 5:
            warnings.append(
                f"Resume has {page_count} pages. Concise 1–2 page resumes are typically easier to screen."
            )

        return ParsedResume(
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            page_count=page_count,
            char_count=len(cleaned_text),
            word_count=len(words),
            source_name=source_name,
            warnings=warnings,
        )
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError(
            f"An unexpected error occurred while reading '{source_name}': {exc}"
        ) from exc
    finally:
        if doc is not None:
            doc.close()
