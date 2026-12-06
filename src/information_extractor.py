"""Structured candidate information extraction from resume text.

Never fabricates missing candidate details; returns 'Not detected' when unavailable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.skill_extractor import extract_skills, split_technical_and_soft_skills

NOT_DETECTED = "Not detected"

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Match international or domestic phone numbers while avoiding 4-digit year ranges like 2021-2024
PHONE_RE = re.compile(
    r"(?:(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,5}[\s.-]?\d{3,5})"
)
YEAR_RANGE_RE = re.compile(r"^\s*(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}\s*$")
URL_RE = re.compile(r"(?:https?://|www\.|linkedin\.com|github\.com)", re.IGNORECASE)

SECTION_PATTERNS: dict[str, list[str]] = {
    "summary": [
        "summary",
        "professional summary",
        "profile",
        "career objective",
        "objective",
        "about me",
    ],
    "education": [
        "education",
        "academic background",
        "academic qualifications",
        "qualifications",
        "educational background",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "internships",
        "internship experience",
    ],
    "projects": [
        "projects",
        "key projects",
        "personal projects",
        "academic projects",
        "selected projects",
        "project experience",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "skills & tools",
        "technical stack",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "certifications & awards",
        "courses & certifications",
        "licenses",
    ],
    "other": [
        "achievements",
        "awards",
        "publications",
        "extracurricular",
        "volunteer",
        "languages",
        "interests",
    ],
}

NON_NAME_TERMS = {
    "resume",
    "curriculum vitae",
    "cv",
    "profile",
    "summary",
    "objective",
    "contact",
    "experience",
    "education",
    "skills",
    "projects",
    "certifications",
    "email",
    "phone",
    "address",
    "portfolio",
    "developer",
    "engineer",
    "scientist",
    "analyst",
    "intern",
    "manager",
    "architect",
}


@dataclass
class CandidateInfo:
    """Extracted candidate metadata and resume sections."""

    name: str = NOT_DETECTED
    email: str = NOT_DETECTED
    phone: str = NOT_DETECTED
    education: list[str] = field(default_factory=list)
    experience: list[str] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    technical_skills: list[str] = field(default_factory=list)
    soft_skills: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    detected_sections: dict[str, str] = field(default_factory=dict)

    @property
    def education_display(self) -> str:
        return "\n".join(self.education) if self.education else NOT_DETECTED

    @property
    def experience_display(self) -> str:
        return "\n".join(self.experience) if self.experience else NOT_DETECTED

    @property
    def projects_display(self) -> str:
        return "\n".join(self.projects) if self.projects else NOT_DETECTED

    @property
    def certifications_display(self) -> str:
        return "\n".join(self.certifications) if self.certifications else NOT_DETECTED


def _normalize_header_candidate(line: str) -> str:
    cleaned = re.sub(r"^[\s•\-–—*#]+|[\s:•\-–—*#]+$", "", line).lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _match_section_header(line: str) -> str | None:
    """Return canonical section key if a line is a standalone section header."""
    stripped = line.strip()
    if not stripped or len(stripped) > 48:
        return None
    normalized = _normalize_header_candidate(stripped)
    for section_key, aliases in SECTION_PATTERNS.items():
        if normalized in aliases:
            return section_key
    return None


def _segment_sections(text: str) -> dict[str, str]:
    """Split resume text into detected sections keyed by canonical section name."""
    sections: dict[str, list[str]] = {}
    current_section = "header"
    sections[current_section] = []

    for line in text.split("\n"):
        matched_section = _match_section_header(line)
        if matched_section is not None:
            current_section = matched_section
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    return {
        key: "\n".join(lines).strip()
        for key, lines in sections.items()
        if "\n".join(lines).strip()
    }


def _extract_email(text: str) -> str:
    match = EMAIL_RE.search(text)
    return match.group(0) if match else NOT_DETECTED


def _extract_phone(text: str) -> str:
    for match in PHONE_RE.finditer(text):
        candidate = match.group(0).strip()
        if YEAR_RANGE_RE.match(candidate):
            continue
        digits = re.sub(r"\D", "", candidate)
        if 10 <= len(digits) <= 15:
            return candidate
    return NOT_DETECTED


def _looks_like_person_name(candidate: str) -> bool:
    """Validate whether a short text fragment is plausibly a candidate name."""
    if not candidate or len(candidate) > 50:
        return False
    if EMAIL_RE.search(candidate) or URL_RE.search(candidate) or re.search(r"\d", candidate):
        return False
    lower = candidate.lower().strip()
    if lower in NON_NAME_TERMS:
        return False
    if any(term in lower.split() for term in {"resume", "curriculum", "vitae", "summary", "experience"}):
        return False

    words = [w for w in re.split(r"\s+", candidate.strip()) if w]
    if not (2 <= len(words) <= 4):
        return False

    # Reject if most words are job-role descriptors rather than a person's name
    role_words = {"developer", "engineer", "scientist", "analyst", "manager", "designer", "intern"}
    if any(w.lower().strip(",.") in role_words for w in words):
        return False

    # Each word should contain mostly letters (allow initials like "A." or hyphenated names)
    for word in words:
        if not re.match(r"^[A-Za-z][A-Za-z'.-]*$", word):
            return False
    return True


def _extract_name(text: str) -> str:
    """Attempt to extract candidate name from top header lines without guessing."""
    top_lines = [line.strip() for line in text.split("\n") if line.strip()][:8]
    for line in top_lines:
        if _match_section_header(line):
            break
        # Handle lines formatted as "Jane Doe | Python Developer" or "Jane Doe - ML Engineer"
        segments = re.split(r"\s*[|•·—–]\s*|\s+-\s+", line)
        for segment in segments[:2]:
            cleaned = segment.strip(" ,:-")
            if _looks_like_person_name(cleaned):
                return cleaned.title() if cleaned.isupper() else cleaned
    return NOT_DETECTED


def _extract_section_items(section_text: str, max_items: int = 12) -> list[str]:
    """Extract clean non-empty lines/bullets from a section without fabricating entries."""
    if not section_text or not section_text.strip():
        return []

    items: list[str] = []
    for raw_line in section_text.split("\n"):
        cleaned = re.sub(r"^[•●▪▫◦\-–—*]+\s*", "", raw_line).strip()
        if not cleaned or len(cleaned) < 3:
            continue
        items.append(cleaned)
        if len(items) >= max_items:
            break
    return items


def extract_candidate_info(resume_text: str) -> CandidateInfo:
    """Extract structured candidate metadata from resume text."""
    if not resume_text or not resume_text.strip():
        return CandidateInfo()

    sections = _segment_sections(resume_text)
    all_skills = extract_skills(resume_text)
    technical_skills, soft_skills = split_technical_and_soft_skills(all_skills)

    return CandidateInfo(
        name=_extract_name(resume_text),
        email=_extract_email(resume_text),
        phone=_extract_phone(resume_text),
        education=_extract_section_items(sections.get("education", ""), max_items=10),
        experience=_extract_section_items(sections.get("experience", ""), max_items=15),
        projects=_extract_section_items(sections.get("projects", ""), max_items=12),
        technical_skills=technical_skills,
        soft_skills=soft_skills,
        certifications=_extract_section_items(sections.get("certifications", ""), max_items=10),
        detected_sections=sections,
    )
