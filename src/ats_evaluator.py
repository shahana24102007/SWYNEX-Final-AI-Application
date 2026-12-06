"""Rule-based ATS compatibility, readability, section completeness, and keyword analysis."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from src.information_extractor import NOT_DETECTED, CandidateInfo
from src.recommendation_engine import STOPWORDS
from src.skill_extractor import extract_skills

ATS_DISCLAIMER = (
    "Disclaimer: This ATS Compatibility indicator uses transparent, rule-based formatting, "
    "structure, and keyword heuristics. It is NOT an official score from any commercial ATS "
    "(such as Workday, Greenhouse, Taleo, or iCIMS), as each platform uses proprietary parsing and ranking."
)


@dataclass
class ATSCheckItem:
    """Single transparent check contributing to ATS evaluation."""

    name: str
    category: str
    status: str  # "pass", "warning", "fail"
    points_earned: float
    max_points: float
    detail: str


@dataclass
class ATSCompatibilityResult:
    """Full rule-based ATS readiness evaluation for an uploaded resume."""

    ats_score: float
    compatibility_level: str
    checks: list[ATSCheckItem] = field(default_factory=list)
    contact_checks: dict[str, bool] = field(default_factory=dict)
    section_completeness: dict[str, bool] = field(default_factory=dict)
    present_sections: list[str] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)
    readability_warnings: list[str] = field(default_factory=list)
    jd_keywords_matched: list[str] = field(default_factory=list)
    jd_keywords_missing: list[str] = field(default_factory=list)
    keyword_coverage_pct: float = 0.0
    keyword_stuffing_flags: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    disclaimer: str = ATS_DISCLAIMER


def _extract_unique_jd_keywords(jd_text: str, max_keywords: int = 20) -> list[str]:
    """Extract unique high-signal domain terms and canonical skills from the JD."""
    jd_skills = extract_skills(jd_text)
    seen_lower = {s.lower() for s in jd_skills}
    keywords: list[str] = list(jd_skills)

    tokens = re.findall(r"\b[a-z][a-z0-9\-/+]{2,}\b", jd_text.lower())
    counts = Counter(
        tok
        for tok in tokens
        if tok not in STOPWORDS and tok not in seen_lower and not tok.isdigit()
    )
    for word, _freq in counts.most_common(30):
        # Skip single fragments of multi-word/dotted skills
        if any(word in skill.lower().replace(".", " ").split() for skill in jd_skills):
            continue
        if word not in seen_lower:
            seen_lower.add(word)
            keywords.append(word)
        if len(keywords) >= max_keywords:
            break
    return keywords


def _detect_keyword_stuffing(resume_text: str, tracked_terms: list[str]) -> list[str]:
    """Flag disproportionate repetition of individual skills/keywords without rewarding it."""
    if not resume_text.strip():
        return []
    lower_text = resume_text.lower()
    word_count = max(1, len(re.findall(r"\S+", resume_text)))
    flags: list[str] = []
    for term in tracked_terms:
        if len(term) <= 2:
            continue
        occurrences = len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(term.lower())}(?![A-Za-z0-9_])", lower_text))
        density = occurrences / word_count
        if occurrences >= 7 or (occurrences >= 5 and density > 0.04):
            flags.append(f"'{term}' appears {occurrences} times ({density * 100:.1f}% of words)")
    return flags


def _assess_formatting_risks(resume_text: str, page_count: int) -> tuple[list[str], int]:
    """Inspect extracted text for layout patterns that often hinder ATS parsers."""
    warnings: list[str] = []
    lines = [line.strip() for line in resume_text.split("\n") if line.strip()]
    if not lines:
        return ["No readable lines detected after text extraction."], 0

    non_ascii_chars = sum(1 for ch in resume_text if ord(ch) > 127 and ch not in "•●▪▫◦–—’‘“”©®™")
    non_ascii_ratio = non_ascii_chars / max(1, len(resume_text))
    if non_ascii_ratio > 0.03:
        warnings.append(
            "High density of special/non-ASCII symbols detected, which can indicate icon fonts or custom glyphs that some ATS parsers misread."
        )

    short_fragment_lines = sum(1 for line in lines if len(line) <= 2)
    if len(lines) >= 10 and (short_fragment_lines / len(lines)) > 0.25:
        warnings.append(
            "Many 1–2 character line fragments were detected, often caused by multi-column tables, text boxes, or vertical dividers."
        )

    very_long_lines = sum(1 for line in lines if len(line) > 220)
    if very_long_lines >= 3:
        warnings.append(
            "Several very long unwrapped paragraphs (>220 characters) detected; concise bullet points improve ATS and recruiter scannability."
        )

    if page_count > 3:
        warnings.append(
            f"Resume spans {page_count} pages. Keeping technical resumes to 1–2 pages typically improves ATS and reviewer clarity."
        )

    return warnings, len(warnings)


def evaluate_ats_compatibility(
    resume_text: str,
    candidate_info: CandidateInfo,
    jd_text: str = "",
    page_count: int = 1,
    word_count: int | None = None,
) -> ATSCompatibilityResult:
    """Run transparent rule-based ATS compatibility evaluation on extracted resume content."""
    if not resume_text or not resume_text.strip():
        return ATSCompatibilityResult(
            ats_score=0.0,
            compatibility_level="Poor ATS Readiness",
            checks=[
                ATSCheckItem(
                    name="Text Extraction",
                    category="Readability",
                    status="fail",
                    points_earned=0.0,
                    max_points=100.0,
                    detail="No readable text was extracted from the resume.",
                )
            ],
            readability_warnings=["No selectable text available for ATS parsing."],
            recommendations=["Upload a text-based PDF exported from a word processor rather than a scanned image."],
        )

    words = word_count if word_count is not None else len(re.findall(r"\S+", resume_text))
    checks: list[ATSCheckItem] = []

    # 1. Contact Information Checks (25 points)
    has_name = candidate_info.name != NOT_DETECTED
    has_email = candidate_info.email != NOT_DETECTED
    has_phone = candidate_info.phone != NOT_DETECTED

    contact_checks = {
        "Candidate Name": has_name,
        "Email Address": has_email,
        "Phone Number": has_phone,
    }

    checks.append(
        ATSCheckItem(
            name="Candidate Name",
            category="Contact Info",
            status="pass" if has_name else "warning",
            points_earned=8.0 if has_name else 0.0,
            max_points=8.0,
            detail=f"Detected: {candidate_info.name}" if has_name else "Candidate name was not clearly detected at top of resume.",
        )
    )
    checks.append(
        ATSCheckItem(
            name="Email Address",
            category="Contact Info",
            status="pass" if has_email else "fail",
            points_earned=9.0 if has_email else 0.0,
            max_points=9.0,
            detail=f"Detected: {candidate_info.email}" if has_email else "No valid email address detected.",
        )
    )
    checks.append(
        ATSCheckItem(
            name="Phone Number",
            category="Contact Info",
            status="pass" if has_phone else "warning",
            points_earned=8.0 if has_phone else 0.0,
            max_points=8.0,
            detail=f"Detected: {candidate_info.phone}" if has_phone else "No phone number detected.",
        )
    )

    # 2. Section Completeness (35 points)
    has_summary = bool(candidate_info.detected_sections.get("summary", "").strip())
    has_education = bool(candidate_info.education)
    has_experience = bool(candidate_info.experience)
    has_projects = bool(candidate_info.projects)
    has_tech_skills = bool(candidate_info.technical_skills)
    has_soft_skills = bool(candidate_info.soft_skills)
    has_certs = bool(candidate_info.certifications)

    section_completeness = {
        "Candidate Name": has_name,
        "Email Address": has_email,
        "Phone Number": has_phone,
        "Professional Summary": has_summary,
        "Education": has_education,
        "Work Experience": has_experience,
        "Projects": has_projects,
        "Technical Skills": has_tech_skills,
        "Soft Skills": has_soft_skills,
        "Certifications": has_certs,
    }
    present_sections = [name for name, ok in section_completeness.items() if ok]
    missing_sections = [name for name, ok in section_completeness.items() if not ok]

    checks.append(
        ATSCheckItem(
            name="Work Experience Section",
            category="Structure",
            status="pass" if has_experience else "warning",
            points_earned=10.0 if has_experience else 0.0,
            max_points=10.0,
            detail=f"{len(candidate_info.experience)} line(s) extracted." if has_experience else "No standard Work Experience heading detected.",
        )
    )
    checks.append(
        ATSCheckItem(
            name="Education Section",
            category="Structure",
            status="pass" if has_education else "warning",
            points_earned=8.0 if has_education else 0.0,
            max_points=8.0,
            detail=f"{len(candidate_info.education)} line(s) extracted." if has_education else "No Education section detected.",
        )
    )
    checks.append(
        ATSCheckItem(
            name="Technical Skills",
            category="Structure",
            status="pass" if has_tech_skills else "fail",
            points_earned=7.0 if has_tech_skills else 0.0,
            max_points=7.0,
            detail=f"{len(candidate_info.technical_skills)} canonical technical skill(s) detected." if has_tech_skills else "No technical skills recognized.",
        )
    )
    checks.append(
        ATSCheckItem(
            name="Projects Section",
            category="Structure",
            status="pass" if has_projects else "warning",
            points_earned=6.0 if has_projects else 0.0,
            max_points=6.0,
            detail=f"{len(candidate_info.projects)} line(s) extracted." if has_projects else "No Projects section detected.",
        )
    )
    checks.append(
        ATSCheckItem(
            name="Summary & Certifications",
            category="Structure",
            status="pass" if (has_summary and has_certs) else ("warning" if (has_summary or has_certs) else "warning"),
            points_earned=(2.0 if has_summary else 0.0) + (2.0 if has_certs else 0.0),
            max_points=4.0,
            detail=f"Summary: {'Yes' if has_summary else 'No'} | Certifications: {'Yes' if has_certs else 'No'}",
        )
    )

    # 3. ATS Readability & Formatting (25 points)
    recognized_headings = [k for k in candidate_info.detected_sections.keys() if k != "header"]
    heading_pts = 8.0 if len(recognized_headings) >= 3 else (4.0 if len(recognized_headings) >= 1 else 0.0)
    checks.append(
        ATSCheckItem(
            name="Recognizable Section Headings",
            category="Readability",
            status="pass" if len(recognized_headings) >= 3 else ("warning" if recognized_headings else "fail"),
            points_earned=heading_pts,
            max_points=8.0,
            detail=f"Detected standard headings: {', '.join(h.title() for h in recognized_headings) or 'None'}.",
        )
    )

    length_ok = 120 <= words <= 1100
    length_pts = 7.0 if length_ok else (3.5 if 50 <= words < 120 or words > 1100 else 1.0)
    checks.append(
        ATSCheckItem(
            name="Readable Text & Length",
            category="Readability",
            status="pass" if length_ok else "warning",
            points_earned=length_pts,
            max_points=7.0,
            detail=f"Extracted {words} words across {page_count} page(s)."
            + ("" if length_ok else " Ideal scannable range is typically 150–1,100 words."),
        )
    )

    format_warnings, warning_count = _assess_formatting_risks(resume_text, page_count)
    format_pts = max(0.0, 10.0 - (3.5 * warning_count))
    checks.append(
        ATSCheckItem(
            name="Layout & Formatting Cleanliness",
            category="Readability",
            status="pass" if warning_count == 0 else "warning",
            points_earned=round(format_pts, 1),
            max_points=10.0,
            detail="No layout interference patterns detected." if warning_count == 0 else f"{warning_count} formatting risk(s) flagged.",
        )
    )

    # 4. Unique Keyword Coverage (15 points — never rewards keyword repetition)
    if jd_text and jd_text.strip():
        jd_keywords = _extract_unique_jd_keywords(jd_text, max_keywords=20)
        resume_lower = resume_text.lower()
        resume_skills_lower = {s.lower() for s in extract_skills(resume_text)}

        matched_kw: list[str] = []
        missing_kw: list[str] = []
        for kw in jd_keywords:
            kw_low = kw.lower()
            if kw_low in resume_skills_lower or re.search(rf"(?<![A-Za-z0-9_]){re.escape(kw_low)}(?![A-Za-z0-9_])", resume_lower):
                matched_kw.append(kw)
            else:
                missing_kw.append(kw)

        kw_cov = round((len(matched_kw) / len(jd_keywords)) * 100.0, 1) if jd_keywords else 0.0
        kw_pts = round((kw_cov / 100.0) * 15.0, 1)
        stuffing_flags = _detect_keyword_stuffing(resume_text, jd_keywords)
        if stuffing_flags:
            format_warnings.append(
                "High repetition detected for certain terms (" + "; ".join(stuffing_flags[:3]) + "). "
                "Modern screeners do not reward repetitive keyword stuffing."
            )
        checks.append(
            ATSCheckItem(
                name="Unique JD Keyword Alignment",
                category="Keywords",
                status="pass" if kw_cov >= 60.0 else ("warning" if kw_cov >= 30.0 else "fail"),
                points_earned=kw_pts,
                max_points=15.0,
                detail=f"{len(matched_kw)} of {len(jd_keywords)} unique JD keywords found ({kw_cov:.1f}%).",
            )
        )
    else:
        matched_kw = []
        missing_kw = []
        kw_cov = 0.0
        stuffing_flags = []
        # Award neutral baseline if evaluated standalone without JD, or scale out of 85
        checks.append(
            ATSCheckItem(
                name="Unique JD Keyword Alignment",
                category="Keywords",
                status="warning",
                points_earned=0.0,
                max_points=15.0,
                detail="Provide a target job description to evaluate role-specific keyword coverage.",
            )
        )

    total_earned = sum(c.points_earned for c in checks)
    total_max = sum(c.max_points for c in checks)
    ats_score = round((total_earned / total_max) * 100.0, 1) if total_max > 0 else 0.0

    if ats_score >= 80.0:
        level = "Strong ATS Readiness"
    elif ats_score >= 60.0:
        level = "Moderate ATS Readiness"
    else:
        level = "Needs ATS Improvements"

    # Build factual, non-hallucinatory ATS recommendations
    recommendations: list[str] = []
    if not has_email or not has_phone or not has_name:
        missing_contact = [k for k, v in contact_checks.items() if not v]
        recommendations.append(
            f"Missing contact metadata ({', '.join(missing_contact)}). Place your name, email, and phone in plain text at the top of the PDF rather than inside images or headers/footers."
        )
    if len(recognized_headings) < 3:
        recommendations.append(
            "Use clear, standard section headings such as 'Summary', 'Experience', 'Projects', 'Education', and 'Technical Skills' so automated parsers classify sections reliably."
        )
    if not has_experience and not has_projects:
        recommendations.append(
            "Neither a Work Experience nor a Projects section was detected. Include relevant internships, employment, or hands-on projects under standard headings."
        )
    if format_warnings:
        recommendations.extend(format_warnings)
    if missing_kw:
        recommendations.append(
            f"Relevant job description terms absent from your resume include: {', '.join(missing_kw[:8])}. "
            "Only incorporate terms that accurately reflect your genuine experience."
        )
    if not recommendations:
        recommendations.append(
            "Your resume structure, contact headers, section headings, and unique keyword alignment are well formatted for standard text-based ATS parsing."
        )

    return ATSCompatibilityResult(
        ats_score=ats_score,
        compatibility_level=level,
        checks=checks,
        contact_checks=contact_checks,
        section_completeness=section_completeness,
        present_sections=present_sections,
        missing_sections=missing_sections,
        readability_warnings=format_warnings,
        jd_keywords_matched=matched_kw,
        jd_keywords_missing=missing_kw,
        keyword_coverage_pct=kw_cov,
        keyword_stuffing_flags=stuffing_flags,
        recommendations=recommendations,
        disclaimer=ATS_DISCLAIMER,
    )
