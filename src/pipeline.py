"""End-to-end analysis pipeline coordinating parsing, ATS checks, NLP matching, and reporting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Union

from src.ats_evaluator import ATSCompatibilityResult, evaluate_ats_compatibility
from src.information_extractor import NOT_DETECTED, CandidateInfo, extract_candidate_info
from src.recommendation_engine import RecommendationReport, generate_recommendations
from src.report_generator import generate_pdf_report
from src.resume_parser import ParsedResume, extract_text_from_pdf
from src.semantic_matcher import MODEL_NAME, SemanticMatchResult, compute_semantic_match
from src.skill_extractor import SkillGapResult, analyze_skill_gap


@dataclass
class RoleRelevanceInsights:
    """Factual insights on experience, projects, and education alignment."""

    experience_summary: str
    projects_summary: str
    education_summary: str
    experience_similarity_pct: float | None = None
    projects_similarity_pct: float | None = None
    education_similarity_pct: float | None = None


@dataclass
class AnalysisResult:
    """Complete output of analyzing a resume against a target job description."""

    parsed_resume: ParsedResume
    candidate_info: CandidateInfo
    skill_gap: SkillGapResult
    semantic_match: SemanticMatchResult
    recommendations: RecommendationReport
    target_job_title: str
    pdf_report_bytes: bytes
    ats_compatibility: ATSCompatibilityResult | None = None
    relevance_insights: RoleRelevanceInsights | None = None


def infer_job_title(jd_text: str) -> str:
    """Infer a concise target job title from the first line of the JD if formatted like a header."""
    for line in jd_text.split("\n"):
        cleaned = line.strip()
        if not cleaned:
            continue
        cleaned = re.sub(r"^(?:job\s*title|role|position)\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
        if 2 <= len(cleaned.split()) <= 8 and len(cleaned) <= 70:
            return cleaned
        break
    return "Target Role"


def _build_relevance_insights(
    candidate_info: CandidateInfo,
    semantic_match: SemanticMatchResult,
) -> RoleRelevanceInsights:
    sec_sims = semantic_match.section_similarities
    exp_sim = sec_sims.get("Experience")
    proj_sim = sec_sims.get("Projects")
    edu_sim = sec_sims.get("Education")

    if candidate_info.experience:
        exp_msg = f"{len(candidate_info.experience)} experience line(s) extracted"
        if exp_sim is not None:
            exp_msg += f" — {exp_sim:.1f}% semantic similarity to target JD."
    else:
        exp_msg = f"{NOT_DETECTED} — no standard Work Experience section found."

    if candidate_info.projects:
        proj_msg = f"{len(candidate_info.projects)} project line(s) extracted"
        if proj_sim is not None:
            proj_msg += f" — {proj_sim:.1f}% semantic similarity to target JD."
    else:
        proj_msg = f"{NOT_DETECTED} — no dedicated Projects section found."

    if candidate_info.education:
        edu_msg = f"{candidate_info.education[0]}"
        if len(candidate_info.education) > 1:
            edu_msg += f" (+{len(candidate_info.education) - 1} more)"
        if edu_sim is not None:
            edu_msg += f" — {edu_sim:.1f}% semantic similarity to JD."
    else:
        edu_msg = f"{NOT_DETECTED} — no Education section found."

    return RoleRelevanceInsights(
        experience_summary=exp_msg,
        projects_summary=proj_msg,
        education_summary=edu_msg,
        experience_similarity_pct=exp_sim,
        projects_similarity_pct=proj_sim,
        education_similarity_pct=edu_sim,
    )


def analyze_resume_text_against_jd(
    resume_text: str,
    jd_text: str,
    source_name: str = "resume.pdf",
    page_count: int = 1,
    target_job_title: str | None = None,
    model: Any | None = None,
    model_name: str = MODEL_NAME,
    warnings: list[str] | None = None,
) -> AnalysisResult:
    """Run full analysis starting from already-extracted resume text."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Extracted resume text is empty.")
    if not jd_text or not jd_text.strip():
        raise ValueError("Please provide a non-empty target job description.")

    words = re.findall(r"\S+", resume_text)
    parsed = ParsedResume(
        raw_text=resume_text,
        cleaned_text=resume_text.strip(),
        page_count=page_count,
        char_count=len(resume_text.strip()),
        word_count=len(words),
        source_name=source_name,
        warnings=warnings or [],
    )

    candidate_info = extract_candidate_info(parsed.cleaned_text)
    ats_compatibility = evaluate_ats_compatibility(
        resume_text=parsed.cleaned_text,
        candidate_info=candidate_info,
        jd_text=jd_text,
        page_count=parsed.page_count,
        word_count=parsed.word_count,
    )
    skill_gap = analyze_skill_gap(parsed.cleaned_text, jd_text)
    semantic_match = compute_semantic_match(
        resume_text=parsed.cleaned_text,
        jd_text=jd_text,
        detected_sections=candidate_info.detected_sections,
        model_name=model_name,
        model=model,
    )
    relevance_insights = _build_relevance_insights(candidate_info, semantic_match)
    recommendations = generate_recommendations(
        resume_text=parsed.cleaned_text,
        jd_text=jd_text,
        candidate_info=candidate_info,
        skill_gap=skill_gap,
        semantic_match=semantic_match,
        word_count=parsed.word_count,
    )
    resolved_title = target_job_title.strip() if target_job_title and target_job_title.strip() else infer_job_title(jd_text)
    pdf_bytes = generate_pdf_report(
        candidate_info=candidate_info,
        skill_gap=skill_gap,
        semantic_match=semantic_match,
        recommendations=recommendations,
        target_job_title=resolved_title,
        ats_compatibility=ats_compatibility,
        relevance_insights=relevance_insights,
        parsed_resume=parsed,
    )

    return AnalysisResult(
        parsed_resume=parsed,
        candidate_info=candidate_info,
        skill_gap=skill_gap,
        semantic_match=semantic_match,
        recommendations=recommendations,
        target_job_title=resolved_title,
        pdf_report_bytes=pdf_bytes,
        ats_compatibility=ats_compatibility,
        relevance_insights=relevance_insights,
    )


def analyze_resume_against_jd(
    pdf_input: Union[bytes, bytearray, BinaryIO, str, Path],
    jd_text: str,
    target_job_title: str | None = None,
    model: Any | None = None,
    model_name: str = MODEL_NAME,
) -> AnalysisResult:
    """Validate and parse a PDF resume, then run the full JD matching pipeline."""
    if not jd_text or not jd_text.strip():
        raise ValueError("Please enter a target job description before analyzing.")

    parsed = extract_text_from_pdf(pdf_input)
    return analyze_resume_text_against_jd(
        resume_text=parsed.cleaned_text,
        jd_text=jd_text,
        source_name=parsed.source_name,
        page_count=parsed.page_count,
        target_job_title=target_job_title,
        model=model,
        model_name=model_name,
        warnings=parsed.warnings,
    )
