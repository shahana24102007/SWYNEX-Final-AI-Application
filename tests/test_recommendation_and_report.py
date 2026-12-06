"""Tests for recommendation engine and PDF report generator."""

from __future__ import annotations

from src.information_extractor import extract_candidate_info
from src.recommendation_engine import generate_recommendations
from src.report_generator import generate_pdf_report
from src.resume_parser import extract_text_from_pdf
from src.semantic_matcher import RequirementMatch, SemanticMatchResult
from src.skill_extractor import analyze_skill_gap


def test_recommendations_never_invent_missing_sections():
    resume_text = "Jane Smith\njane@example.com\nSkills: Python, SQL"
    jd_text = (
        "Python Developer\n"
        "Required: Python, FastAPI, Docker, PostgreSQL, Pytest.\n"
        "Responsibilities: Build microservices and automated testing pipelines."
    )
    info = extract_candidate_info(resume_text)
    gap = analyze_skill_gap(resume_text, jd_text)
    sem = SemanticMatchResult(
        similarity_score=42.5,
        raw_cosine_similarity=0.425,
        alignment_label="Partial Semantic Alignment",
        model_name="all-MiniLM-L6-v2",
        requirement_matches=[
            RequirementMatch(
                requirement="Build microservices and automated testing pipelines.",
                similarity_pct=30.0,
                best_matching_excerpt="Skills: Python, SQL",
            )
        ],
    )
    recs = generate_recommendations(resume_text, jd_text, info, gap, sem, word_count=7)

    joined = " ".join(item for _, items in recs.all_recommendations() for item in items)
    assert "No dedicated 'Projects' section was detected" in joined
    assert "No dedicated 'Work Experience' section was detected" in joined
    assert "FastAPI" in joined


def test_pdf_report_generation_is_valid_pdf():
    resume_text = "Jane Smith\njane@example.com\nEducation\nB.S. CS\nSkills: Python, SQL"
    jd_text = "Python Developer requiring Python, SQL, and Docker."
    info = extract_candidate_info(resume_text)
    gap = analyze_skill_gap(resume_text, jd_text)
    sem = SemanticMatchResult(
        similarity_score=64.0,
        raw_cosine_similarity=0.64,
        alignment_label="Moderate Semantic Alignment",
        model_name="all-MiniLM-L6-v2",
    )
    recs = generate_recommendations(resume_text, jd_text, info, gap, sem, word_count=12)

    pdf_bytes = generate_pdf_report(
        candidate_info=info,
        skill_gap=gap,
        semantic_match=sem,
        recommendations=recs,
        target_job_title="Python Developer",
    )
    assert pdf_bytes.startswith(b"%PDF")

    parsed_report = extract_text_from_pdf(pdf_bytes)
    assert "AI Resume Analyzer" in parsed_report.cleaned_text
    assert "Jane Smith" in parsed_report.cleaned_text
    assert "64.0%" in parsed_report.cleaned_text
    assert "NOT a certified ATS score" in parsed_report.cleaned_text
