"""Tests for rule-based ATS compatibility evaluation."""

from __future__ import annotations

from src.ats_evaluator import ATS_DISCLAIMER, evaluate_ats_compatibility
from src.information_extractor import extract_candidate_info


def test_ats_complete_resume_scores_high():
    resume_text = """
    Alex Rivera
    alex.rivera@example.com | +1 (555) 234-8910

    Summary
    Backend Python Developer building FastAPI and PostgreSQL microservices.

    Education
    B.S. in Computer Science, University of Texas (2019 - 2023)

    Work Experience
    Python Developer | CloudMetrics | 2023 - Present
    - Built scalable REST API services in Python, FastAPI, Docker, and AWS.
    - Automated unit tests with Pytest and PostgreSQL queries.

    Projects
    LogPulse API Monitor
    - Built asynchronous monitoring API using FastAPI, Docker, and PostgreSQL.

    Technical Skills
    Python, FastAPI, PostgreSQL, Docker, AWS, Pytest, Git, REST API

    Soft Skills
    Communication, Problem Solving

    Certifications
    AWS Certified Cloud Practitioner
    """
    jd_text = "Python Developer requiring Python, FastAPI, PostgreSQL, Docker, AWS, and Pytest."
    info = extract_candidate_info(resume_text)
    ats = evaluate_ats_compatibility(resume_text, info, jd_text=jd_text, page_count=1)

    assert ats.ats_score >= 80.0
    assert ats.compatibility_level == "Strong ATS Readiness"
    assert ats.contact_checks["Email Address"] is True
    assert ats.section_completeness["Work Experience"] is True
    assert ats.keyword_coverage_pct >= 80.0
    assert ats.disclaimer == ATS_DISCLAIMER


def test_ats_missing_contact_and_sections_flagged():
    short_text = "Looking for work. Familiar with Python."
    info = extract_candidate_info(short_text)
    ats = evaluate_ats_compatibility(short_text, info, jd_text="Python FastAPI Docker AWS", page_count=1)

    assert ats.ats_score < 60.0
    assert ats.contact_checks["Email Address"] is False
    assert "Email Address" in ats.missing_sections
    assert "Work Experience" in ats.missing_sections
    assert len(ats.recommendations) >= 2


def test_ats_empty_resume_handled_safely():
    info = extract_candidate_info("")
    ats = evaluate_ats_compatibility("   ", info, jd_text="Python Developer")

    assert ats.ats_score == 0.0
    assert ats.checks[0].status == "fail"


def test_ats_does_not_reward_keyword_stuffing():
    base_resume = (
        "Jane Doe\njane@example.com\n555-123-4567\n"
        "Education\nB.S. Computer Science\n"
        "Skills\nPython\n"
        "Experience\nBuilt Python service."
    )
    stuffed_resume = base_resume + ("\nPython Python Python Python Python Python Python")
    jd = "Python Developer"

    ats_base = evaluate_ats_compatibility(base_resume, extract_candidate_info(base_resume), jd_text=jd)
    ats_stuffed = evaluate_ats_compatibility(stuffed_resume, extract_candidate_info(stuffed_resume), jd_text=jd)

    assert ats_stuffed.ats_score <= ats_base.ats_score
    assert len(ats_stuffed.keyword_stuffing_flags) >= 1
