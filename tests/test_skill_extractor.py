"""Tests for skill extraction, normalization, deduplication, and gap analysis."""

from __future__ import annotations

from src.skill_extractor import analyze_skill_gap, extract_skills


def test_skill_normalization_and_deduplication():
    text = (
        "Experienced in ML, Machine Learning, NLP, natural language processing, "
        "sklearn, Scikit-learn, ReactJS, React, postgres, PostgreSQL, k8s, and GCP."
    )
    skills = extract_skills(text)

    assert skills.count("Machine Learning") == 1
    assert skills.count("Natural Language Processing") == 1
    assert skills.count("Scikit-learn") == 1
    assert skills.count("React") == 1
    assert skills.count("PostgreSQL") == 1
    assert "Kubernetes" in skills
    assert "Google Cloud Platform" in skills


def test_no_false_positives_on_short_tokens():
    # Lowercase 'r', 'c', 'go', and 'curriculum vitae (cv)' should not falsely match R, C, Go, or Computer Vision
    text = "Curriculum Vitae (CV). I want to go forward with a career in software and create reports."
    skills = extract_skills(text)
    assert "R" not in skills
    assert "C" not in skills
    assert "Go" not in skills
    assert "Computer Vision" not in skills


def test_skill_gap_calculation():
    resume = "Skills: Python, FastAPI, PostgreSQL, Docker, Communication"
    jd = "Required: Python, FastAPI, PostgreSQL, Kubernetes, AWS, Communication"

    gap = analyze_skill_gap(resume, jd)

    assert gap.matched_skills == ["Python", "FastAPI", "PostgreSQL", "Communication"]
    assert gap.missing_skills == ["AWS", "Kubernetes"]
    assert gap.additional_skills == ["Docker"]
    assert gap.coverage_percentage == pytest_approx(66.7, 0.1)


def test_required_vs_preferred_skill_separation():
    resume = "Skills: Python, FastAPI, PostgreSQL"
    jd = """
    Required Skills:
    - Python, FastAPI, PostgreSQL, Docker

    Preferred Qualifications:
    - Kubernetes, Redis
    """
    gap = analyze_skill_gap(resume, jd)

    assert gap.has_explicit_preferred_section is True
    assert gap.matched_required_skills == ["Python", "FastAPI", "PostgreSQL"]
    assert gap.missing_required_skills == ["Docker"]
    assert gap.missing_preferred_skills == ["PostgreSQL" if False else "Redis", "Kubernetes"] or set(gap.missing_preferred_skills) == {"Kubernetes", "Redis"}
    assert gap.required_coverage_percentage == pytest_approx(75.0, 0.1)
    assert gap.preferred_coverage_percentage == pytest_approx(0.0, 0.1)


def test_unknown_skills_do_not_crash():
    gap = analyze_skill_gap("Expert in ZypherLangX and FooBarFramework99", "Looking for Python and ZyxTech")
    assert "ZypherLangX" not in gap.resume_skills
    assert gap.missing_required_skills == ["Python"]


def pytest_approx(expected: float, tol: float):
    import pytest

    return pytest.approx(expected, abs=tol)
