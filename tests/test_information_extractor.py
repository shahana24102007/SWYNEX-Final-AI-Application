"""Tests for candidate information extraction."""

from __future__ import annotations

from src.information_extractor import NOT_DETECTED, extract_candidate_info


def test_extracts_complete_candidate_info():
    resume_text = """
    Priya Nair
    priya.nair@example.com | +91 98765 43210

    Education
    B.Tech in AI & Data Science, Anna University (2020 - 2024)

    Work Experience
    Machine Learning Intern | FinSight Analytics | Jan 2024 - Jul 2024
    - Built NLP pipelines using Python and Scikit-learn.

    Projects
    Resume Matcher
    - Built semantic matching using Sentence Transformers and Streamlit.

    Skills
    Python, Machine Learning, Scikit-learn, Communication

    Certifications
    AWS Certified Cloud Practitioner
    """
    info = extract_candidate_info(resume_text)
    assert info.name == "Priya Nair"
    assert info.email == "priya.nair@example.com"
    assert "98765" in info.phone
    assert len(info.education) >= 1
    assert len(info.experience) >= 1
    assert len(info.projects) >= 1
    assert "Python" in info.technical_skills
    assert "Communication" in info.soft_skills
    assert len(info.certifications) >= 1


def test_missing_fields_return_not_detected():
    minimal_text = "Experienced software engineer working with Python and SQL databases."
    info = extract_candidate_info(minimal_text)

    assert info.name == NOT_DETECTED
    assert info.email == NOT_DETECTED
    assert info.phone == NOT_DETECTED
    assert info.education == []
    assert info.education_display == NOT_DETECTED
    assert info.experience == []
    assert info.projects == []
    assert info.certifications == []
