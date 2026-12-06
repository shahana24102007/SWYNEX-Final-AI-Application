"""End-to-end UI workflow tests for the upgraded Enterprise AI SaaS app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_initial_overview_and_missing_resume_error():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Navigate to Resume Analysis via sidebar radio
    at.radio(key="nav_page").set_value("Resume Analysis").run()
    assert not at.exception

    # Click "Analyze Resume" without uploading or selecting a demo resume
    analyze_btn = [b for b in at.button if b.label == "Analyze Resume"][0]
    analyze_btn.click().run()
    assert not at.exception
    assert any("upload a valid, non-empty PDF resume" in err.value for err in at.error)


def test_app_full_resume_ats_and_job_match_workflow():
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception

    at.radio(key="nav_page").set_value("Resume Analysis").run()
    at.selectbox(key="resume_source_choice").select("Alex Rivera — Python Developer (Demo PDF)").run()
    assert not at.exception
    assert at.session_state["parsed_preview"] is not None

    analyze_btn = [b for b in at.button if b.label == "Analyze Resume"][0]
    analyze_btn.click().run()
    assert not at.exception

    result = at.session_state["analysis_result"]
    assert result is not None
    assert result.candidate_info.name == "Alex Rivera"
    assert result.ats_compatibility is not None
    assert result.ats_compatibility.ats_score > 70.0
    assert result.semantic_match.similarity_score > 50.0
    assert result.pdf_report_bytes.startswith(b"%PDF")

    # Visit ATS Evaluation, Job Matching, Recommendations, Reports pages cleanly
    for page in ["ATS Evaluation", "Job Matching", "Recommendations", "Reports"]:
        at.radio(key="nav_page").set_value(page).run()
        assert not at.exception


def test_app_empty_jd_validation():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

    at.radio(key="nav_page").set_value("Resume Analysis").run()
    at.selectbox(key="resume_source_choice").select("Alex Rivera — Python Developer (Demo PDF)").run()
    at.text_area(key="jd_text_value").set_value("   ").run()
    analyze_btn = [b for b in at.button if b.label == "Analyze Resume"][0]
    analyze_btn.click().run()
    assert not at.exception
    assert any("target job description" in err.value.lower() for err in at.error)


def test_app_model_evaluation_and_failure_analysis_pages():
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()

    at.radio(key="nav_page").set_value("Model Evaluation").run()
    assert not at.exception
    assert at.session_state["eval_result"] is not None
    assert at.session_state["eval_result"].test_size >= 20

    at.radio(key="nav_page").set_value("Failure Analysis").run()
    assert not at.exception
    assert at.session_state["failure_report"] is not None
