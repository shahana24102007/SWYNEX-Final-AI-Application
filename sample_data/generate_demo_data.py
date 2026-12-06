"""Generate demonstration PDF resumes, candidate analyses, and Task 3 model evaluation outputs.

Run from project root:
    python sample_data/generate_demo_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.failure_analyzer import analyze_failure_cases
from src.model_evaluator import evaluate_model_on_dataset
from src.pipeline import analyze_resume_against_jd
from src.report_generator import generate_model_evaluation_csv, generate_model_evaluation_pdf
from src.semantic_matcher import load_embedding_model

SAMPLE_RESUME_DIR = PROJECT_ROOT / "sample_data" / "sample_resumes"
SAMPLE_JD_DIR = PROJECT_ROOT / "sample_data" / "sample_job_descriptions"
SAMPLE_OUTPUT_DIR = PROJECT_ROOT / "sample_data" / "sample_outputs"


def text_to_pdf(txt_path: Path, pdf_path: Path) -> None:
    """Render a plain-text demonstration resume into a clean selectable-text PDF."""
    content = txt_path.read_text(encoding="utf-8")
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    normal = ParagraphStyle(
        "DemoBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        spaceAfter=4,
    )
    heading = ParagraphStyle(
        "DemoHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        spaceBefore=8,
        spaceAfter=4,
    )

    section_headers = {
        "Summary",
        "Education",
        "Work Experience",
        "Projects",
        "Technical Skills",
        "Soft Skills",
        "Certifications",
    }

    story = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 5))
            continue
        style = heading if line in section_headers else normal
        story.append(Paragraph(escape(line), style))

    doc.build(story)


def main() -> None:
    SAMPLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    resume_pairs = [
        ("alex_rivera_python_dev", "python_developer", "Alex Rivera vs Python Developer (Strong Match)"),
        ("priya_nair_ml_engineer", "machine_learning_engineer", "Priya Nair vs Machine Learning Engineer (Partial/Moderate Match)"),
        ("jordan_lee_frontend_dev", "frontend_developer", "Jordan Lee vs Frontend Developer (Strong Match)"),
        ("jordan_lee_frontend_dev", "python_developer", "Jordan Lee vs Python Developer (Poor / Cross-Role Match)"),
    ]

    for txt_file in sorted(SAMPLE_RESUME_DIR.glob("*.txt")):
        pdf_path = txt_file.with_suffix(".pdf")
        text_to_pdf(txt_file, pdf_path)
        print(f"Generated demonstration PDF: {pdf_path.name}")

    model = load_embedding_model()
    summary_records = []

    for resume_stem, jd_stem, label in resume_pairs:
        pdf_path = SAMPLE_RESUME_DIR / f"{resume_stem}.pdf"
        jd_path = SAMPLE_JD_DIR / f"{jd_stem}.txt"
        jd_text = jd_path.read_text(encoding="utf-8")

        result = analyze_resume_against_jd(pdf_input=pdf_path, jd_text=jd_text, model=model)

        output_slug = f"{resume_stem}__vs__{jd_stem}"
        report_pdf_path = SAMPLE_OUTPUT_DIR / f"{output_slug}_report.pdf"
        report_pdf_path.write_bytes(result.pdf_report_bytes)

        record = {
            "demo_case": label,
            "is_demonstration_data": True,
            "resume_file": pdf_path.name,
            "jd_file": jd_path.name,
            "target_job_title": result.target_job_title,
            "ats_compatibility": {
                "ats_score": result.ats_compatibility.ats_score if result.ats_compatibility else None,
                "compatibility_level": result.ats_compatibility.compatibility_level if result.ats_compatibility else None,
                "present_sections": result.ats_compatibility.present_sections if result.ats_compatibility else [],
                "missing_sections": result.ats_compatibility.missing_sections if result.ats_compatibility else [],
                "keyword_coverage_pct": result.ats_compatibility.keyword_coverage_pct if result.ats_compatibility else None,
            },
            "candidate_info": {
                "name": result.candidate_info.name,
                "email": result.candidate_info.email,
                "phone": result.candidate_info.phone,
                "education": result.candidate_info.education,
                "experience_count": len(result.candidate_info.experience),
                "projects_count": len(result.candidate_info.projects),
                "certifications": result.candidate_info.certifications,
                "technical_skills": result.candidate_info.technical_skills,
                "soft_skills": result.candidate_info.soft_skills,
            },
            "semantic_match": {
                "model_name": result.semantic_match.model_name,
                "similarity_score_pct": result.semantic_match.similarity_score,
                "raw_cosine_similarity": result.semantic_match.raw_cosine_similarity,
                "alignment_label": result.semantic_match.alignment_label,
                "section_similarities_pct": result.semantic_match.section_similarities,
            },
            "skill_gap": {
                "coverage_percentage": result.skill_gap.coverage_percentage,
                "required_coverage_percentage": result.skill_gap.required_coverage_percentage,
                "preferred_coverage_percentage": result.skill_gap.preferred_coverage_percentage,
                "matched_required_skills": result.skill_gap.matched_required_skills,
                "missing_required_skills": result.skill_gap.missing_required_skills,
                "matched_preferred_skills": result.skill_gap.matched_preferred_skills,
                "missing_preferred_skills": result.skill_gap.missing_preferred_skills,
                "additional_skills": result.skill_gap.additional_skills,
            },
            "generated_report_pdf": report_pdf_path.name,
        }
        json_path = SAMPLE_OUTPUT_DIR / f"{output_slug}_output.json"
        json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        summary_records.append(record)
        print(
            f"Analyzed [{label}]: ATS={result.ats_compatibility.ats_score:.1f}%, "
            f"similarity={result.semantic_match.similarity_score:.1f}%, "
            f"req_skill_cov={result.skill_gap.required_coverage_percentage:.1f}%"
        )

    overview_path = SAMPLE_OUTPUT_DIR / "all_demo_results_summary.json"
    overview_path.write_text(json.dumps(summary_records, indent=2), encoding="utf-8")

    # Task 3: Run Model Evaluation & Failure Analysis and export real artifacts
    eval_res = evaluate_model_on_dataset(model=model)
    fail_rep = analyze_failure_cases(eval_res)

    (SAMPLE_OUTPUT_DIR / "model_evaluation_results.csv").write_bytes(generate_model_evaluation_csv(eval_res))
    (SAMPLE_OUTPUT_DIR / "model_evaluation_failure_report.pdf").write_bytes(
        generate_model_evaluation_pdf(eval_res, fail_rep)
    )

    eval_summary = {
        "model_name": eval_res.model_name,
        "total_dataset_size": eval_res.total_dataset_size,
        "validation_size": eval_res.validation_size,
        "test_size": eval_res.test_size,
        "thresholds": {
            "low_to_medium_threshold": eval_res.thresholds.low_to_medium_threshold,
            "medium_to_high_threshold": eval_res.thresholds.medium_to_high_threshold,
            "validation_macro_f1": eval_res.thresholds.validation_macro_f1,
            "validation_class_means": eval_res.thresholds.validation_class_means,
            "calibration_method": eval_res.thresholds.calibration_method,
        },
        "metrics": {
            "accuracy": eval_res.accuracy,
            "macro_precision": eval_res.macro_precision,
            "macro_recall": eval_res.macro_recall,
            "macro_f1": eval_res.macro_f1,
            "weighted_precision": eval_res.weighted_precision,
            "weighted_recall": eval_res.weighted_recall,
            "weighted_f1": eval_res.weighted_f1,
        },
        "labels": eval_res.labels,
        "confusion_matrix": eval_res.confusion_matrix_values,
        "per_class_metrics": eval_res.per_class_metrics,
        "confirmed_failures": [
            {
                "test_case_id": f.test_case_id,
                "category": f.category,
                "failure_type": f.failure_type,
                "expected": f.expected_category,
                "predicted": f.predicted_category,
                "similarity_score": f.actual_similarity_score,
            }
            for f in fail_rep.observed_failures
        ],
    }
    (SAMPLE_OUTPUT_DIR / "model_evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    print(
        f"Model Evaluation: test_size={eval_res.test_size}, accuracy={eval_res.accuracy:.4f}, "
        f"macro_f1={eval_res.macro_f1:.4f}, confirmed_failures={fail_rep.confirmed_failure_count}"
    )


if __name__ == "__main__":
    main()
