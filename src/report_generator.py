"""Downloadable PDF and CSV report generation for candidate evaluation and model evaluation."""

from __future__ import annotations

import csv
from datetime import datetime
from io import BytesIO, StringIO
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.information_extractor import NOT_DETECTED, CandidateInfo
from src.recommendation_engine import RecommendationReport
from src.semantic_matcher import SemanticMatchResult
from src.skill_extractor import SkillGapResult

if TYPE_CHECKING:
    from src.ats_evaluator import ATSCompatibilityResult
    from src.failure_analyzer import FailureAnalysisReport
    from src.model_evaluator import ModelEvaluationResult
    from src.pipeline import RoleRelevanceInsights
    from src.resume_parser import ParsedResume

MIDNIGHT_NAVY = colors.HexColor("#111827")
SLATE_BLUE = colors.HexColor("#24334B")
ELECTRIC_VIOLET = colors.HexColor("#6D28D9")
LIGHT_SURFACE = colors.HexColor("#F3F6FA")
BORDER_GRAY = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#111827")
MUTED_TEXT = colors.HexColor("#4B5563")


def _safe_text(value: str) -> str:
    return escape(value or "").replace("\n", "<br/>")


def _build_pdf_styles():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            textColor=colors.HexColor("#F9FAFB"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            textColor=colors.HexColor("#D1D5DB"),
        ),
        "heading": ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            textColor=MIDNIGHT_NAVY,
            spaceBefore=11,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "BodyTextCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            textColor=TEXT_DARK,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.5,
            textColor=TEXT_DARK,
            leftIndent=12,
            spaceAfter=3.5,
        ),
        "disclaimer": ParagraphStyle(
            "DisclaimerStyle",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11.5,
            textColor=MUTED_TEXT,
        ),
    }


def _banner_block(title: str, subtitle: str, styles_map: dict[str, ParagraphStyle]) -> Table:
    banner_data = [
        [Paragraph(_safe_text(title), styles_map["title"])],
        [Paragraph(_safe_text(subtitle), styles_map["subtitle"])],
    ]
    banner = Table(banner_data, colWidths=[7.2 * inch])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), MIDNIGHT_NAVY),
                ("LINEBELOW", (0, 1), (0, 1), 2.5, ELECTRIC_VIOLET),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 11),
                ("BOTTOMPADDING", (0, 1), (0, 1), 11),
            ]
        )
    )
    return banner


def _styled_table(data: list[list], col_widths: list[float], header_bg=SLATE_BLUE) -> Table:
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#F9FAFB")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("BACKGROUND", (0, 1), (-1, -1), LIGHT_SURFACE),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    candidate_info: CandidateInfo,
    skill_gap: SkillGapResult,
    semantic_match: SemanticMatchResult,
    recommendations: RecommendationReport,
    target_job_title: str = "Target Position",
    ats_compatibility: ATSCompatibilityResult | None = None,
    relevance_insights: RoleRelevanceInsights | None = None,
    parsed_resume: ParsedResume | None = None,
) -> bytes:
    """Build an executive PDF report for an individual candidate resume evaluation."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="ResumeIQ — Candidate Evaluation Report",
    )
    s = _build_pdf_styles()
    elements = []

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    clean_job_title = target_job_title.strip() if target_job_title and target_job_title.strip() else NOT_DETECTED
    elements.append(
        _banner_block(
            "ResumeIQ — AI Resume Analyzer & Job Match Report",
            f"Target Role: {clean_job_title}  |  Generated: {generated_at}  |  Model: {semantic_match.model_name}",
            s,
        )
    )
    elements.append(Spacer(1, 10))

    # 1. Candidate Info & Parsing Summary
    elements.append(Paragraph("1. Candidate Information &amp; Resume Parsing Summary", s["heading"]))
    education_str = "; ".join(candidate_info.education[:4]) if candidate_info.education else NOT_DETECTED
    cert_str = "; ".join(candidate_info.certifications[:4]) if candidate_info.certifications else NOT_DETECTED
    parse_summary = (
        f"{parsed_resume.source_name} ({parsed_resume.word_count} words, {parsed_resume.page_count} page(s))"
        if parsed_resume is not None
        else "Text-based resume input"
    )
    cand_data = [
        ["Field", "Extracted Value"],
        ["Candidate Name", Paragraph(_safe_text(candidate_info.name), s["body"])],
        ["Email Address", Paragraph(_safe_text(candidate_info.email), s["body"])],
        ["Phone Number", Paragraph(_safe_text(candidate_info.phone), s["body"])],
        ["Parsing Summary", Paragraph(_safe_text(parse_summary), s["body"])],
        ["Education", Paragraph(_safe_text(education_str), s["body"])],
        ["Certifications", Paragraph(_safe_text(cert_str), s["body"])],
    ]
    elements.append(_styled_table(cand_data, [1.85 * inch, 5.35 * inch]))

    # 2. Separate Evaluation Indicators (ATS vs Job Match vs Skill Coverage)
    elements.append(Paragraph("2. Separate Evaluation Summary (ATS vs. Job Match)", s["heading"]))
    summary_rows = [
        ["Evaluation Dimension", "Result", "Details"],
    ]
    if ats_compatibility is not None:
        summary_rows.append(
            [
                "ATS Compatibility (Rule-Based)",
                f"{ats_compatibility.ats_score:.1f}%",
                Paragraph(
                    _safe_text(
                        f"{ats_compatibility.compatibility_level} | "
                        f"Sections: {len(ats_compatibility.present_sections)}/{len(ats_compatibility.section_completeness)} | "
                        f"Unique JD keywords: {ats_compatibility.keyword_coverage_pct:.1f}%"
                    ),
                    s["body"],
                ),
            ]
        )
    summary_rows.append(
        [
            "Job Match Semantic Similarity",
            f"{semantic_match.similarity_score:.1f}%",
            Paragraph(
                _safe_text(f"{semantic_match.alignment_label} (raw cosine: {semantic_match.raw_cosine_similarity:.4f})"),
                s["body"],
            ),
        ]
    )
    req_count = len(skill_gap.required_jd_skills) or len(skill_gap.jd_skills)
    req_matched = len(skill_gap.matched_required_skills) if skill_gap.required_jd_skills else len(skill_gap.matched_skills)
    req_cov = skill_gap.required_coverage_percentage if skill_gap.required_jd_skills else skill_gap.coverage_percentage
    summary_rows.append(
        [
            "Required Skill Coverage",
            f"{req_cov:.1f}%",
            Paragraph(_safe_text(f"{req_matched} of {req_count} required JD skills matched"), s["body"]),
        ]
    )
    if skill_gap.preferred_jd_skills:
        summary_rows.append(
            [
                "Preferred Skill Coverage (Optional)",
                f"{skill_gap.preferred_coverage_percentage:.1f}%",
                Paragraph(
                    _safe_text(
                        f"{len(skill_gap.matched_preferred_skills)} of {len(skill_gap.preferred_jd_skills)} preferred skills matched"
                    ),
                    s["body"],
                ),
            ]
        )
    elements.append(_styled_table(summary_rows, [2.15 * inch, 1.05 * inch, 4.0 * inch]))

    # 3. ATS Compatibility Checks (when available)
    if ats_compatibility is not None:
        elements.append(Paragraph("3. ATS Compatibility Checks", s["heading"]))
        ats_rows = [["Check", "Category", "Status", "Score", "Observation"]]
        for chk in ats_compatibility.checks:
            ats_rows.append(
                [
                    Paragraph(_safe_text(chk.name), s["body"]),
                    chk.category,
                    chk.status.upper(),
                    f"{chk.points_earned:.1f}/{chk.max_points:.1f}",
                    Paragraph(_safe_text(chk.detail), s["body"]),
                ]
            )
        elements.append(_styled_table(ats_rows, [1.55 * inch, 0.9 * inch, 0.7 * inch, 0.75 * inch, 3.3 * inch]))

    # 4. Required, Preferred & Missing Skills
    sec_num = 4 if ats_compatibility is not None else 3
    elements.append(Paragraph(f"{sec_num}. Required, Preferred &amp; Additional Skills", s["heading"]))
    matched_req = skill_gap.matched_required_skills if skill_gap.required_jd_skills else skill_gap.matched_skills
    missing_req = skill_gap.missing_required_skills if skill_gap.required_jd_skills else skill_gap.missing_skills

    elements.append(
        Paragraph(
            f"<b>Matched Required Skills ({len(matched_req)}):</b> {_safe_text(', '.join(matched_req) or 'None detected')}",
            s["body"],
        )
    )
    elements.append(Spacer(1, 3))
    elements.append(
        Paragraph(
            f"<b>Missing Required Skills ({len(missing_req)}):</b> {_safe_text(', '.join(missing_req) or 'None detected')}",
            s["body"],
        )
    )
    if skill_gap.preferred_jd_skills:
        elements.append(Spacer(1, 3))
        elements.append(
            Paragraph(
                f"<b>Matched Preferred Skills ({len(skill_gap.matched_preferred_skills)}):</b> "
                f"{_safe_text(', '.join(skill_gap.matched_preferred_skills) or 'None detected')}",
                s["body"],
            )
        )
        elements.append(Spacer(1, 3))
        elements.append(
            Paragraph(
                f"<b>Missing Preferred Skills (Optional, {len(skill_gap.missing_preferred_skills)}):</b> "
                f"{_safe_text(', '.join(skill_gap.missing_preferred_skills) or 'None detected')}",
                s["body"],
            )
        )
    elements.append(Spacer(1, 3))
    elements.append(
        Paragraph(
            f"<b>Additional Resume Skills ({len(skill_gap.additional_skills)}):</b> "
            f"{_safe_text(', '.join(skill_gap.additional_skills) or 'None detected')}",
            s["body"],
        )
    )

    # 5. Experience & Project Relevance Insights
    sec_num += 1
    if relevance_insights is not None:
        elements.append(Paragraph(f"{sec_num}. Experience, Projects &amp; Education Relevance", s["heading"]))
        elements.append(Paragraph(f"&bull; <b>Experience:</b> {_safe_text(relevance_insights.experience_summary)}", s["bullet"]))
        elements.append(Paragraph(f"&bull; <b>Projects:</b> {_safe_text(relevance_insights.projects_summary)}", s["bullet"]))
        elements.append(Paragraph(f"&bull; <b>Education:</b> {_safe_text(relevance_insights.education_summary)}", s["bullet"]))
        sec_num += 1

    # 6. Personalized Recommendations
    elements.append(Paragraph(f"{sec_num}. Personalized Recommendations", s["heading"]))
    for group_title, items in recommendations.all_recommendations():
        if not items:
            continue
        elements.append(Paragraph(f"<b>{_safe_text(group_title)}</b>", s["body"]))
        for item in items:
            elements.append(Paragraph(f"&bull; {_safe_text(item)}", s["bullet"]))
        elements.append(Spacer(1, 2))

    # Disclaimers
    elements.append(Spacer(1, 8))
    disclaimers = [semantic_match.disclaimer]
    if ats_compatibility is not None:
        disclaimers.append(ats_compatibility.disclaimer)
    disc_table = Table(
        [[Paragraph(_safe_text("\n\n".join(disclaimers)), s["disclaimer"])]],
        colWidths=[7.2 * inch],
    )
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_SURFACE),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(disc_table)

    doc.build(elements)
    return buffer.getvalue()


def generate_model_evaluation_csv(eval_result: ModelEvaluationResult) -> bytes:
    """Export per-case model evaluation predictions and metrics as UTF-8 CSV bytes."""
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Test Case ID",
            "Split",
            "Category",
            "Expected Label",
            "Predicted Label",
            "Correct",
            "Similarity Score (%)",
            "Raw Cosine Similarity",
            "Skill Coverage (%)",
            "Synthetic Example",
            "Expected Reason",
        ]
    )
    for case in eval_result.case_results:
        writer.writerow(
            [
                case.test_case_id,
                case.split,
                case.category,
                case.expected_label,
                case.predicted_label,
                "Yes" if case.is_correct else "No",
                f"{case.similarity_score:.1f}",
                f"{case.raw_cosine_similarity:.4f}",
                f"{case.skill_coverage_pct:.1f}",
                "Yes" if case.is_synthetic else "No",
                case.expected_reason,
            ]
        )
    return output.getvalue().encode("utf-8")


def generate_model_evaluation_pdf(
    eval_result: ModelEvaluationResult,
    failure_report: FailureAnalysisReport,
) -> bytes:
    """Generate a standalone PDF report for Task 3 Model Evaluation & Failure Analysis."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="ResumeIQ — Model Evaluation & Failure Analysis Report",
    )
    s = _build_pdf_styles()
    elements = []

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    elements.append(
        _banner_block(
            "ResumeIQ — Semantic Model Evaluation & Failure Analysis",
            f"Model: {eval_result.model_name}  |  Test Cases: {eval_result.test_size} (Validation: {eval_result.validation_size})  |  Generated: {generated_at}",
            s,
        )
    )
    elements.append(Spacer(1, 10))

    # 1. Dataset & Methodology
    elements.append(Paragraph("1. Dataset Description &amp; Threshold Calibration", s["heading"]))
    elements.append(
        Paragraph(
            f"<b>Dataset Composition:</b> {eval_result.total_dataset_size} labelled synthetic resume-job pairs "
            f"({eval_result.validation_size} validation pairs for threshold calibration; {eval_result.test_size} held-out test pairs across "
            "strong matches, partial matches, unrelated roles, synonyms, keyword overlap without experience, short resumes, and cross-domain pairs).",
            s["body"],
        )
    )
    elements.append(Spacer(1, 4))
    elements.append(
        Paragraph(
            f"<b>Classification Thresholds:</b> LOW MATCH &lt; {eval_result.thresholds.low_to_medium_threshold:.1f}% | "
            f"MEDIUM MATCH {eval_result.thresholds.low_to_medium_threshold:.1f}%–{eval_result.thresholds.medium_to_high_threshold:.1f}% | "
            f"HIGH MATCH &ge; {eval_result.thresholds.medium_to_high_threshold:.1f}%.<br/>"
            f"<b>Calibration Method:</b> {_safe_text(eval_result.thresholds.calibration_method)}",
            s["body"],
        )
    )

    # 2. Aggregate Evaluation Metrics
    elements.append(Paragraph("2. Held-Out Test Evaluation Metrics", s["heading"]))
    metric_rows = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Accuracy",
            f"{eval_result.accuracy * 100:.1f}%",
            "Macro F1-Score",
            f"{eval_result.macro_f1:.4f}",
        ],
        [
            "Macro Precision",
            f"{eval_result.macro_precision:.4f}",
            "Weighted F1-Score",
            f"{eval_result.weighted_f1:.4f}",
        ],
        [
            "Macro Recall",
            f"{eval_result.macro_recall:.4f}",
            "Confirmed Failures",
            f"{failure_report.confirmed_failure_count} / {eval_result.test_size}",
        ],
    ]
    elements.append(_styled_table(metric_rows, [1.8 * inch, 1.8 * inch, 1.8 * inch, 1.8 * inch]))

    # 3. Per-Class Metrics & Confusion Matrix
    elements.append(Paragraph("3. Per-Class Performance &amp; Confusion Matrix", s["heading"]))
    per_class_rows = [["Class Label", "Precision", "Recall", "F1-Score", "Support"]]
    for label in eval_result.labels:
        m = eval_result.per_class_metrics[label]
        per_class_rows.append(
            [label, f"{m['precision']:.4f}", f"{m['recall']:.4f}", f"{m['f1']:.4f}", str(int(m["support"]))]
        )
    elements.append(_styled_table(per_class_rows, [2.0 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))
    elements.append(Spacer(1, 8))

    cm_rows = [["Actual \\ Predicted"] + eval_result.labels]
    for idx, actual_lbl in enumerate(eval_result.labels):
        cm_rows.append([actual_lbl] + [str(v) for v in eval_result.confusion_matrix_values[idx]])
    elements.append(_styled_table(cm_rows, [1.8 * inch, 1.8 * inch, 1.8 * inch, 1.8 * inch]))

    # 4. Failure Case Analysis
    elements.append(Paragraph("4. Failure Case Analysis (Observed &amp; Investigated Scenarios)", s["heading"]))
    items_to_show = failure_report.observed_failures or failure_report.investigated_scenarios
    if not items_to_show:
        elements.append(Paragraph("No misclassified test cases were observed on the current dataset.", s["body"]))
    else:
        for fc in items_to_show[:8]:
            elements.append(
                Paragraph(
                    f"<b>[{_safe_text(fc.test_case_id)}] {_safe_text(fc.failure_type)} ({_safe_text(fc.status)})</b> — "
                    f"Expected: {_safe_text(fc.expected_category)} | Predicted: {_safe_text(fc.predicted_category)} "
                    f"({fc.actual_similarity_score:.1f}%)",
                    s["body"],
                )
            )
            elements.append(Paragraph(f"&bull; <b>Mismatch:</b> {_safe_text(fc.reason_for_mismatch)}", s["bullet"]))
            elements.append(Paragraph(f"&bull; <b>Why Model Struggled:</b> {_safe_text(fc.why_model_struggled)}", s["bullet"]))
            elements.append(Paragraph(f"&bull; <b>Possible Improvement:</b> {_safe_text(fc.possible_improvement)}", s["bullet"]))
            elements.append(Spacer(1, 3))

    # 5. Model Limitations
    elements.append(Paragraph("5. Documented Model Limitations", s["heading"]))
    for lim in failure_report.model_limitations:
        elements.append(Paragraph(f"&bull; {_safe_text(lim)}", s["bullet"]))

    elements.append(Spacer(1, 8))
    disc = Table([[Paragraph(_safe_text(eval_result.limitation_note), s["disclaimer"])]], colWidths=[7.2 * inch])
    disc.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_SURFACE),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(disc)

    doc.build(elements)
    return buffer.getvalue()
