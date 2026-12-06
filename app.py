"""ResumeIQ — AI-Powered ATS-Friendly Resume Evaluation & Job Matching Platform."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.failure_analyzer import FailureAnalysisReport, analyze_failure_cases
from src.information_extractor import NOT_DETECTED
from src.model_evaluator import (
    RELEVANCE_LABELS,
    ModelEvaluationResult,
    evaluate_model_on_dataset,
)
from src.pipeline import AnalysisResult, analyze_resume_against_jd
from src.report_generator import (
    generate_model_evaluation_csv,
    generate_model_evaluation_pdf,
)
from src.resume_parser import ParsedResume, ResumeParseError, extract_text_from_pdf
from src.semantic_matcher import MODEL_NAME, SemanticModelError, load_embedding_model
from src.skill_extractor import SKILL_TO_CATEGORY

APP_ROOT = Path(__file__).resolve().parent
SAMPLE_JD_DIR = APP_ROOT / "sample_data" / "sample_job_descriptions"
SAMPLE_RESUME_DIR = APP_ROOT / "sample_data" / "sample_resumes"
CSS_PATH = APP_ROOT / "assets" / "styles.css"

NAV_PAGES = [
    "Overview",
    "Resume Analysis",
    "ATS Evaluation",
    "Job Matching",
    "Model Evaluation",
    "Failure Analysis",
    "Recommendations",
    "Reports",
]

SAMPLE_JD_OPTIONS = {
    "Custom Job Description (Type or Paste Below)": "",
    "Python Developer (Demonstration)": "python_developer.txt",
    "Machine Learning Engineer (Demonstration)": "machine_learning_engineer.txt",
    "Frontend Developer (Demonstration)": "frontend_developer.txt",
}

SAMPLE_RESUME_OPTIONS = {
    "Upload Your Own PDF Resume": "",
    "Alex Rivera — Python Developer (Demo PDF)": "alex_rivera_python_dev.pdf",
    "Priya Nair — ML Engineer (Demo PDF)": "priya_nair_ml_engineer.pdf",
    "Jordan Lee — Frontend Developer (Demo PDF)": "jordan_lee_frontend_dev.pdf",
}

ICONS: dict[str, str] = {
    "logo": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F9FAFB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><path d="M9 15l2 2 4-4"/></svg>',
    "shield": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#22D3EE" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "sparkles": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 4.6L18.5 9.5l-4.6 1.9L12 16l-1.9-4.6L5.5 9.5l4.6-1.9L12 3z"/></svg>',
    "target": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#34D399" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "check": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#34D399" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "alert": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#FBBF24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    "error": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#F87171" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
    "info": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#22D3EE" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "bulb": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>',
    "file": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#22D3EE" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>',
}

PLOTLY_CONFIG = {"displayModeBar": False}


st.set_page_config(
    page_title="ResumeIQ | Enterprise AI Resume & ATS Platform",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading local Sentence Transformer model (all-MiniLM-L6-v2)...")
def get_cached_model():
    return load_embedding_model(MODEL_NAME)


def _read_sample_jd(filename: str) -> str:
    if not filename:
        return ""
    path = SAMPLE_JD_DIR / filename
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _init_session_state() -> None:
    defaults = {
        "nav_page": "Overview",
        "analysis_result": None,
        "parsed_preview": None,
        "active_pdf_bytes": None,
        "active_pdf_name": "",
        "resume_source_choice": "Upload Your Own PDF Resume",
        "jd_preset_selector": "Python Developer (Demonstration)",
        "jd_text_value": _read_sample_jd("python_developer.txt"),
        "target_job_title_value": "",
        "activity_history": [],
        "eval_result": None,
        "failure_report": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _navigate_to(page: str) -> None:
    st.session_state["nav_page"] = page


def _page_header(title: str, subtitle: str, badge_text: str = "all-MiniLM-L6-v2 • Local NLP") -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <span class="header-badge">{ICONS["sparkles"]} {html.escape(badge_text)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pills(skills: list[str], css_class: str, empty_message: str) -> str:
    if not skills:
        return f"<p style='color:#9CA3AF;font-size:0.81rem;margin:0.15rem 0;'>{html.escape(empty_message)}</p>"
    badges = "".join(
        f"<span class='skill-pill {css_class}'>{html.escape(skill)}</span>" for skill in skills
    )
    return f"<div class='pill-wrap'>{badges}</div>"


def _badge_for_value(value: str) -> str:
    if not value or value == NOT_DETECTED:
        return f"<span class='badge badge-amber'>{NOT_DETECTED}</span>"
    return html.escape(value)


def _kpi_card(label: str, value: str, subtext: str, progress_pct: float, fill_class: str, icon_key: str) -> str:
    clamped = max(0.0, min(100.0, progress_pct))
    return f"""
    <div class="kpi-card">
        <div class="kpi-top">
            <span class="kpi-label">{html.escape(label)}</span>
            {ICONS[icon_key]}
        </div>
        <div class="kpi-value">{html.escape(value)}</div>
        <div class="kpi-sub">{html.escape(subtext)}</div>
        <div class="progress-track">
            <div class="progress-fill {fill_class}" style="width:{clamped:.1f}%;"></div>
        </div>
    </div>
    """


def _ensure_evaluation_loaded() -> tuple[ModelEvaluationResult, FailureAnalysisReport]:
    if st.session_state["eval_result"] is None or st.session_state["failure_report"] is None:
        with st.spinner("Running all-MiniLM-L6-v2 evaluation across validation and held-out test pairs..."):
            model = get_cached_model()
            eval_res = evaluate_model_on_dataset(model=model)
            fail_rep = analyze_failure_cases(eval_res)
            st.session_state["eval_result"] = eval_res
            st.session_state["failure_report"] = fail_rep
    return st.session_state["eval_result"], st.session_state["failure_report"]


def _build_gauge_chart(score: float, title: str, bar_color: str = "#22D3EE") -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 34, "color": "#F9FAFB", "family": "Inter, sans-serif"}},
            title={"text": title, "font": {"size": 14, "color": "#F9FAFB", "family": "Inter, sans-serif"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#4B5563", "tickfont": {"color": "#9CA3AF", "size": 11}},
                "bar": {"color": bar_color, "thickness": 0.7},
                "bgcolor": "#111827",
                "borderwidth": 1,
                "bordercolor": "rgba(156,163,175,0.22)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(248, 113, 113, 0.14)"},
                    {"range": [40, 65], "color": "rgba(251, 191, 36, 0.14)"},
                    {"range": [65, 100], "color": "rgba(52, 211, 153, 0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=255,
        margin=dict(l=20, r=20, t=44, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#F9FAFB"},
    )
    return fig


def _build_skill_category_chart(result: AnalysisResult) -> go.Figure:
    categories = list(result.skill_gap.jd_skills_by_category.keys())
    if not categories:
        fig = go.Figure()
        fig.add_annotation(text="No JD skills detected for category chart.", showarrow=False, font={"size": 13, "color": "#9CA3AF"})
        fig.update_layout(height=255, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    rows = [
        {
            "Category": cat,
            "Matched": len(result.skill_gap.matched_by_category.get(cat, [])),
            "Missing": len(result.skill_gap.missing_by_category.get(cat, [])),
        }
        for cat in categories
    ]
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=df["Category"], x=df["Matched"], name="Matched", orientation="h", marker_color="#34D399"))
    fig.add_trace(go.Bar(y=df["Category"], x=df["Missing"], name="Missing", orientation="h", marker_color="#F87171"))
    fig.update_layout(
        title={"text": "JD Skill Coverage by Category", "font": {"size": 14, "color": "#F9FAFB"}},
        barmode="stack",
        height=255,
        margin=dict(l=12, r=12, t=44, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.45)",
        font={"family": "Inter, sans-serif", "color": "#F9FAFB"},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font={"size": 11}),
        xaxis=dict(title="Skills", dtick=1, gridcolor="rgba(156,163,175,0.14)", tickfont={"color": "#9CA3AF"}),
        yaxis=dict(autorange="reversed", tickfont={"color": "#F9FAFB", "size": 11}),
    )
    return fig


def _build_section_similarity_chart(section_similarities: dict[str, float]) -> go.Figure:
    df = pd.DataFrame(
        [{"Section": sec, "Similarity": val} for sec, val in section_similarities.items()]
    ).sort_values("Similarity", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["Similarity"],
            y=df["Section"],
            orientation="h",
            marker_color="#22D3EE",
            text=[f"{v:.1f}%" for v in df["Similarity"]],
            textposition="outside",
            textfont={"color": "#F9FAFB", "size": 11},
        )
    )
    fig.update_layout(
        title={"text": "Resume Section Semantic Similarity vs. JD", "font": {"size": 14, "color": "#F9FAFB"}},
        height=235,
        margin=dict(l=12, r=40, t=42, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.45)",
        font={"family": "Inter, sans-serif", "color": "#F9FAFB"},
        xaxis=dict(range=[0, 108], title="Cosine Similarity (%)", gridcolor="rgba(156,163,175,0.14)", tickfont={"color": "#9CA3AF"}),
        yaxis=dict(tickfont={"color": "#F9FAFB", "size": 11}),
    )
    return fig


def _build_confusion_matrix_chart(eval_res: ModelEvaluationResult) -> go.Figure:
    z = eval_res.confusion_matrix_values
    labels = eval_res.labels
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=[[str(val) for val in row] for row in z],
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#F9FAFB"},
            colorscale=[[0.0, "#1E293B"], [0.5, "#6D28D9"], [1.0, "#22D3EE"]],
            showscale=False,
        )
    )
    fig.update_layout(
        title={"text": "Held-Out Test Confusion Matrix", "font": {"size": 14, "color": "#F9FAFB"}},
        height=290,
        margin=dict(l=16, r=16, t=44, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Predicted Label", tickfont={"color": "#F9FAFB", "size": 11}, title_font={"color": "#9CA3AF"}),
        yaxis=dict(title="Expected Label", autorange="reversed", tickfont={"color": "#F9FAFB", "size": 11}, title_font={"color": "#9CA3AF"}),
    )
    return fig


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-logo">{ICONS["logo"]}</div>
                <div>
                    <div class="sidebar-title">ResumeIQ</div>
                    <div class="sidebar-sub">Enterprise ATS &amp; NLP Suite</div>
                </div>
            </div>
            <div class="sidebar-section-label">Workspace Navigation</div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        parsed: ParsedResume | None = st.session_state["parsed_preview"]
        result: AnalysisResult | None = st.session_state["analysis_result"]
        resume_status = f"Ready: {parsed.source_name}" if parsed else "No resume loaded"
        analysis_status = f"{result.target_job_title} ({result.semantic_match.similarity_score:.1f}%)" if result else "Not analyzed yet"

        st.markdown(
            f"""
            <div class="sidebar-status-box">
                <div style="font-weight:600;color:#22D3EE;margin-bottom:0.35rem;">System Status</div>
                <div style="margin-bottom:0.25rem;"><b>Model:</b> {MODEL_NAME} (Local)</div>
                <div style="margin-bottom:0.25rem;"><b>Resume:</b> {html.escape(resume_status)}</div>
                <div><b>Latest Match:</b> {html.escape(analysis_status)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected_page


def _render_overview_page() -> None:
    _page_header(
        "Enterprise Resume & Model Intelligence Overview",
        "Separate, transparent evaluation across ATS compatibility, semantic job matching, and benchmarked model reliability.",
    )

    result: AnalysisResult | None = st.session_state["analysis_result"]
    parsed: ParsedResume | None = st.session_state["parsed_preview"]

    # Three Separate Pillars Banner
    p1, p2, p3 = st.columns(3, gap="medium")
    with p1:
        st.markdown(
            f"""
            <div class="enterprise-card">
                <div class="card-header">
                    <span class="card-title">{ICONS["shield"]} A. ATS Compatibility</span>
                    <span class="badge badge-mint">Rule-Based</span>
                </div>
                <p style="font-size:0.82rem;color:#D1D5DB;margin:0;">
                    Evaluates contact info, standard section headings, text readability, and non-stuffed keyword alignment.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            f"""
            <div class="enterprise-card">
                <div class="card-header">
                    <span class="card-title">{ICONS["sparkles"]} B. Intelligent Job Matching</span>
                    <span class="badge badge-cyan">all-MiniLM-L6-v2</span>
                </div>
                <p style="font-size:0.82rem;color:#D1D5DB;margin:0;">
                    Computes cosine similarity, separates required vs. preferred skills, and scores section relevance.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            f"""
            <div class="enterprise-card">
                <div class="card-header">
                    <span class="card-title">{ICONS["target"]} C. Model Evaluation &amp; Failures</span>
                    <span class="badge badge-violet">Benchmark</span>
                </div>
                <p style="font-size:0.82rem;color:#D1D5DB;margin:0;">
                    Audits precision, recall, Macro F1, confusion matrix, and real failure cases on labelled pairs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Status + Separate KPIs (never combined into one score)
    if result is not None and result.ats_compatibility is not None:
        ats = result.ats_compatibility
        req_cov = result.skill_gap.required_coverage_percentage if result.skill_gap.required_jd_skills else result.skill_gap.coverage_percentage
        req_matched = len(result.skill_gap.matched_required_skills) if result.skill_gap.required_jd_skills else len(result.skill_gap.matched_skills)
        req_total = len(result.skill_gap.required_jd_skills) or len(result.skill_gap.jd_skills)

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            st.markdown(
                _kpi_card("ATS Compatibility", f"{ats.ats_score:.1f}%", ats.compatibility_level, ats.ats_score, "fill-mint", "shield"),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                _kpi_card(
                    "Job Match Similarity",
                    f"{result.semantic_match.similarity_score:.1f}%",
                    result.semantic_match.alignment_label,
                    result.semantic_match.similarity_score,
                    "fill-cyan",
                    "sparkles",
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                _kpi_card(
                    "Required Skill Coverage",
                    f"{req_cov:.1f}%",
                    f"{req_matched} of {req_total} required skills",
                    req_cov,
                    "fill-violet",
                    "target",
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                _kpi_card(
                    "Unique JD Keywords",
                    f"{ats.keyword_coverage_pct:.1f}%",
                    f"{len(ats.jd_keywords_matched)} matched keywords",
                    ats.keyword_coverage_pct,
                    "fill-cyan",
                    "file",
                ),
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="disclaimer-box">
                {ICONS["info"]}
                <span>ATS Compatibility, Semantic Job Match, and Model Evaluation are reported as independent indicators — never blended into a single opaque score, and never representing an official commercial ATS score or hiring probability.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.plotly_chart(_build_gauge_chart(ats.ats_score, "ATS Compatibility (Rule-Based)", "#34D399"), width="stretch", config=PLOTLY_CONFIG)
        with c2:
            with st.container(border=True):
                st.plotly_chart(_build_gauge_chart(result.semantic_match.similarity_score, "Semantic Job Match (all-MiniLM-L6-v2)", "#22D3EE"), width="stretch", config=PLOTLY_CONFIG)
    else:
        upload_text = f"Loaded `{parsed.source_name}` ({parsed.word_count} words) — ready for analysis." if parsed else "No resume uploaded yet. Open **Resume Analysis** to upload a PDF or select a demonstration candidate."
        st.info(upload_text)

    # Quick Navigation & Recent Activity
    nav_col, act_col = st.columns([1, 1.35], gap="medium")
    with nav_col:
        with st.container(border=True):
            st.markdown(f"<div class='card-title' style='margin-bottom:0.65rem;'>{ICONS['sparkles']} Quick Navigation</div>", unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                st.button("Resume Analysis", type="primary", width="stretch", on_click=_navigate_to, args=("Resume Analysis",))
                st.button("ATS Evaluation", width="stretch", on_click=_navigate_to, args=("ATS Evaluation",))
                st.button("Model Evaluation", width="stretch", on_click=_navigate_to, args=("Model Evaluation",))
            with b2:
                st.button("Job Matching", width="stretch", on_click=_navigate_to, args=("Job Matching",))
                st.button("Failure Analysis", width="stretch", on_click=_navigate_to, args=("Failure Analysis",))
                st.button("Reports", width="stretch", on_click=_navigate_to, args=("Reports",))

    with act_col:
        with st.container(border=True):
            st.markdown(f"<div class='card-title' style='margin-bottom:0.55rem;'>{ICONS['file']} Recent Analysis Activity</div>", unsafe_allow_html=True)
            history = st.session_state["activity_history"]
            if history:
                st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
            else:
                st.caption("Run an analysis in Resume Analysis to record session activity.")


def _render_resume_analysis_page() -> None:
    _page_header(
        "Resume Upload & Job Screening Workspace",
        "Upload a text-based PDF resume or choose a demonstration candidate, then run ATS + semantic matching analysis.",
    )

    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown(f"<div class='card-header'><span class='card-title'>{ICONS['file']} 1. Candidate Resume (PDF)</span><span class='badge badge-violet'>PyMuPDF</span></div>", unsafe_allow_html=True)
            demo_choice = st.selectbox(
                "Resume Source",
                options=list(SAMPLE_RESUME_OPTIONS.keys()),
                key="resume_source_choice",
                help="Upload your own PDF resume or select a labeled fictional demonstration PDF.",
            )

            active_pdf_bytes: bytes | None = None
            active_pdf_name: str = ""

            if demo_choice == "Upload Your Own PDF Resume":
                uploaded_file = st.file_uploader(
                    "Drag and drop candidate resume (.pdf)",
                    type=["pdf"],
                    help="Text-based PDF files up to 15 MB.",
                )
                if uploaded_file is not None:
                    active_pdf_bytes = uploaded_file.getvalue()
                    active_pdf_name = uploaded_file.name
                elif st.session_state["active_pdf_bytes"] is not None and st.session_state["active_pdf_name"] not in SAMPLE_RESUME_OPTIONS.values():
                    active_pdf_bytes = st.session_state["active_pdf_bytes"]
                    active_pdf_name = st.session_state["active_pdf_name"]
            else:
                demo_filename = SAMPLE_RESUME_OPTIONS[demo_choice]
                demo_path = SAMPLE_RESUME_DIR / demo_filename
                if demo_path.exists():
                    active_pdf_bytes = demo_path.read_bytes()
                    active_pdf_name = demo_filename
                    st.caption(f"Demonstration file selected (fictional sample): `{demo_filename}`")
                else:
                    st.warning(f"Demonstration PDF `{demo_filename}` not found.")

            if active_pdf_bytes is not None:
                try:
                    parsed = extract_text_from_pdf(active_pdf_bytes)
                    parsed.source_name = active_pdf_name or parsed.source_name
                    st.session_state["active_pdf_bytes"] = active_pdf_bytes
                    st.session_state["active_pdf_name"] = parsed.source_name
                    st.session_state["parsed_preview"] = parsed

                    st.markdown(
                        f"""
                        <div class="enterprise-card" style="border-color:rgba(52,211,153,0.35);margin-top:0.5rem;">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <span style="font-size:0.84rem;font-weight:600;color:#F9FAFB;">{html.escape(parsed.source_name)}</span>
                                <span class="badge badge-mint">Ready</span>
                            </div>
                            <div style="font-size:0.76rem;color:#9CA3AF;margin-top:0.2rem;">
                                {parsed.word_count} words &bull; {parsed.page_count} page(s) extracted
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    for warn in parsed.warnings:
                        st.warning(warn)
                    with st.expander("View Extracted Resume Text (Optional)"):
                        st.text_area("Extracted Text", value=parsed.cleaned_text, height=200, disabled=True, label_visibility="collapsed")
                except ResumeParseError as exc:
                    st.error(str(exc))
                    st.session_state["active_pdf_bytes"] = None
                    st.session_state["parsed_preview"] = None
                except Exception as exc:
                    st.error(f"Unexpected error reading PDF: {exc}")
                    st.session_state["active_pdf_bytes"] = None
                    st.session_state["parsed_preview"] = None
            else:
                st.session_state["active_pdf_bytes"] = None
                st.session_state["parsed_preview"] = None

    with col_right:
        with st.container(border=True):
            st.markdown(f"<div class='card-header'><span class='card-title'>{ICONS['target']} 2. Target Job Description</span><span class='badge badge-cyan'>Role Criteria</span></div>", unsafe_allow_html=True)

            def _on_jd_preset_change() -> None:
                preset_key = st.session_state["jd_preset_selector"]
                filename = SAMPLE_JD_OPTIONS.get(preset_key, "")
                st.session_state["jd_text_value"] = _read_sample_jd(filename) if filename else ""

            c_jd1, c_jd2 = st.columns([1.25, 1], gap="small")
            with c_jd1:
                st.selectbox(
                    "Sample Job Role",
                    options=list(SAMPLE_JD_OPTIONS.keys()),
                    key="jd_preset_selector",
                    on_change=_on_jd_preset_change,
                )
            with c_jd2:
                target_job_title = st.text_input(
                    "Target Job Title (Optional)",
                    key="target_job_title_value",
                    placeholder="Auto-detected if blank",
                )

            jd_text = st.text_area(
                "Target Job Description",
                key="jd_text_value",
                height=230,
                placeholder="Paste the target job description here...",
            )

    if st.button("Analyze Resume", type="primary", width="stretch"):
        pdf_bytes = st.session_state["active_pdf_bytes"]
        if pdf_bytes is None:
            st.error("Please upload a valid, non-empty PDF resume (or select a demonstration resume) before analyzing.")
        elif not jd_text or not jd_text.strip():
            st.error("Please enter a target job description before analyzing.")
        else:
            try:
                with st.spinner("Running ATS compatibility checks and semantic matching..."):
                    model = get_cached_model()
                    res = analyze_resume_against_jd(
                        pdf_input=pdf_bytes,
                        jd_text=jd_text,
                        target_job_title=target_job_title,
                        model=model,
                    )
                    st.session_state["analysis_result"] = res
                    st.session_state["activity_history"].insert(
                        0,
                        {
                            "Time": datetime.now().strftime("%H:%M:%S"),
                            "Candidate": res.candidate_info.name,
                            "Target Role": res.target_job_title,
                            "ATS Score": f"{res.ats_compatibility.ats_score:.1f}%" if res.ats_compatibility else "N/A",
                            "Job Match": f"{res.semantic_match.similarity_score:.1f}%",
                        },
                    )
                    st.session_state["activity_history"] = st.session_state["activity_history"][:8]
                    st.success(f"Analysis completed for **{res.target_job_title}**. Use the sidebar to inspect ATS Evaluation, Job Matching, Recommendations, and Reports.")
            except (ResumeParseError, SemanticModelError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected analysis error: {exc}")

    # Display Candidate Profile when available
    result: AnalysisResult | None = st.session_state["analysis_result"]
    if result is not None:
        st.subheader(f"Analysis Results — {result.target_job_title}")
        info = result.candidate_info
        st.markdown(
            f"""
            <div class="kv-grid">
                <div class="kv-box"><div class="kv-label">Candidate Name</div><div class="kv-val">{_badge_for_value(info.name)}</div></div>
                <div class="kv-box"><div class="kv-label">Email Address</div><div class="kv-val">{_badge_for_value(info.email)}</div></div>
                <div class="kv-box"><div class="kv-label">Phone Number</div><div class="kv-val">{_badge_for_value(info.phone)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        def _profile_card(title: str, items: list[str], limit: int = 10) -> str:
            if items:
                body = "<ul class='list-clean'>" + "".join(f"<li>{html.escape(x)}</li>" for x in items[:limit]) + "</ul>"
            else:
                body = f"<span class='badge badge-amber'>{NOT_DETECTED}</span>"
            return (
                f"<div class='enterprise-card'>"
                f"<div class='card-header'><span class='card-title'>{html.escape(title)}</span>"
                f"<span class='badge badge-cyan'>{len(items)}</span></div>{body}</div>"
            )

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown(_profile_card("Education", info.education), unsafe_allow_html=True)
            st.markdown(_profile_card("Certifications", info.certifications), unsafe_allow_html=True)
            st.markdown(
                f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>Technical Skills</span>"
                f"<span class='badge badge-mint'>{len(info.technical_skills)}</span></div>"
                f"{_render_pills(info.technical_skills, 'pill-matched', NOT_DETECTED)}</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(_profile_card("Work Experience", info.experience), unsafe_allow_html=True)
            st.markdown(_profile_card("Projects", info.projects), unsafe_allow_html=True)
            st.markdown(
                f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>Soft Skills</span>"
                f"<span class='badge badge-violet'>{len(info.soft_skills)}</span></div>"
                f"{_render_pills(info.soft_skills, 'pill-additional', NOT_DETECTED)}</div>",
                unsafe_allow_html=True,
            )


def _render_ats_page() -> None:
    _page_header(
        "ATS Compatibility Analysis",
        "Transparent rule-based assessment of resume readability, structure, contact completeness, and unique keyword coverage.",
        badge_text="Rule-Based ATS Readiness",
    )
    result: AnalysisResult | None = st.session_state["analysis_result"]
    if result is None or result.ats_compatibility is None:
        st.info("Run a resume analysis in **Resume Analysis** first to inspect ATS compatibility checks.")
        return

    ats = result.ats_compatibility
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        fill = "fill-mint" if ats.ats_score >= 80 else ("fill-amber" if ats.ats_score >= 60 else "fill-red")
        st.markdown(_kpi_card("ATS Compatibility", f"{ats.ats_score:.1f}%", ats.compatibility_level, ats.ats_score, fill, "shield"), unsafe_allow_html=True)
    with k2:
        sec_pct = (len(ats.present_sections) / max(1, len(ats.section_completeness))) * 100.0
        st.markdown(_kpi_card("Section Completeness", f"{len(ats.present_sections)}/{len(ats.section_completeness)}", "Standard resume elements", sec_pct, "fill-cyan", "check"), unsafe_allow_html=True)
    with k3:
        contact_ok = sum(1 for v in ats.contact_checks.values() if v)
        st.markdown(_kpi_card("Contact Info", f"{contact_ok}/3", "Name, Email, Phone", (contact_ok / 3.0) * 100.0, "fill-mint" if contact_ok == 3 else "fill-amber", "info"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_card("Unique Keyword Match", f"{ats.keyword_coverage_pct:.1f}%", f"{len(ats.jd_keywords_matched)} matched terms", ats.keyword_coverage_pct, "fill-violet", "target"), unsafe_allow_html=True)

    st.markdown(f"<div class='disclaimer-box'>{ICONS['info']}<span>{html.escape(ats.disclaimer)}</span></div>", unsafe_allow_html=True)

    c_checks, c_sections = st.columns([1.4, 1], gap="medium")
    with c_checks:
        with st.container(border=True):
            st.markdown(f"<div class='card-title' style='margin-bottom:0.55rem;'>{ICONS['shield']} Parsing &amp; Rule-Based Scoring Breakdown</div>", unsafe_allow_html=True)
            check_rows = [
                {
                    "Check": c.name,
                    "Category": c.category,
                    "Status": c.status.upper(),
                    "Score": f"{c.points_earned:.1f} / {c.max_points:.1f}",
                    "Observation": c.detail,
                }
                for c in ats.checks
            ]
            st.dataframe(pd.DataFrame(check_rows), width="stretch", hide_index=True)

        if ats.readability_warnings:
            for warn in ats.readability_warnings:
                st.warning(warn)

    with c_sections:
        with st.container(border=True):
            st.markdown(f"<div class='card-title' style='margin-bottom:0.55rem;'>{ICONS['check']} Structure &amp; Section Completeness</div>", unsafe_allow_html=True)
            for sec_name, present in ats.section_completeness.items():
                badge_cls = "badge-mint" if present else "badge-amber"
                status_txt = "Detected" if present else "Missing"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center;padding:0.28rem 0;border-bottom:1px solid rgba(156,163,175,0.12);'>"
                    f"<span style='font-size:0.83rem;color:#F9FAFB;'>{html.escape(sec_name)}</span>"
                    f"<span class='badge {badge_cls}'>{status_txt}</span></div>",
                    unsafe_allow_html=True,
                )

    kw1, kw2 = st.columns(2, gap="medium")
    with kw1:
        st.markdown(
            f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['check']} Present JD Keywords</span>"
            f"<span class='badge badge-mint'>{len(ats.jd_keywords_matched)}</span></div>"
            f"{_render_pills(ats.jd_keywords_matched, 'pill-matched', 'No JD keywords matched.')}</div>",
            unsafe_allow_html=True,
        )
    with kw2:
        st.markdown(
            f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['alert']} Missing Relevant Keywords</span>"
            f"<span class='badge badge-amber'>{len(ats.jd_keywords_missing)}</span></div>"
            f"{_render_pills(ats.jd_keywords_missing, 'pill-missing-pref', 'No missing unique JD keywords.')}</div>",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(f"<div class='card-title' style='margin-bottom:0.45rem;'>{ICONS['bulb']} ATS Improvement Recommendations</div>", unsafe_allow_html=True)
        for rec in ats.recommendations:
            st.markdown(f"- {rec}")


def _render_job_matching_page() -> None:
    _page_header(
        "Intelligent Job Matching & Skill Gap Analysis",
        "Semantic embedding similarity combined with required vs. preferred skill coverage and section relevance.",
        badge_text="Semantic Matching • Cosine Similarity",
    )
    result: AnalysisResult | None = st.session_state["analysis_result"]
    if result is None:
        st.info("Run a resume analysis in **Resume Analysis** first to inspect job matching results.")
        return

    sg = result.skill_gap
    sem = result.semantic_match
    req_cov = sg.required_coverage_percentage if sg.required_jd_skills else sg.coverage_percentage
    req_matched = sg.matched_required_skills if sg.required_jd_skills else sg.matched_skills
    req_missing = sg.missing_required_skills if sg.required_jd_skills else sg.missing_skills
    req_total = len(sg.required_jd_skills) or len(sg.jd_skills)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(_kpi_card("Job Match Similarity", f"{sem.similarity_score:.1f}%", f"{sem.alignment_label} (cos {sem.raw_cosine_similarity:.3f})", sem.similarity_score, "fill-cyan", "sparkles"), unsafe_allow_html=True)
    with k2:
        st.markdown(_kpi_card("Required Skill Coverage", f"{req_cov:.1f}%", f"{len(req_matched)} of {req_total} required skills", req_cov, "fill-mint", "target"), unsafe_allow_html=True)
    with k3:
        pref_sub = f"{len(sg.matched_preferred_skills)} of {len(sg.preferred_jd_skills)} preferred" if sg.preferred_jd_skills else "No separate preferred section"
        st.markdown(_kpi_card("Preferred Skill Coverage", f"{sg.preferred_coverage_percentage:.1f}%", pref_sub, sg.preferred_coverage_percentage, "fill-violet", "check"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_card("Missing Required Skills", str(len(req_missing)), "Critical skill gaps", min(100.0, len(req_missing) * 10.0), "fill-red" if req_missing else "fill-mint", "alert"), unsafe_allow_html=True)

    st.markdown(f"<div class='disclaimer-box'>{ICONS['info']}<span>{html.escape(sem.disclaimer)}</span></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.4], gap="medium")
    with c1:
        with st.container(border=True):
            st.plotly_chart(_build_gauge_chart(sem.similarity_score, "Job Match Similarity", "#22D3EE"), width="stretch", config=PLOTLY_CONFIG)
    with c2:
        with st.container(border=True):
            st.plotly_chart(_build_skill_category_chart(result), width="stretch", config=PLOTLY_CONFIG)

    # Required vs Preferred vs Additional Skills
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown(
            f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['check']} Matched Required Skills</span>"
            f"<span class='badge badge-mint'>{len(req_matched)}</span></div>"
            f"{_render_pills(req_matched, 'pill-matched', 'No required JD skills matched.')}</div>",
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['error']} Missing Required Skills</span>"
            f"<span class='badge badge-red'>{len(req_missing)}</span></div>"
            f"{_render_pills(req_missing, 'pill-missing-req', 'No critical required skills missing.')}</div>",
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['sparkles']} Additional Resume Skills</span>"
            f"<span class='badge badge-cyan'>{len(sg.additional_skills)}</span></div>"
            f"{_render_pills(sg.additional_skills, 'pill-additional', 'No additional skills beyond JD.')}</div>",
            unsafe_allow_html=True,
        )

    if sg.preferred_jd_skills:
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            st.markdown(
                f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['check']} Preferred Skills Matched</span>"
                f"<span class='badge badge-mint'>{len(sg.matched_preferred_skills)}</span></div>"
                f"{_render_pills(sg.matched_preferred_skills, 'pill-matched', 'No preferred skills matched.')}</div>",
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['alert']} Missing Preferred (Optional)</span>"
                f"<span class='badge badge-amber'>{len(sg.missing_preferred_skills)}</span></div>"
                f"{_render_pills(sg.missing_preferred_skills, 'pill-missing-pref', 'All preferred skills present.')}</div>",
                unsafe_allow_html=True,
            )

    # Experience, Projects, Education Insights + Section Chart
    ins_col, chart_col = st.columns([1, 1.25], gap="medium")
    with ins_col:
        insights = result.relevance_insights
        if insights is not None:
            st.markdown(
                f"""
                <div class="enterprise-card">
                    <div class="card-header"><span class="card-title">{ICONS["info"]} Experience, Projects &amp; Education Relevance</span></div>
                    <ul class="list-clean">
                        <li><b>Experience:</b> {html.escape(insights.experience_summary)}</li>
                        <li><b>Projects:</b> {html.escape(insights.projects_summary)}</li>
                        <li><b>Education:</b> {html.escape(insights.education_summary)}</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with chart_col:
        if sem.section_similarities:
            with st.container(border=True):
                st.plotly_chart(_build_section_similarity_chart(sem.section_similarities), width="stretch", config=PLOTLY_CONFIG)

    if sem.requirement_matches:
        with st.container(border=True):
            st.markdown(f"<div class='card-title' style='margin-bottom:0.45rem;'>{ICONS['target']} JD Requirement Alignment</div>", unsafe_allow_html=True)
            req_df = pd.DataFrame(
                [
                    {
                        "Job Description Requirement": m.requirement,
                        "Similarity (%)": m.similarity_pct,
                        "Closest Resume Excerpt": m.best_matching_excerpt,
                    }
                    for m in sem.requirement_matches
                ]
            ).sort_values("Similarity (%)", ascending=False)
            st.dataframe(req_df, width="stretch", hide_index=True)


def _render_model_evaluation_page() -> None:
    _page_header(
        "Model Evaluation Benchmark",
        "Quantitative evaluation of the local all-MiniLM-L6-v2 semantic matcher using validation-calibrated thresholds and a held-out synthetic test set.",
        badge_text="Task 3 • Model Evaluation",
    )

    top_bar1, top_bar2 = st.columns([3, 1], vertical_alignment="center")
    with top_bar2:
        if st.button("Re-run Evaluation", type="primary", width="stretch"):
            st.session_state["eval_result"] = None
            st.session_state["failure_report"] = None

    eval_res, failure_rep = _ensure_evaluation_loaded()

    with top_bar1:
        st.caption(
            f"Dataset: {eval_res.total_dataset_size} synthetic resume-JD pairs "
            f"({eval_res.validation_size} validation for threshold calibration, {eval_res.test_size} held-out test)."
        )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(_kpi_card("Dataset Size", str(eval_res.total_dataset_size), f"{eval_res.test_size} test / {eval_res.validation_size} val", 100.0, "fill-cyan", "file"), unsafe_allow_html=True)
    with k2:
        acc_pct = eval_res.accuracy * 100.0
        st.markdown(_kpi_card("Test Accuracy", f"{acc_pct:.1f}%", f"{len(eval_res.successful_cases)}/{eval_res.test_size} correct", acc_pct, "fill-mint", "check"), unsafe_allow_html=True)
    with k3:
        st.markdown(_kpi_card("Macro F1-Score", f"{eval_res.macro_f1:.3f}", f"P: {eval_res.macro_precision:.3f} | R: {eval_res.macro_recall:.3f}", eval_res.macro_f1 * 100.0, "fill-violet", "sparkles"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_card("Weighted F1-Score", f"{eval_res.weighted_f1:.3f}", f"P: {eval_res.weighted_precision:.3f} | R: {eval_res.weighted_recall:.3f}", eval_res.weighted_f1 * 100.0, "fill-cyan", "target"), unsafe_allow_html=True)

    st.markdown(f"<div class='disclaimer-box'>{ICONS['info']}<span>{html.escape(eval_res.limitation_note)}</span></div>", unsafe_allow_html=True)

    # Thresholds & Confusion Matrix
    cm_col, met_col = st.columns([1, 1.2], gap="medium")
    with cm_col:
        with st.container(border=True):
            st.plotly_chart(_build_confusion_matrix_chart(eval_res), width="stretch", config=PLOTLY_CONFIG)
    with met_col:
        with st.container(border=True):
            st.markdown(f"<div class='card-title' style='margin-bottom:0.45rem;'>{ICONS['target']} Per-Class Performance (Held-Out Test)</div>", unsafe_allow_html=True)
            pc_rows = [
                {
                    "Relevance Class": lbl,
                    "Precision": f"{eval_res.per_class_metrics[lbl]['precision']:.4f}",
                    "Recall": f"{eval_res.per_class_metrics[lbl]['recall']:.4f}",
                    "F1-Score": f"{eval_res.per_class_metrics[lbl]['f1']:.4f}",
                    "Support": int(eval_res.per_class_metrics[lbl]["support"]),
                }
                for lbl in eval_res.labels
            ]
            st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)

            t = eval_res.thresholds
            st.markdown(
                f"""
                <div class="enterprise-card" style="margin-top:0.55rem;margin-bottom:0;">
                    <div style="font-size:0.82rem;font-weight:600;color:#22D3EE;margin-bottom:0.25rem;">
                        Validation-Calibrated Classification Thresholds
                    </div>
                    <div style="font-size:0.79rem;color:#D1D5DB;">
                        <b>LOW MATCH:</b> &lt; {t.low_to_medium_threshold:.1f}% &nbsp;|&nbsp;
                        <b>MEDIUM MATCH:</b> {t.low_to_medium_threshold:.1f}%–{t.medium_to_high_threshold:.1f}% &nbsp;|&nbsp;
                        <b>HIGH MATCH:</b> &ge; {t.medium_to_high_threshold:.1f}%<br/>
                        <span style="color:#9CA3AF;">{html.escape(t.calibration_method)}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Filters & Predicted vs Expected Table
    st.markdown("#### Predicted vs. Expected Test Case Results")
    f1, f2 = st.columns(2, gap="medium")
    with f1:
        exp_filter = st.selectbox("Filter by Expected Relevance", ["All"] + RELEVANCE_LABELS)
    with f2:
        outcome_filter = st.selectbox("Filter by Outcome", ["All", "Correct Predictions", "Misclassified Cases"])

    filtered_cases = eval_res.case_results
    if exp_filter != "All":
        filtered_cases = [c for c in filtered_cases if c.expected_label == exp_filter]
    if outcome_filter == "Correct Predictions":
        filtered_cases = [c for c in filtered_cases if c.is_correct]
    elif outcome_filter == "Misclassified Cases":
        filtered_cases = [c for c in filtered_cases if not c.is_correct]

    case_rows = [
        {
            "ID": c.test_case_id,
            "Category": c.category,
            "Expected": c.expected_label,
            "Predicted": c.predicted_label,
            "Similarity (%)": c.similarity_score,
            "Skill Cov (%)": c.skill_coverage_pct,
            "Status": "Correct" if c.is_correct else "Mismatch",
            "Reason": c.expected_reason,
        }
        for c in filtered_cases
    ]
    st.dataframe(pd.DataFrame(case_rows), width="stretch", hide_index=True)

    # Successful Matching Examples
    if eval_res.successful_cases:
        with st.expander(f"Successful Matching Examples ({len(eval_res.successful_cases)} passed cases)"):
            for sc in eval_res.successful_cases[:6]:
                st.markdown(
                    f"- **{sc.test_case_id} ({sc.category})** — Expected `{sc.expected_label}`, Predicted `{sc.predicted_label}` "
                    f"at **{sc.similarity_score:.1f}%** similarity. *{sc.expected_reason}*"
                )


def _render_failure_analysis_page() -> None:
    _page_header(
        "Failure Case Analysis & Model Limitations",
        "Diagnostic audit of genuine misclassifications and investigated edge-case scenarios from the evaluation run.",
        badge_text="Error & Edge-Case Audit",
    )

    eval_res, failure_rep = _ensure_evaluation_loaded()

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(_kpi_card("Held-Out Test Cases", str(failure_rep.total_evaluated), "Synthetic benchmark pairs", 100.0, "fill-cyan", "file"), unsafe_allow_html=True)
    with k2:
        fail_pct = (failure_rep.confirmed_failure_count / max(1, failure_rep.total_evaluated)) * 100.0
        st.markdown(_kpi_card("Confirmed Failures", str(failure_rep.confirmed_failure_count), "Actual misclassified cases", fail_pct, "fill-red" if failure_rep.confirmed_failure_count else "fill-mint", "error"), unsafe_allow_html=True)
    with k3:
        st.markdown(_kpi_card("Investigated Scenarios", str(len(failure_rep.investigated_scenarios)), "Named edge-case probes", 100.0, "fill-violet", "alert"), unsafe_allow_html=True)

    all_items = list(failure_rep.observed_failures)
    observed_ids = {x.test_case_id for x in all_items}
    for sc in failure_rep.investigated_scenarios:
        if sc.test_case_id not in observed_ids:
            all_items.append(sc)

    failure_types = sorted({item.failure_type for item in all_items})
    fc1, fc2, fc3 = st.columns(3, gap="medium")
    with fc1:
        f_exp = st.selectbox("Filter by Expected Category", ["All"] + RELEVANCE_LABELS, key="fa_exp")
    with fc2:
        f_pred = st.selectbox("Filter by Predicted Category", ["All"] + RELEVANCE_LABELS, key="fa_pred")
    with fc3:
        f_type = st.selectbox("Filter by Failure Type", ["All"] + failure_types, key="fa_type")

    filtered = all_items
    if f_exp != "All":
        filtered = [x for x in filtered if x.expected_category == f_exp]
    if f_pred != "All":
        filtered = [x for x in filtered if x.predicted_category == f_pred]
    if f_type != "All":
        filtered = [x for x in filtered if x.failure_type == f_type]

    if not filtered:
        st.info("No failure or scenario records match the selected filters.")
    else:
        for item in filtered:
            status_badge = "badge-red" if item.status == "Confirmed Failure" else "badge-mint"
            st.markdown(
                f"""
                <div class="enterprise-card">
                    <div class="card-header">
                        <span class="card-title">{ICONS["alert"]} {html.escape(item.test_case_id)} — {html.escape(item.failure_type)}</span>
                        <span class="badge {status_badge}">{html.escape(item.status)} &bull; {item.actual_similarity_score:.1f}%</span>
                    </div>
                    <div style="font-size:0.81rem;color:#D1D5DB;margin-bottom:0.45rem;">
                        <b>Expected:</b> {html.escape(item.expected_category)} &nbsp;|&nbsp;
                        <b>Predicted:</b> {html.escape(item.predicted_category)} &nbsp;|&nbsp;
                        <b>Category:</b> {html.escape(item.category)}
                    </div>
                    <div style="font-size:0.8rem;color:#9CA3AF;margin-bottom:0.4rem;">
                        <b>Resume Excerpt:</b> {html.escape(item.resume_excerpt)}<br/>
                        <b>JD Excerpt:</b> {html.escape(item.jd_excerpt)}
                    </div>
                    <ul class="list-clean">
                        <li><b>Outcome / Mismatch:</b> {html.escape(item.reason_for_mismatch)}</li>
                        <li><b>Why the Model Struggled:</b> {html.escape(item.why_model_struggled)}</li>
                        <li><b>Possible Improvement:</b> {html.escape(item.possible_improvement)}</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(f"<div class='card-title' style='margin-bottom:0.45rem;'>{ICONS['info']} Documented Model Limitations</div>", unsafe_allow_html=True)
        for lim in failure_rep.model_limitations:
            st.markdown(f"- {lim}")


def _render_recommendations_page() -> None:
    _page_header(
        "Personalized Improvement Recommendations",
        "Evidence-based ATS formatting and job-alignment recommendations derived strictly from detected resume content.",
    )
    result: AnalysisResult | None = st.session_state["analysis_result"]
    if result is None:
        st.info("Run a resume analysis in **Resume Analysis** first to generate personalized recommendations.")
        return

    c_ats, c_job = st.columns(2, gap="medium")
    with c_ats:
        if result.ats_compatibility is not None:
            li_html = "".join(f"<li>{html.escape(r)}</li>" for r in result.ats_compatibility.recommendations)
            st.markdown(
                f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['shield']} ATS Formatting &amp; Keyword Checks</span>"
                f"<span class='badge badge-mint'>{result.ats_compatibility.ats_score:.1f}%</span></div>"
                f"<ul class='list-clean'>{li_html}</ul></div>",
                unsafe_allow_html=True,
            )

    with c_job:
        for group_title, items in result.recommendations.all_recommendations():
            if not items:
                continue
            li_html = "".join(f"<li>{html.escape(r)}</li>" for r in items)
            st.markdown(
                f"<div class='enterprise-card'><div class='card-header'><span class='card-title'>{ICONS['bulb']} {html.escape(group_title)}</span></div>"
                f"<ul class='list-clean'>{li_html}</ul></div>",
                unsafe_allow_html=True,
            )


def _render_reports_page() -> None:
    _page_header(
        "Exportable Evaluation Reports",
        "Download standalone PDF and CSV reports. Candidate screening reports and model evaluation benchmarks are exported separately.",
    )

    r1, r2 = st.columns(2, gap="large")
    with r1:
        with st.container(border=True):
            st.markdown(f"<div class='card-header'><span class='card-title'>{ICONS['file']} Candidate Resume Report (PDF)</span><span class='badge badge-cyan'>Individual</span></div>", unsafe_allow_html=True)
            result: AnalysisResult | None = st.session_state["analysis_result"]
            if result is not None:
                st.markdown(
                    f"- **Candidate:** {result.candidate_info.name}\n"
                    f"- **Target Role:** {result.target_job_title}\n"
                    f"- **Includes:** Candidate info, parsing summary, ATS checks, semantic match, required/preferred skills, experience insights, recommendations, and disclaimers."
                )
                safe_name = (
                    result.candidate_info.name.lower().replace(" ", "_")
                    if result.candidate_info.name != NOT_DETECTED
                    else "candidate"
                )
                st.download_button(
                    label="Download PDF Analysis Report",
                    data=result.pdf_report_bytes,
                    file_name=f"{safe_name}_resume_evaluation_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
            else:
                st.info("Analyze a resume in **Resume Analysis** to generate an individual candidate PDF report.")

    with r2:
        with st.container(border=True):
            st.markdown(f"<div class='card-header'><span class='card-title'>{ICONS['target']} Model Evaluation Reports (PDF &amp; CSV)</span><span class='badge badge-violet'>Benchmark</span></div>", unsafe_allow_html=True)
            eval_res, failure_rep = _ensure_evaluation_loaded()
            st.markdown(
                f"- **Model:** {eval_res.model_name} ({eval_res.test_size} held-out test pairs)\n"
                f"- **Accuracy:** {eval_res.accuracy * 100:.1f}% | **Macro F1:** {eval_res.macro_f1:.4f}\n"
                f"- **Includes:** Dataset description, threshold calibration, metrics, confusion matrix, failure analysis, and limitations."
            )
            eval_pdf = generate_model_evaluation_pdf(eval_res, failure_rep)
            eval_csv = generate_model_evaluation_csv(eval_res)
            b_pdf, b_csv = st.columns(2)
            with b_pdf:
                st.download_button(
                    label="Download Model Report (PDF)",
                    data=eval_pdf,
                    file_name="model_evaluation_failure_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
            with b_csv:
                st.download_button(
                    label="Download Results (CSV)",
                    data=eval_csv,
                    file_name="model_evaluation_results.csv",
                    mime="text/csv",
                    width="stretch",
                )


def main() -> None:
    _load_css()
    _init_session_state()
    selected_page = _render_sidebar()

    page_dispatch = {
        "Overview": _render_overview_page,
        "Resume Analysis": _render_resume_analysis_page,
        "ATS Evaluation": _render_ats_page,
        "Job Matching": _render_job_matching_page,
        "Model Evaluation": _render_model_evaluation_page,
        "Failure Analysis": _render_failure_analysis_page,
        "Recommendations": _render_recommendations_page,
        "Reports": _render_reports_page,
    }
    page_dispatch.get(selected_page, _render_overview_page)()


if __name__ == "__main__":
    main()
