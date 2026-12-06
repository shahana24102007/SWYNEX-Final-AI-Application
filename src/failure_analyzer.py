"""Failure case analysis and model limitations grounded in real evaluation outputs."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.model_evaluator import EvaluationCaseResult, ModelEvaluationResult

MODEL_LIMITATIONS: list[str] = [
    "Semantic similarity can miss specific required technical skills when overall prose sounds aligned.",
    "Similar wording or shared domain vocabulary does not guarantee hands-on engineering experience (e.g., recruiting or management resumes mentioning the same tools).",
    "Very short resumes or terse bullet lists provide limited context and can produce unstable cosine similarity scores.",
    "Pretrained general-purpose embeddings (all-MiniLM-L6-v2) may struggle with uncommon acronyms, emerging tools, or conceptual synonyms without brand keywords.",
    "The model does not independently verify candidate claims, seniority duration, or project authenticity.",
    "Evaluation metrics depend heavily on dataset size, domain diversity, and threshold calibration; compact synthetic sets show directional behavior rather than production accuracy.",
]

SCENARIO_DIAGNOSTICS: dict[str, dict[str, str]] = {
    "CASE_1_KEYWORD_NO_EXPERIENCE": {
        "failure_type": "Keyword Overlap Without Experience",
        "why_struggled": (
            "Bi-encoder sentence embeddings average token semantics across the text. Dense technical keywords "
            "(Python, FastAPI, Docker, AWS) pull the resume vector close to the JD vector even when the surrounding context is a webinar or hobby list."
        ),
        "improvement": (
            "Weight embeddings by section role (Experience and Projects higher than Interests/Coursework) and pair bi-encoder similarity with a cross-encoder or seniority/action-verb verifier."
        ),
    },
    "CASE_2_SYNONYMS": {
        "failure_type": "Synonym & Conceptual Phrasing Gap",
        "why_struggled": (
            "When a resume uses abstract phrasing (e.g., 'distributed node clusters' or 'typed ECMAScript') instead of exact framework names (Kubernetes, TypeScript), "
            "both lexical skill matching and surface-level embeddings lose alignment signal."
        ),
        "improvement": (
            "Expand domain-specific synonym ontologies in skill extraction and fine-tune embeddings on domain-paired technical resumes and job descriptions."
        ),
    },
    "CASE_3_SHORT_RELEVANT": {
        "failure_type": "Short Resume Context Dilution",
        "why_struggled": (
            "A brief technical resume lacks soft-skill and responsibility phrasing present in long JDs, creating vector length/context asymmetry that depresses cosine similarity."
        ),
        "improvement": (
            "Compare JD requirement lines individually against resume sentences (max-similarity aggregation) and combine semantic scoring with explicit required-skill coverage."
        ),
    },
    "CASE_4_UNRELATED_HIGH_SCORE": {
        "failure_type": "Shared Vocabulary Across Different Role",
        "why_struggled": (
            "Adjacent non-coding roles (Technical Recruiter, Product Manager) repeat the exact engineering stack names they hire for or manage, inflating semantic overlap."
        ),
        "improvement": (
            "Add role-intent / verb-frame classification (e.g., 'built/deployed' vs 'screened/oversaw') or cross-encoder reranking trained to distinguish practitioner vs adjacent roles."
        ),
    },
    "CASE_5_RELEVANT_PROJECTS": {
        "failure_type": "Under-Scored Relevant Project Experience",
        "why_struggled": (
            "Project descriptions focused on problem outcomes rather than verbatim JD tool names can receive muted similarity scores from general-purpose MiniLM embeddings."
        ),
        "improvement": (
            "Extract capability-level representations per project bullet and apply multi-aspect matching across Projects, Experience, and Skills sections."
        ),
    },
}


@dataclass
class FailureCaseDetail:
    """Structured analysis of an observed failure or investigated edge-case scenario."""

    test_case_id: str
    category: str
    failure_type: str
    status: str  # "Confirmed Failure" or "Tested Scenario (Passed)"
    resume_excerpt: str
    jd_excerpt: str
    expected_category: str
    predicted_category: str
    actual_similarity_score: float
    reason_for_mismatch: str
    why_model_struggled: str
    possible_improvement: str


@dataclass
class FailureAnalysisReport:
    """Complete failure analysis grounded strictly in real evaluation outputs."""

    total_evaluated: int
    confirmed_failure_count: int
    observed_failures: list[FailureCaseDetail] = field(default_factory=list)
    investigated_scenarios: list[FailureCaseDetail] = field(default_factory=list)
    model_limitations: list[str] = field(default_factory=lambda: list(MODEL_LIMITATIONS))


def _infer_failure_metadata(case: EvaluationCaseResult) -> tuple[str, str, str]:
    """Map an actual misclassification to its diagnostic explanation and improvement."""
    if case.scenario_tag in SCENARIO_DIAGNOSTICS:
        info = SCENARIO_DIAGNOSTICS[case.scenario_tag]
        return info["failure_type"], info["why_struggled"], info["improvement"]

    # Derive failure type dynamically from expected vs predicted direction
    order = {"LOW MATCH": 0, "MEDIUM MATCH": 1, "HIGH MATCH": 2}
    if order[case.predicted_label] > order[case.expected_label]:
        return (
            "Over-Prediction (False Positive Relevance)",
            (
                f"Model scored {case.similarity_score:.1f}% ({case.predicted_label}) above expected {case.expected_label}. "
                "Shared domain nouns or overlapping surface phrases raised cosine similarity despite missing core qualifications or role fit."
            ),
            "Incorporate required-skill gating and cross-encoder reranking to penalize superficial lexical overlap.",
        )

    return (
        "Under-Prediction (False Negative Relevance)",
        (
            f"Model scored {case.similarity_score:.1f}% ({case.predicted_label}) below expected {case.expected_label}. "
            "Differences in phrasing, brevity, or cross-domain terminology reduced bi-encoder vector proximity."
        ),
        "Use requirement-level max-pooling and domain-adapted embeddings or synonym expansion to capture non-verbatim experience.",
    )


def _to_failure_detail(case: EvaluationCaseResult, status: str) -> FailureCaseDetail:
    failure_type, why_struggled, improvement = _infer_failure_metadata(case)
    resume_excerpt = case.resume_text[:220] + ("..." if len(case.resume_text) > 220 else "")
    jd_excerpt = case.job_description[:220] + ("..." if len(case.job_description) > 220 else "")
    if case.is_correct:
        mismatch_reason = (
            f"Model classified correctly as {case.predicted_label} ({case.similarity_score:.1f}%). "
            f"Documented as an edge-case test scenario rather than a confirmed failure. Expected rationale: {case.expected_reason}"
        )
    else:
        mismatch_reason = (
            f"Expected {case.expected_label} ({case.expected_reason}) but model predicted {case.predicted_label} "
            f"at {case.similarity_score:.1f}% similarity (cosine {case.raw_cosine_similarity:.4f})."
        )
    return FailureCaseDetail(
        test_case_id=case.test_case_id,
        category=case.category,
        failure_type=failure_type,
        status=status,
        resume_excerpt=resume_excerpt,
        jd_excerpt=jd_excerpt,
        expected_category=case.expected_label,
        predicted_category=case.predicted_label,
        actual_similarity_score=case.similarity_score,
        reason_for_mismatch=mismatch_reason,
        why_model_struggled=why_struggled,
        possible_improvement=improvement,
    )


def analyze_failure_cases(evaluation_result: ModelEvaluationResult) -> FailureAnalysisReport:
    """Identify actual misclassifications and document investigated failure scenarios."""
    observed_failures = [
        _to_failure_detail(case, status="Confirmed Failure")
        for case in evaluation_result.misclassified_cases
    ]

    # Track the 5 canonical failure scenarios without fabricating failures if they passed
    investigated: list[FailureCaseDetail] = []
    seen_ids: set[str] = set()
    for tag in [
        "CASE_1_KEYWORD_NO_EXPERIENCE",
        "CASE_2_SYNONYMS",
        "CASE_3_SHORT_RELEVANT",
        "CASE_4_UNRELATED_HIGH_SCORE",
        "CASE_5_RELEVANT_PROJECTS",
    ]:
        matching = [c for c in evaluation_result.case_results if c.scenario_tag == tag]
        for case in matching:
            if case.test_case_id in seen_ids:
                continue
            seen_ids.add(case.test_case_id)
            status = "Confirmed Failure" if not case.is_correct else "Tested Scenario (Passed)"
            investigated.append(_to_failure_detail(case, status=status))

    return FailureAnalysisReport(
        total_evaluated=evaluation_result.test_size,
        confirmed_failure_count=len(observed_failures),
        observed_failures=observed_failures,
        investigated_scenarios=investigated,
        model_limitations=list(MODEL_LIMITATIONS),
    )
