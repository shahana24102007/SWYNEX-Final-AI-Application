"""AI Resume Analyzer core package."""

from src.ats_evaluator import ATSCheckItem, ATSCompatibilityResult, evaluate_ats_compatibility
from src.failure_analyzer import FailureAnalysisReport, FailureCaseDetail, analyze_failure_cases
from src.information_extractor import CandidateInfo, extract_candidate_info
from src.model_evaluator import (
    EvaluationCaseResult,
    EvaluationExample,
    ModelEvaluationResult,
    evaluate_model_on_dataset,
    load_evaluation_dataset,
)
from src.pipeline import AnalysisResult, RoleRelevanceInsights, analyze_resume_against_jd
from src.recommendation_engine import RecommendationReport, generate_recommendations
from src.report_generator import (
    generate_model_evaluation_csv,
    generate_model_evaluation_pdf,
    generate_pdf_report,
)
from src.resume_parser import ParsedResume, ResumeParseError, extract_text_from_pdf
from src.semantic_matcher import SemanticMatchResult, SemanticModelError, compute_semantic_match
from src.skill_extractor import SkillGapResult, analyze_skill_gap, extract_skills

__all__ = [
    "ATSCheckItem",
    "ATSCompatibilityResult",
    "AnalysisResult",
    "CandidateInfo",
    "EvaluationCaseResult",
    "EvaluationExample",
    "FailureAnalysisReport",
    "FailureCaseDetail",
    "ModelEvaluationResult",
    "ParsedResume",
    "RecommendationReport",
    "ResumeParseError",
    "RoleRelevanceInsights",
    "SemanticMatchResult",
    "SemanticModelError",
    "SkillGapResult",
    "analyze_failure_cases",
    "analyze_resume_against_jd",
    "analyze_skill_gap",
    "compute_semantic_match",
    "evaluate_ats_compatibility",
    "evaluate_model_on_dataset",
    "extract_candidate_info",
    "extract_skills",
    "extract_text_from_pdf",
    "generate_model_evaluation_csv",
    "generate_model_evaluation_pdf",
    "generate_pdf_report",
    "generate_recommendations",
    "load_evaluation_dataset",
]
