"""Model evaluation module for the local all-MiniLM-L6-v2 semantic matcher."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.semantic_matcher import MODEL_NAME, compute_semantic_match, load_embedding_model
from src.skill_extractor import analyze_skill_gap

RELEVANCE_LABELS = ["HIGH MATCH", "MEDIUM MATCH", "LOW MATCH"]

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "evaluation_dataset.json"

EVALUATION_LIMITATION_NOTE = (
    "Note: Cosine similarity from all-MiniLM-L6-v2 is a semantic vector proximity score, NOT a "
    "calibrated hiring probability. Because this benchmark uses a compact synthetic dataset "
    "(validation + held-out test splits), metrics indicate directional behavior rather than production-scale accuracy."
)


@dataclass
class EvaluationExample:
    """Single labelled resume-job evaluation pair."""

    test_case_id: str
    split: str  # "validation" or "test"
    category: str
    resume_text: str
    job_description: str
    expected_label: str
    expected_reason: str
    is_synthetic: bool = True
    scenario_tag: str = "NONE"


@dataclass
class ThresholdCalibrationResult:
    """Thresholds derived strictly from the separate validation split."""

    low_to_medium_threshold: float
    medium_to_high_threshold: float
    calibration_method: str
    validation_size: int
    validation_macro_f1: float
    validation_class_means: dict[str, float] = field(default_factory=dict)


@dataclass
class EvaluationCaseResult:
    """Actual model prediction and metadata for one evaluation example."""

    test_case_id: str
    split: str
    category: str
    resume_text: str
    job_description: str
    expected_label: str
    predicted_label: str
    similarity_score: float
    raw_cosine_similarity: float
    skill_coverage_pct: float
    is_correct: bool
    expected_reason: str
    scenario_tag: str = "NONE"
    is_synthetic: bool = True


@dataclass
class ModelEvaluationResult:
    """Aggregate metrics, confusion matrix, and per-case results on the evaluation dataset."""

    model_name: str
    total_dataset_size: int
    validation_size: int
    test_size: int
    thresholds: ThresholdCalibrationResult
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    labels: list[str]
    confusion_matrix_values: list[list[int]]
    per_class_metrics: dict[str, dict[str, float]]
    case_results: list[EvaluationCaseResult]
    validation_case_results: list[EvaluationCaseResult] = field(default_factory=list)
    limitation_note: str = EVALUATION_LIMITATION_NOTE

    @property
    def successful_cases(self) -> list[EvaluationCaseResult]:
        return [c for c in self.case_results if c.is_correct]

    @property
    def misclassified_cases(self) -> list[EvaluationCaseResult]:
        return [c for c in self.case_results if not c.is_correct]


def load_evaluation_dataset(dataset_path: str | Path | None = None) -> list[EvaluationExample]:
    """Load and validate labelled resume-JD evaluation examples from JSON."""
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    examples: list[EvaluationExample] = []
    for item in raw_items:
        label = str(item["expected_label"]).strip().upper()
        if label not in RELEVANCE_LABELS:
            raise ValueError(
                f"Invalid expected_label '{label}' in {item.get('test_case_id')}. "
                f"Expected one of {RELEVANCE_LABELS}."
            )
        examples.append(
            EvaluationExample(
                test_case_id=str(item["test_case_id"]),
                split=str(item.get("split", "test")).strip().lower(),
                category=str(item.get("category", "General")),
                resume_text=str(item["resume_text"]),
                job_description=str(item["job_description"]),
                expected_label=label,
                expected_reason=str(item.get("expected_reason", "")),
                is_synthetic=bool(item.get("is_synthetic", True)),
                scenario_tag=str(item.get("scenario_tag", "NONE")),
            )
        )
    return examples


def classify_similarity_score(
    score_pct: float,
    low_to_medium_threshold: float,
    medium_to_high_threshold: float,
) -> str:
    """Map a semantic similarity percentage to HIGH MATCH, MEDIUM MATCH, or LOW MATCH."""
    if score_pct >= medium_to_high_threshold:
        return "HIGH MATCH"
    if score_pct >= low_to_medium_threshold:
        return "MEDIUM MATCH"
    return "LOW MATCH"


def calibrate_thresholds_on_validation(
    validation_examples: list[EvaluationExample],
    model: Any | None = None,
    model_name: str = MODEL_NAME,
) -> tuple[ThresholdCalibrationResult, list[EvaluationCaseResult]]:
    """Derive classification thresholds exclusively from the validation split.

    Never inspects the held-out test split. Uses validation class-mean midpoints as
    starting priors and searches discrete validation thresholds for highest validation
    Macro F1, breaking ties toward the midpoint baseline.
    """
    if not validation_examples:
        fallback = ThresholdCalibrationResult(
            low_to_medium_threshold=45.0,
            medium_to_high_threshold=65.0,
            calibration_method="Default fallback (no validation split provided)",
            validation_size=0,
            validation_macro_f1=0.0,
            validation_class_means={},
        )
        return fallback, []

    embedder = model if model is not None else load_embedding_model(model_name)

    val_scores: list[tuple[EvaluationExample, float, float, float]] = []
    scores_by_class: dict[str, list[float]] = {lbl: [] for lbl in RELEVANCE_LABELS}

    for ex in validation_examples:
        sem = compute_semantic_match(ex.resume_text, ex.job_description, model_name=model_name, model=embedder)
        gap = analyze_skill_gap(ex.resume_text, ex.job_description)
        val_scores.append((ex, sem.similarity_score, sem.raw_cosine_similarity, gap.coverage_percentage))
        scores_by_class[ex.expected_label].append(sem.similarity_score)

    class_means = {
        lbl: round(float(np.mean(vals)), 2)
        for lbl, vals in scores_by_class.items()
        if vals
    }

    low_mean = class_means.get("LOW MATCH", 35.0)
    med_mean = class_means.get("MEDIUM MATCH", 55.0)
    high_mean = class_means.get("HIGH MATCH", 75.0)
    midpoint_low_med = round((low_mean + med_mean) / 2.0, 1)
    midpoint_med_high = round((med_mean + high_mean) / 2.0, 1)

    y_true = [ex.expected_label for ex, _, _, _ in val_scores]
    best_low_med = midpoint_low_med
    best_med_high = midpoint_med_high
    best_macro_f1 = -1.0
    best_dist = float("inf")

    candidate_lows = np.arange(15.0, 55.0, 2.0)
    candidate_highs = np.arange(45.0, 82.0, 2.0)

    for low_cut in candidate_lows:
        for high_cut in candidate_highs:
            if high_cut - low_cut < 8.0:
                continue
            y_pred = [classify_similarity_score(sc, float(low_cut), float(high_cut)) for _, sc, _, _ in val_scores]
            _, _, macro_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=RELEVANCE_LABELS, average="macro", zero_division=0
            )
            dist = abs(float(low_cut) - midpoint_low_med) + abs(float(high_cut) - midpoint_med_high)
            if (macro_f1 > best_macro_f1 + 1e-6) or (abs(macro_f1 - best_macro_f1) <= 1e-6 and dist < best_dist):
                best_macro_f1 = float(macro_f1)
                best_dist = dist
                best_low_med = round(float(low_cut), 1)
                best_med_high = round(float(high_cut), 1)

    val_case_results = []
    for ex, sim_pct, raw_cos, skill_cov in val_scores:
        pred = classify_similarity_score(sim_pct, best_low_med, best_med_high)
        val_case_results.append(
            EvaluationCaseResult(
                test_case_id=ex.test_case_id,
                split=ex.split,
                category=ex.category,
                resume_text=ex.resume_text,
                job_description=ex.job_description,
                expected_label=ex.expected_label,
                predicted_label=pred,
                similarity_score=sim_pct,
                raw_cosine_similarity=raw_cos,
                skill_coverage_pct=skill_cov,
                is_correct=(pred == ex.expected_label),
                expected_reason=ex.expected_reason,
                scenario_tag=ex.scenario_tag,
                is_synthetic=ex.is_synthetic,
            )
        )

    calibration = ThresholdCalibrationResult(
        low_to_medium_threshold=best_low_med,
        medium_to_high_threshold=best_med_high,
        calibration_method=(
            f"Validation-only grid search maximizing Macro F1 across {len(validation_examples)} "
            f"validation pairs with class-mean midpoint tie-breaking "
            f"(priors: {midpoint_low_med:.1f}% / {midpoint_med_high:.1f}%)."
        ),
        validation_size=len(validation_examples),
        validation_macro_f1=round(best_macro_f1, 4),
        validation_class_means=class_means,
    )
    return calibration, val_case_results


def evaluate_model_on_dataset(
    examples: list[EvaluationExample] | None = None,
    dataset_path: str | Path | None = None,
    model: Any | None = None,
    model_name: str = MODEL_NAME,
    override_thresholds: tuple[float, float] | None = None,
) -> ModelEvaluationResult:
    """Evaluate all-MiniLM-L6-v2 semantic matching on the held-out test split."""
    all_examples = examples if examples is not None else load_evaluation_dataset(dataset_path)
    embedder = model if model is not None else load_embedding_model(model_name)

    validation_examples = [ex for ex in all_examples if ex.split == "validation"]
    test_examples = [ex for ex in all_examples if ex.split != "validation"]
    if not test_examples:
        test_examples = list(all_examples)

    if override_thresholds is not None:
        low_cut, high_cut = float(override_thresholds[0]), float(override_thresholds[1])
        if low_cut >= high_cut:
            raise ValueError("low_to_medium threshold must be strictly lower than medium_to_high threshold.")
        calibration = ThresholdCalibrationResult(
            low_to_medium_threshold=low_cut,
            medium_to_high_threshold=high_cut,
            calibration_method="Explicitly provided thresholds",
            validation_size=len(validation_examples),
            validation_macro_f1=0.0,
            validation_class_means={},
        )
        val_case_results: list[EvaluationCaseResult] = []
    else:
        calibration, val_case_results = calibrate_thresholds_on_validation(
            validation_examples=validation_examples,
            model=embedder,
            model_name=model_name,
        )

    case_results: list[EvaluationCaseResult] = []
    for ex in test_examples:
        sem = compute_semantic_match(ex.resume_text, ex.job_description, model_name=model_name, model=embedder)
        gap = analyze_skill_gap(ex.resume_text, ex.job_description)
        pred = classify_similarity_score(
            sem.similarity_score,
            calibration.low_to_medium_threshold,
            calibration.medium_to_high_threshold,
        )
        case_results.append(
            EvaluationCaseResult(
                test_case_id=ex.test_case_id,
                split=ex.split,
                category=ex.category,
                resume_text=ex.resume_text,
                job_description=ex.job_description,
                expected_label=ex.expected_label,
                predicted_label=pred,
                similarity_score=sem.similarity_score,
                raw_cosine_similarity=sem.raw_cosine_similarity,
                skill_coverage_pct=gap.coverage_percentage,
                is_correct=(pred == ex.expected_label),
                expected_reason=ex.expected_reason,
                scenario_tag=ex.scenario_tag,
                is_synthetic=ex.is_synthetic,
            )
        )

    y_true = [c.expected_label for c in case_results]
    y_pred = [c.predicted_label for c in case_results]

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=RELEVANCE_LABELS, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=RELEVANCE_LABELS, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=RELEVANCE_LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=RELEVANCE_LABELS)

    per_class_metrics: dict[str, dict[str, float]] = {}
    for idx, label in enumerate(RELEVANCE_LABELS):
        per_class_metrics[label] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }

    return ModelEvaluationResult(
        model_name=model_name,
        total_dataset_size=len(all_examples),
        validation_size=len(validation_examples),
        test_size=len(test_examples),
        thresholds=calibration,
        accuracy=round(acc, 4),
        macro_precision=round(float(macro_p), 4),
        macro_recall=round(float(macro_r), 4),
        macro_f1=round(float(macro_f1), 4),
        weighted_precision=round(float(weighted_p), 4),
        weighted_recall=round(float(weighted_r), 4),
        weighted_f1=round(float(weighted_f1), 4),
        labels=list(RELEVANCE_LABELS),
        confusion_matrix_values=cm.tolist(),
        per_class_metrics=per_class_metrics,
        case_results=case_results,
        validation_case_results=val_case_results,
        limitation_note=EVALUATION_LIMITATION_NOTE,
    )
