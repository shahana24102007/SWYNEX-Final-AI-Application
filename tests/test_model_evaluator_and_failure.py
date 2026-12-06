"""Tests for Task 3 model evaluation, threshold calibration, failure analysis, and exports."""

from __future__ import annotations

import numpy as np

from src.failure_analyzer import analyze_failure_cases
from src.model_evaluator import (
    RELEVANCE_LABELS,
    EvaluationExample,
    classify_similarity_score,
    evaluate_model_on_dataset,
    load_evaluation_dataset,
)
from src.report_generator import generate_model_evaluation_csv, generate_model_evaluation_pdf
from src.resume_parser import extract_text_from_pdf


class _DummyEvalModel:
    """Fast deterministic embedder for unit tests."""

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        vecs = []
        for text in texts:
            t = text.lower()
            v = np.array(
                [
                    1.0 if "python" in t or "fastapi" in t else 0.0,
                    1.0 if "ml" in t or "pytorch" in t or "machine learning" in t else 0.0,
                    1.0 if "react" in t or "frontend" in t else 0.0,
                    1.0 if "chef" in t or "accounting" in t or "marketing" in t else 0.0,
                    0.15,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_evaluation_dataset_loads_with_required_variety():
    dataset = load_evaluation_dataset()
    assert len(dataset) >= 20
    test_cases = [d for d in dataset if d.split == "test"]
    val_cases = [d for d in dataset if d.split == "validation"]
    assert len(test_cases) >= 20
    assert len(val_cases) >= 6
    labels = {d.expected_label for d in dataset}
    assert labels == set(RELEVANCE_LABELS)


def test_threshold_classification_logic():
    assert classify_similarity_score(75.0, 25.0, 60.0) == "HIGH MATCH"
    assert classify_similarity_score(45.0, 25.0, 60.0) == "MEDIUM MATCH"
    assert classify_similarity_score(10.0, 25.0, 60.0) == "LOW MATCH"


def test_metrics_confusion_matrix_and_missing_class_safety():
    # Small synthetic list with missing MEDIUM MATCH class to verify zero_division safety
    examples = [
        EvaluationExample("V1", "validation", "Strong", "Python FastAPI engineer", "Python FastAPI developer", "HIGH MATCH", "Direct fit"),
        EvaluationExample("V2", "validation", "Unrelated", "Executive chef baking", "Python FastAPI developer", "LOW MATCH", "Unrelated"),
        EvaluationExample("T1", "test", "Strong", "Python FastAPI backend", "Python FastAPI developer", "HIGH MATCH", "Direct fit"),
        EvaluationExample("T2", "test", "Unrelated", "Marketing SEO manager", "Python FastAPI developer", "LOW MATCH", "Unrelated"),
    ]
    res = evaluate_model_on_dataset(
        examples=examples,
        model=_DummyEvalModel(),
        override_thresholds=(30.0, 65.0),
    )

    assert res.test_size == 2
    assert len(res.confusion_matrix_values) == 3
    assert len(res.confusion_matrix_values[0]) == 3
    assert 0.0 <= res.accuracy <= 1.0
    assert res.per_class_metrics["MEDIUM MATCH"]["support"] == 0


def test_real_dataset_evaluation_failure_analysis_and_reports():
    eval_res = evaluate_model_on_dataset()
    failure_rep = analyze_failure_cases(eval_res)

    assert eval_res.test_size >= 20
    assert eval_res.validation_size >= 6
    assert sum(sum(row) for row in eval_res.confusion_matrix_values) == eval_res.test_size
    assert failure_rep.total_evaluated == eval_res.test_size
    assert len(failure_rep.investigated_scenarios) >= 5
    assert len(failure_rep.model_limitations) >= 5

    # Verify PDF and CSV model evaluation exports
    csv_bytes = generate_model_evaluation_csv(eval_res)
    csv_text = csv_bytes.decode("utf-8")
    assert "Test Case ID" in csv_text
    assert "EVAL-01" in csv_text

    pdf_bytes = generate_model_evaluation_pdf(eval_res, failure_rep)
    assert pdf_bytes.startswith(b"%PDF")
    parsed_pdf = extract_text_from_pdf(pdf_bytes)
    assert "Model Evaluation" in parsed_pdf.cleaned_text
    assert "Confusion Matrix" in parsed_pdf.cleaned_text
