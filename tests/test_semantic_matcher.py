"""Tests for semantic matching using all-MiniLM-L6-v2 and error handling."""

from __future__ import annotations

import numpy as np
import pytest

from src.semantic_matcher import SCORE_DISCLAIMER, compute_semantic_match


class _DeterministicDummyModel:
    """Fast deterministic embedder for unit tests that verify cosine similarity logic without network."""

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        vecs = []
        for text in texts:
            t = text.lower()
            v = np.array(
                [
                    1.0 if "python" in t or "fastapi" in t or "backend" in t else 0.0,
                    1.0 if "machine learning" in t or "pytorch" in t or "nlp" in t else 0.0,
                    1.0 if "react" in t or "frontend" in t or "css" in t else 0.0,
                    0.2,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_semantic_match_higher_for_aligned_resume():
    jd = "Looking for a Python and FastAPI backend engineer."
    aligned_resume = "Python developer experienced in FastAPI backend APIs."
    unrelated_resume = "Frontend designer experienced in React and CSS layouts."

    dummy = _DeterministicDummyModel()
    aligned = compute_semantic_match(aligned_resume, jd, model=dummy)
    unrelated = compute_semantic_match(unrelated_resume, jd, model=dummy)

    assert aligned.similarity_score > unrelated.similarity_score
    assert 0.0 <= aligned.similarity_score <= 100.0
    assert aligned.disclaimer == SCORE_DISCLAIMER


def test_empty_inputs_raise_value_error():
    dummy = _DeterministicDummyModel()
    with pytest.raises(ValueError):
        compute_semantic_match("", "Python developer JD", model=dummy)
    with pytest.raises(ValueError):
        compute_semantic_match("Python resume", "   ", model=dummy)


def test_real_minilm_model_integration():
    """Verify the real all-MiniLM-L6-v2 model produces sensible relative rankings."""
    jd = (
        "Machine Learning Engineer: Build NLP models with Python, PyTorch, "
        "Scikit-learn, and Sentence Transformers."
    )
    ml_resume = (
        "ML Engineer with hands-on experience in Python, PyTorch, Scikit-learn, "
        "Natural Language Processing, and Sentence Transformers."
    )
    culinary_resume = (
        "Pastry Chef with 5 years of experience in artisan bread baking, menu planning, "
        "and commercial kitchen inventory management."
    )

    ml_res = compute_semantic_match(ml_resume, jd)
    culinary_res = compute_semantic_match(culinary_resume, jd)

    assert ml_res.similarity_score > culinary_res.similarity_score
    assert ml_res.model_name == "all-MiniLM-L6-v2"
