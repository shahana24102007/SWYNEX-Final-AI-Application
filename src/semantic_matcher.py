"""Semantic similarity matching using Sentence Transformers (all-MiniLM-L6-v2) and Scikit-learn."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"

SCORE_DISCLAIMER = (
    "Disclaimer: This score is an approximate semantic similarity measure computed from "
    "local sentence embeddings (all-MiniLM-L6-v2) and cosine similarity. It is NOT a "
    "certified ATS score, recruiter evaluation, or probability of getting hired."
)


class SemanticModelError(Exception):
    """Raised when the Sentence Transformer model fails to load or encode."""


@dataclass
class RequirementMatch:
    """Semantic similarity between a job description requirement line and the resume."""

    requirement: str
    similarity_pct: float
    best_matching_excerpt: str = ""


@dataclass
class SemanticMatchResult:
    """Results from embedding-based resume-to-JD semantic comparison."""

    similarity_score: float
    raw_cosine_similarity: float
    alignment_label: str
    model_name: str
    disclaimer: str = SCORE_DISCLAIMER
    section_similarities: dict[str, float] = field(default_factory=dict)
    requirement_matches: list[RequirementMatch] = field(default_factory=list)


@functools.lru_cache(maxsize=2)
def load_embedding_model(model_name: str = MODEL_NAME) -> Any:
    """Load and cache the local SentenceTransformer model."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception as exc:
        raise SemanticModelError(
            f"Failed to load Sentence Transformer model '{model_name}'. "
            f"Ensure internet access is available on first run to download the model, "
            f"or verify local cache integrity. Details: {exc}"
        ) from exc


def _chunk_text(text: str, max_words: int = 160, overlap_words: int = 30) -> list[str]:
    """Split long text into overlapping word chunks to avoid 256-token truncation."""
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + max_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks


def _mean_normalized_embedding(model: Any, chunks: list[str]) -> np.ndarray:
    """Encode chunks and return a single L2-normalized mean embedding vector."""
    embeddings = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    mean_vec = np.mean(embeddings, axis=0, keepdims=True)
    norm = np.linalg.norm(mean_vec, axis=1, keepdims=True)
    if norm[0, 0] > 0:
        mean_vec = mean_vec / norm
    return mean_vec


def _extract_jd_requirements(jd_text: str, max_items: int = 12) -> list[str]:
    """Extract meaningful requirement/responsibility lines from a job description."""
    candidates: list[str] = []
    seen: set[str] = set()
    for raw_line in jd_text.split("\n"):
        cleaned = re.sub(r"^[•●▪▫◦\-–—*\d.)]+\s*", "", raw_line).strip()
        if len(cleaned) < 25 or len(cleaned) > 260:
            continue
        # Skip pure section headers
        if cleaned.endswith(":") and len(cleaned.split()) <= 5:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(cleaned)
        if len(candidates) >= max_items:
            break
    return candidates


def _interpret_similarity(score_pct: float) -> str:
    """Return an interpretable qualitative band for the semantic similarity score."""
    if score_pct >= 70.0:
        return "Strong Semantic Alignment"
    if score_pct >= 50.0:
        return "Moderate Semantic Alignment"
    if score_pct >= 35.0:
        return "Partial Semantic Alignment"
    return "Low Semantic Alignment"


def compute_semantic_match(
    resume_text: str,
    jd_text: str,
    detected_sections: dict[str, str] | None = None,
    model_name: str = MODEL_NAME,
    model: Any | None = None,
) -> SemanticMatchResult:
    """Compute cosine similarity between resume and JD using all-MiniLM-L6-v2 embeddings."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty for semantic matching.")
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description text cannot be empty for semantic matching.")

    embedder = model if model is not None else load_embedding_model(model_name)

    try:
        resume_chunks = _chunk_text(resume_text)
        jd_chunks = _chunk_text(jd_text)

        resume_vec = _mean_normalized_embedding(embedder, resume_chunks)
        jd_vec = _mean_normalized_embedding(embedder, jd_chunks)

        raw_cos = float(cosine_similarity(resume_vec, jd_vec)[0][0])
        clamped_cos = max(0.0, min(1.0, raw_cos))
        score_pct = round(clamped_cos * 100.0, 1)

        # Section-level cosine similarity against the JD
        section_similarities: dict[str, float] = {}
        if detected_sections:
            target_sections = ["summary", "skills", "experience", "projects", "education"]
            for sec_key in target_sections:
                sec_text = detected_sections.get(sec_key, "").strip()
                if len(sec_text) >= 15:
                    sec_chunks = _chunk_text(sec_text)
                    sec_vec = _mean_normalized_embedding(embedder, sec_chunks)
                    sec_cos = max(0.0, min(1.0, float(cosine_similarity(sec_vec, jd_vec)[0][0])))
                    section_similarities[sec_key.title()] = round(sec_cos * 100.0, 1)

        # Requirement-level similarity against resume chunks
        requirement_matches: list[RequirementMatch] = []
        jd_reqs = _extract_jd_requirements(jd_text)
        if jd_reqs and resume_chunks:
            req_vecs = embedder.encode(jd_reqs, convert_to_numpy=True, normalize_embeddings=True)
            chunk_vecs = embedder.encode(resume_chunks, convert_to_numpy=True, normalize_embeddings=True)
            sim_matrix = cosine_similarity(req_vecs, chunk_vecs)
            for idx, req_text in enumerate(jd_reqs):
                best_chunk_idx = int(np.argmax(sim_matrix[idx]))
                best_sim = max(0.0, min(1.0, float(sim_matrix[idx][best_chunk_idx])))
                excerpt = resume_chunks[best_chunk_idx][:140].strip()
                if len(resume_chunks[best_chunk_idx]) > 140:
                    excerpt += "..."
                requirement_matches.append(
                    RequirementMatch(
                        requirement=req_text,
                        similarity_pct=round(best_sim * 100.0, 1),
                        best_matching_excerpt=excerpt,
                    )
                )

        return SemanticMatchResult(
            similarity_score=score_pct,
            raw_cosine_similarity=round(raw_cos, 4),
            alignment_label=_interpret_similarity(score_pct),
            model_name=model_name,
            disclaimer=SCORE_DISCLAIMER,
            section_similarities=section_similarities,
            requirement_matches=requirement_matches,
        )
    except SemanticModelError:
        raise
    except Exception as exc:
        raise SemanticModelError(f"Error during semantic similarity computation: {exc}") from exc
