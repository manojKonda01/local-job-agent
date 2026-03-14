"""
engine.py — NLP-based scoring engine for résumé–job matching.

Computes a composite 0-100 score using a weighted rubric:
  • Semantic similarity (sentence-transformer cosine)  : 35 %
  • Skill overlap (Jaccard on normalised token sets)   : 30 %
  • Seniority fit (ordinal distance penalty)           : 15 %
  • Location / remote flag match                       : 10 %
  • ATS keyword density (JD keyword coverage in résumé): 10 %
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np

from schemas import JobPosting, Resume, ScoreBreakdown

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded sentence-transformer model (heavy; load once)
# ---------------------------------------------------------------------------

_MODEL = None


def _get_model():
    """Lazy-load the sentence-transformer model on first use."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        log.info("Loading sentence-transformer model all-MiniLM-L6-v2 …")
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def compute_embedding(text: str) -> list[float]:
    """Compute a sentence-transformer embedding for the given text.

    Args:
        text: Input text to embed.

    Returns:
        A list of floats representing the embedding vector.
    """
    model = _get_model()
    vec = model.encode(text, show_progress_bar=False)
    return vec.tolist()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors, returned as 0-1."""
    a_np = np.array(a, dtype=np.float32)
    b_np = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(a_np) * np.linalg.norm(b_np)
    if denom == 0:
        return 0.0
    return float(np.dot(a_np, b_np) / denom)


# ---------------------------------------------------------------------------
# Sub-score functions
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9#+.]+")


def _tokenize(text: str) -> set[str]:
    """Lowercase tokenization keeping tech-relevant characters."""
    return set(_TOKEN_RE.findall(text.lower()))


def _skill_overlap(resume_skills: list[str], job_description: str) -> float:
    """Jaccard similarity between résumé skills and JD tokens, scaled 0-100."""
    resume_tokens = set()
    for skill in resume_skills:
        resume_tokens.update(_tokenize(skill))
    job_tokens = _tokenize(job_description)
    if not resume_tokens or not job_tokens:
        return 0.0
    intersection = resume_tokens & job_tokens
    union = resume_tokens | job_tokens
    return (len(intersection) / len(union)) * 100


_SENIORITY_LEVELS = ["junior", "mid", "senior", "lead", "principal"]


def _seniority_fit(resume_seniority: str, job_seniority: str) -> float:
    """Score 0-100 based on ordinal distance between seniority levels."""
    r = resume_seniority.lower().strip()
    j = job_seniority.lower().strip()
    if r not in _SENIORITY_LEVELS:
        r = "mid"
    if j not in _SENIORITY_LEVELS:
        j = "mid"
    dist = abs(_SENIORITY_LEVELS.index(r) - _SENIORITY_LEVELS.index(j))
    # 0 dist → 100, 1 dist → 75, 2 → 50, 3 → 25, 4 → 0
    return max(0.0, 100.0 - dist * 25.0)


def _location_match(resume_location: str, job_location: str, job_remote: bool) -> float:
    """Score 0-100 for location compatibility."""
    if job_remote:
        return 100.0
    r = resume_location.lower().strip()
    j = job_location.lower().strip()
    if not j or not r:
        return 50.0  # unknown → neutral
    if r == j:
        return 100.0
    # partial match (e.g. city matches within the string)
    if r in j or j in r:
        return 75.0
    return 20.0


def _ats_keyword_density(resume_text: str, job_description: str) -> float:
    """Fraction of JD keywords that appear in the résumé, scaled 0-100."""
    jd_tokens = _tokenize(job_description)
    if not jd_tokens:
        return 0.0
    resume_tokens = _tokenize(resume_text)
    coverage = len(jd_tokens & resume_tokens) / len(jd_tokens)
    return coverage * 100


# ---------------------------------------------------------------------------
# Seniority inference from résumé
# ---------------------------------------------------------------------------

def _infer_resume_seniority(resume: Resume) -> str:
    """Heuristic: infer seniority from years of experience or latest title."""
    years = len(resume.experience)
    if years >= 8:
        return "lead"
    if years >= 5:
        return "senior"
    if years >= 2:
        return "mid"
    return "junior"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score(resume: Resume, job: JobPosting) -> ScoreBreakdown:
    """Score a résumé–job pair and return a detailed breakdown.

    Both ``resume.embedding`` and ``job.embedding`` will be computed (and cached
    on the object) if they are *None*.

    Args:
        resume: The candidate's normalised résumé.
        job: A job posting to evaluate.

    Returns:
        A ``ScoreBreakdown`` with individual component scores and a weighted
        total accessible via ``.total``.
    """
    # Ensure embeddings exist
    resume_text = resume.raw_text or resume.summary
    if resume.embedding is None:
        resume.embedding = compute_embedding(resume_text)
    if job.embedding is None:
        job.embedding = compute_embedding(job.description)

    sem_sim = _cosine_similarity(resume.embedding, job.embedding) * 100
    skill_ov = _skill_overlap(resume.skills, job.description)
    sen_fit = _seniority_fit(_infer_resume_seniority(resume), job.seniority)
    loc_match = _location_match(resume.location, job.location, job.remote)
    ats_kw = _ats_keyword_density(resume_text, job.description)

    breakdown = ScoreBreakdown(
        semantic_similarity=sem_sim,
        skill_overlap=skill_ov,
        seniority_fit=sen_fit,
        location_match=loc_match,
        ats_keyword_density=ats_kw,
    )
    log.info(
        "Score for '%s' @ %s: %.1f (sem=%.1f, skill=%.1f, sen=%.1f, loc=%.1f, ats=%.1f)",
        job.title,
        job.company,
        breakdown.total,
        sem_sim,
        skill_ov,
        sen_fit,
        loc_match,
        ats_kw,
    )
    return breakdown


def score_and_filter(
    resume: Resume,
    postings: list[JobPosting],
    threshold: float = 65.0,
) -> list[tuple[JobPosting, ScoreBreakdown]]:
    """Score all postings and return those meeting the threshold.

    Args:
        resume: Candidate résumé.
        postings: List of job postings to evaluate.
        threshold: Minimum total score to include (0-100).

    Returns:
        Sorted list of ``(JobPosting, ScoreBreakdown)`` tuples, highest first.
    """
    results: list[tuple[JobPosting, ScoreBreakdown]] = []
    for job in postings:
        bd = score(resume, job)
        if bd.total >= threshold:
            results.append((job, bd))
    results.sort(key=lambda pair: pair[1].total, reverse=True)
    log.info(
        "%d / %d postings met threshold %.1f",
        len(results),
        len(postings),
        threshold,
    )
    return results
