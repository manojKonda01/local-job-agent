"""
schemas.py — Core dataclasses for the job-application agent.

Defines the canonical data shapes that flow through every stage of the pipeline:
Resume, JobPosting, ScoreBreakdown, and Application.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------

@dataclass
class Experience:
    """A single work-experience entry."""

    company: str
    title: str
    start_date: str
    end_date: str  # "Present" for current roles
    description: str
    location: str = ""


@dataclass
class Education:
    """A single education entry."""

    institution: str
    degree: str
    field_of_study: str
    start_date: str
    end_date: str
    gpa: Optional[str] = None


@dataclass
class Resume:
    """Normalised résumé produced by the ingestion layer."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    summary: str = ""
    skills: list[str] = field(default_factory=list)
    experience: list[Experience] = field(default_factory=list)
    education: list[Education] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    embedding: Optional[list[float]] = None
    raw_text: str = ""  # original extracted text kept for downstream use


# ---------------------------------------------------------------------------
# Job Posting
# ---------------------------------------------------------------------------

@dataclass
class JobPosting:
    """A single job posting fetched from an RSS feed."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    title: str = ""
    company: str = ""
    description: str = ""
    url: str = ""
    location: str = ""
    remote: bool = False
    seniority: str = ""  # junior | mid | senior | lead | principal
    date_posted: str = ""
    source: str = ""  # e.g. "weworkremotely", "remoteok"
    dedup_hash: str = ""  # SHA-256(title + url)
    embedding: Optional[list[float]] = None


# ---------------------------------------------------------------------------
# Score Breakdown
# ---------------------------------------------------------------------------

@dataclass
class ScoreBreakdown:
    """Detailed scoring rubric for a resume–job match."""

    semantic_similarity: float = 0.0   # 0-100, weight 35%
    skill_overlap: float = 0.0         # 0-100, weight 30%
    seniority_fit: float = 0.0         # 0-100, weight 15%
    location_match: float = 0.0        # 0-100, weight 10%
    ats_keyword_density: float = 0.0   # 0-100, weight 10%

    @property
    def total(self) -> float:
        """Weighted total score (0-100)."""
        return (
            self.semantic_similarity * 0.35
            + self.skill_overlap * 0.30
            + self.seniority_fit * 0.15
            + self.location_match * 0.10
            + self.ats_keyword_density * 0.10
        )

    def to_dict(self) -> dict[str, float]:
        """Return a plain dict for JSON serialisation / audit logging."""
        return {
            "semantic_similarity": round(self.semantic_similarity, 2),
            "skill_overlap": round(self.skill_overlap, 2),
            "seniority_fit": round(self.seniority_fit, 2),
            "location_match": round(self.location_match, 2),
            "ats_keyword_density": round(self.ats_keyword_density, 2),
            "total": round(self.total, 2),
        }


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

@dataclass
class Application:
    """An application attempt — whether dry-run, approved, or rejected."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    job_id: str = ""
    job_title: str = ""
    company: str = ""
    match_score: float = 0.0
    score_breakdown: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending | dry_run | submitted | rejected | error
    submitted_at: Optional[str] = None
    human_approved: Optional[bool] = None
    notes: str = ""
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    cover_letter: str = ""
    tailored_resume_path: str = ""
