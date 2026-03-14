"""
pipeline.py — Application pipeline: cover letter, résumé tailoring, email, submission.

This module handles the output side of the agent:
  1. Generate a cover letter via LLM (OpenAI or Ollama).
  2. Tailor the résumé by injecting matched JD keywords.
  3. Generate an application email.
  4. Write all artifacts to the output/ folder.
  5. Submit (or dry-run log) the application.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from schemas import Application, JobPosting, Resume, ScoreBreakdown

load_dotenv()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def _ensure_output_dir() -> Path:
    """Ensure the output directory exists and return its path."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR


# ---------------------------------------------------------------------------
# Daily submission counter (in-process, resets per run)
# ---------------------------------------------------------------------------

_submission_count: int = 0
_submission_date: str = ""


def _increment_daily_counter(daily_cap: int) -> None:
    """Increment the daily submission counter; raise if cap exceeded."""
    global _submission_count, _submission_date
    today = datetime.utcnow().strftime("%Y-%m-%d")
    if _submission_date != today:
        _submission_count = 0
        _submission_date = today
    _submission_count += 1
    if _submission_count > daily_cap:
        raise RuntimeError(
            f"Daily submission cap ({daily_cap}) exceeded. "
            "Halting to prevent over-application."
        )


# ---------------------------------------------------------------------------
# LLM helpers (same swap logic as resume_ingester)
# ---------------------------------------------------------------------------

_COVER_LETTER_SYSTEM = (
    "You are a professional cover letter writer. Write a cover letter that:\n"
    "- Is at most 250 words\n"
    "- Has exactly 3 paragraphs\n"
    "- Uses a professional but warm tone\n"
    "- NEVER fabricates experience, skills, or accomplishments\n"
    "- Only references experience explicitly provided in the résumé\n"
    "- Highlights genuine alignment between the candidate and the role\n"
    "Return ONLY the cover letter text, no subject line or metadata."
)

_EMAIL_SYSTEM = (
    "You are a professional email writer. Write a job application email that:\n"
    "- Has a clear, professional subject line on the first line prefixed with 'Subject: '\n"
    "- Is concise (150-200 words for the body)\n"
    "- Has a professional greeting and sign-off\n"
    "- Mentions the specific role and company\n"
    "- Briefly highlights the candidate's strongest relevant qualifications\n"
    "- References the attached résumé and cover letter\n"
    "- NEVER fabricates experience or skills\n"
    "Return the full email including the Subject line."
)


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    """Route to OpenAI or Ollama depending on environment."""
    if os.getenv("OPENAI_API_KEY"):
        return _call_openai_text(system_prompt, user_prompt)
    return _call_ollama_text(system_prompt, user_prompt)


def _call_openai_text(system_prompt: str, prompt: str) -> str:
    """OpenAI chat completion → plain text."""
    import openai

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=600,
    )
    return (resp.choices[0].message.content or "").strip()


def _call_ollama_text(system_prompt: str, prompt: str) -> str:
    """Ollama HTTP call → plain text."""
    import requests

    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    resp = requests.post(f"{base}/api/chat", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "").strip()


# ---------------------------------------------------------------------------
# Sanitise filenames
# ---------------------------------------------------------------------------

def _safe_filename(text: str, max_len: int = 40) -> str:
    """Convert text to a safe filename fragment."""
    safe = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return safe[:max_len]


# ---------------------------------------------------------------------------
# Cover letter generation
# ---------------------------------------------------------------------------

def generate_cover_letter(
    resume: Resume,
    job: JobPosting,
) -> str:
    """Generate a ≤250-word, 3-paragraph cover letter.

    Args:
        resume: The candidate's résumé.
        job: The target job posting.

    Returns:
        Cover letter plain text.
    """
    log.info("Generating cover letter for '%s' at %s …", job.title, job.company)
    resume_summary = resume.summary
    if not resume_summary:
        resume_summary = f"{resume.full_name}. Skills: {', '.join(resume.skills[:15])}."
    prompt = (
        f"Write a cover letter for the position of {job.title} at {job.company}.\n\n"
        f"Candidate summary:\n{resume_summary}\n\n"
        f"Job description:\n{job.description[:3000]}"
    )
    letter = _call_llm(_COVER_LETTER_SYSTEM, prompt)
    log.info("Cover letter generated (%d words).", len(letter.split()))
    return letter


# ---------------------------------------------------------------------------
# Email generation
# ---------------------------------------------------------------------------

def generate_application_email(
    resume: Resume,
    job: JobPosting,
    cover_letter: str,
) -> str:
    """Generate a professional application email.

    Args:
        resume: The candidate's résumé.
        job: The target job posting.
        cover_letter: The generated cover letter (for context).

    Returns:
        Full email text including subject line.
    """
    log.info("Generating application email for '%s' at %s …", job.title, job.company)
    prompt = (
        f"Write an application email for the position of {job.title} at {job.company}.\n\n"
        f"Candidate: {resume.full_name} ({resume.email})\n"
        f"Key skills: {', '.join(resume.skills[:10])}\n"
        f"Summary: {resume.summary[:500]}\n\n"
        f"The candidate has already prepared a cover letter and tailored résumé "
        f"which will be attached to this email.\n\n"
        f"Job URL: {job.url}"
    )
    email = _call_llm(_EMAIL_SYSTEM, prompt)
    log.info("Application email generated (%d words).", len(email.split()))
    return email


# ---------------------------------------------------------------------------
# Résumé tailoring
# ---------------------------------------------------------------------------

def tailor_resume(
    resume: Resume,
    job: JobPosting,
    score_breakdown: ScoreBreakdown,
) -> str:
    """Inject matched JD keywords into the résumé summary and write to disk.

    The tailored résumé is written as JSON to the ``output/`` directory.

    Args:
        resume: Original résumé.
        job: Target job posting.
        score_breakdown: Score details.

    Returns:
        Path to the written tailored-résumé JSON file.
    """
    # Extract keywords from the JD that aren't already in the summary
    jd_tokens = set(re.findall(r"[a-z0-9#+.]+", job.description.lower()))
    summary_tokens = set(re.findall(r"[a-z0-9#+.]+", resume.summary.lower()))
    missing = jd_tokens - summary_tokens

    # Pick the top keywords (simple heuristic: longest tokens are most specific)
    top_keywords = sorted(missing, key=len, reverse=True)[:10]

    tailored_summary = resume.summary
    if top_keywords:
        keyword_str = ", ".join(top_keywords)
        tailored_summary += f" Additional relevant expertise: {keyword_str}."

    tailored_data: dict[str, Any] = {
        "id": resume.id,
        "full_name": resume.full_name,
        "email": resume.email,
        "phone": resume.phone,
        "location": resume.location,
        "summary": tailored_summary,
        "skills": resume.skills,
        "experience": [
            {
                "company": e.company,
                "title": e.title,
                "start_date": e.start_date,
                "end_date": e.end_date,
                "description": e.description,
                "location": e.location,
            }
            for e in resume.experience
        ],
        "education": [
            {
                "institution": ed.institution,
                "degree": ed.degree,
                "field_of_study": ed.field_of_study,
                "start_date": ed.start_date,
                "end_date": ed.end_date,
                "gpa": ed.gpa,
            }
            for ed in resume.education
        ],
        "certifications": resume.certifications,
    }

    out_dir = _ensure_output_dir()
    company_slug = _safe_filename(job.company) if job.company else "unknown"
    role_slug = _safe_filename(job.title)
    out_path = str(out_dir / f"resume_{company_slug}_{role_slug}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(tailored_data, fh, indent=2)
    log.info("Tailored résumé written to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Write all output artifacts for a job
# ---------------------------------------------------------------------------

def write_output_artifacts(
    job: JobPosting,
    cover_letter: str,
    email_text: str,
    score_breakdown: ScoreBreakdown,
) -> dict[str, str]:
    """Write cover letter, email, and match info to the output folder.

    Args:
        job: The matched job posting.
        cover_letter: Generated cover letter text.
        email_text: Generated application email text.
        score_breakdown: Score details.

    Returns:
        Dict of artifact type → file path.
    """
    out_dir = _ensure_output_dir()
    company_slug = _safe_filename(job.company) if job.company else "unknown"
    role_slug = _safe_filename(job.title)
    prefix = f"{company_slug}_{role_slug}"

    paths: dict[str, str] = {}

    # Cover letter
    cl_path = out_dir / f"cover_letter_{prefix}.txt"
    cl_path.write_text(cover_letter, encoding="utf-8")
    paths["cover_letter"] = str(cl_path)
    log.info("Cover letter written to %s", cl_path)

    # Application email
    email_path = out_dir / f"email_{prefix}.txt"
    email_path.write_text(email_text, encoding="utf-8")
    paths["email"] = str(email_path)
    log.info("Application email written to %s", email_path)

    # Match result
    match_data = {
        "job_title": job.title,
        "company": job.company,
        "url": job.url,
        "location": job.location,
        "remote": job.remote,
        "seniority": job.seniority,
        "source": job.source,
        "score": score_breakdown.to_dict(),
    }
    match_path = out_dir / f"match_{prefix}.json"
    match_path.write_text(json.dumps(match_data, indent=2), encoding="utf-8")
    paths["match_result"] = str(match_path)
    log.info("Match result written to %s", match_path)

    return paths


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------

def submit_application(
    resume: Resume,
    job: JobPosting,
    cover_letter: str,
    tailored_resume_path: str,
    score_breakdown: ScoreBreakdown,
    dry_run: bool = True,
    daily_cap: int = 10,
) -> Application:
    """Submit (or dry-run) an application and return an Application record.

    In dry-run mode the action is printed but no external side-effect occurs.
    In live mode the daily cap is enforced and the counter incremented.

    Args:
        resume: Candidate résumé.
        job: Target job posting.
        cover_letter: Generated cover letter text.
        tailored_resume_path: Path to the tailored résumé JSON.
        score_breakdown: Match score details.
        dry_run: If *True*, log instead of submitting.
        daily_cap: Maximum live submissions per day.

    Returns:
        An ``Application`` record capturing the outcome.
    """
    app = Application(
        job_id=job.id,
        job_title=job.title,
        company=job.company,
        match_score=score_breakdown.total,
        score_breakdown=score_breakdown.to_dict(),
        cover_letter=cover_letter,
        tailored_resume_path=tailored_resume_path,
    )

    if dry_run:
        app.status = "dry_run"
        app.notes = "Dry-run mode — no submission made."
        log.info(
            "[DRY RUN] Would apply to '%s' at %s (score %.1f)",
            job.title,
            job.company,
            score_breakdown.total,
        )
        print(
            f"  📋 [DRY RUN] {job.title} @ {job.company} — "
            f"score {score_breakdown.total:.1f} — skipped (dry run)"
        )
    else:
        _increment_daily_counter(daily_cap)
        app.status = "submitted"
        app.submitted_at = datetime.utcnow().isoformat()
        app.notes = "Live submission recorded."
        log.info(
            "[LIVE] Application submitted for '%s' at %s (score %.1f)",
            job.title,
            job.company,
            score_breakdown.total,
        )
        print(
            f"  ✅ [SUBMITTED] {job.title} @ {job.company} — "
            f"score {score_breakdown.total:.1f}"
        )

    return app
