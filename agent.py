#!/usr/bin/env python3
"""
agent.py — Main orchestration loop for the autonomous job-application agent.

Entry point usage::

    # Auto-detect resume from input/ folder:
    python agent.py --dry-run --threshold 40

    # Or specify a custom path:
    python agent.py --resume path/to/resume.json --dry-run --threshold 68

The agent will:
  1. Check the consent environment variable.
  2. Load and normalise the résumé (from input/ by default).
  3. Fetch job postings from all configured RSS feeds.
  4. Score every posting against the résumé.
  5. For each posting above the threshold:
       a. Generate a cover letter.
       b. Tailor the résumé.
       c. Generate an application email.
       d. Write all artifacts to output/.
       e. Pass the safety gate (HITL when live).
       f. Submit or log a dry-run.
       g. Write an audit row.
  6. Write a match results summary to output/.
  7. Print a summary table.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from application.pipeline import (
    generate_application_email,
    generate_cover_letter,
    submit_application,
    tailor_resume,
    write_output_artifacts,
)
from ingestion.job_ingester import fetch_jobs
from ingestion.resume_ingester import ingest_resume
from matching.engine import score_and_filter
from observability.logger import AuditLogger
from safety.controls import check_consent, check_kill_switch, human_approval_gate
from schemas import Application

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "input"
OUTPUT_DIR = PROJECT_DIR / "output"

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("agent")


# ---------------------------------------------------------------------------
# Input auto-detection
# ---------------------------------------------------------------------------

def _find_resume() -> Path:
    """Auto-detect a résumé file in the input/ folder.

    Looks for resume.pdf, resume.json, or any .pdf/.json file.

    Raises:
        FileNotFoundError: If no résumé is found.
    """
    INPUT_DIR.mkdir(exist_ok=True)

    # Priority order
    for name in ["resume.pdf", "resume.json"]:
        candidate = INPUT_DIR / name
        if candidate.exists():
            return candidate

    # Fall back to any pdf or json
    for ext in ("*.pdf", "*.json"):
        matches = list(INPUT_DIR.glob(ext))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"No résumé found in {INPUT_DIR}/. "
        "Place resume.pdf or resume.json in the input/ folder, "
        "or use --resume <path>."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Autonomous job-application agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to résumé file (.pdf or .json). "
        "If omitted, auto-detects from input/ folder.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print actions instead of submitting (default: True).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=65.0,
        help="Minimum match score to proceed with an application (0-100).",
    )
    parser.add_argument(
        "--daily-cap",
        type=int,
        default=10,
        help="Maximum live submissions per day.",
    )
    parser.add_argument(
        "--per-source-cap",
        type=int,
        default=50,
        help="Maximum postings to fetch per RSS source.",
    )
    parser.add_argument(
        "--db",
        default="agent_audit.db",
        help="Path to the SQLite audit database.",
    )
    return parser


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _print_summary(applications: list[Application]) -> None:
    """Print a formatted summary table of all application attempts."""
    if not applications:
        print("\nNo applications processed in this run.")
        return

    print("\n" + "=" * 88)
    print(f"  {'Job Title':<30} {'Company':<20} {'Score':>6} {'Status':<12}")
    print("-" * 88)
    for app in applications:
        title = (app.job_title[:28] + "…") if len(app.job_title) > 28 else app.job_title
        company = (app.company[:18] + "…") if len(app.company) > 18 else app.company
        print(f"  {title:<30} {company:<20} {app.match_score:>6.1f} {app.status:<12}")
    print("=" * 88)
    print(f"  Total: {len(applications)} application(s)\n")


def _write_results_summary(
    applications: list[Application],
    matches: list,
) -> None:
    """Write a match results summary JSON to the output folder."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    results = []
    for app in applications:
        results.append({
            "job_title": app.job_title,
            "company": app.company,
            "match_score": round(app.match_score, 2),
            "score_breakdown": app.score_breakdown,
            "status": app.status,
            "cover_letter_generated": bool(app.cover_letter),
            "tailored_resume_path": app.tailored_resume_path,
            "created_at": app.created_at,
        })

    summary_path = OUTPUT_DIR / "match_results_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Match results summary written to %s", summary_path)
    print(f"\n📁 All output files written to: {OUTPUT_DIR}/")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the full agent pipeline."""
    parser = _build_parser()
    args = parser.parse_args()

    # ---- 1. Consent gate ------------------------------------------------
    log.info("Step 1/7: Checking consent gate …")
    check_consent()

    # ---- 2. Load résumé -------------------------------------------------
    if args.resume:
        resume_path = Path(args.resume)
    else:
        resume_path = _find_resume()
    log.info("Step 2/7: Loading résumé from %s …", resume_path)
    resume = ingest_resume(str(resume_path))
    print(f"\n👤 Résumé loaded: {resume.full_name} ({resume.email})")
    print(f"   Source: {resume_path}")

    # ---- 3. Fetch RSS feeds ---------------------------------------------
    log.info("Step 3/7: Fetching job postings …")
    postings = fetch_jobs(per_source_cap=args.per_source_cap)
    print(f"📡 Fetched {len(postings)} unique job postings.\n")

    if not postings:
        print("No postings found. Exiting.")
        return

    # ---- 4. Score every posting -----------------------------------------
    log.info("Step 4/7: Scoring postings (threshold=%.1f) …", args.threshold)
    matches = score_and_filter(resume, postings, threshold=args.threshold)
    print(f"🎯 {len(matches)} posting(s) above threshold {args.threshold}.\n")

    # ---- 5. Application pipeline ----------------------------------------
    log.info("Step 5/7: Running application pipeline …")
    OUTPUT_DIR.mkdir(exist_ok=True)
    audit = AuditLogger(db_path=args.db)
    applications: list[Application] = []

    for job, breakdown in matches:
        # Kill switch check at the top of every iteration
        check_kill_switch()

        try:
            # a. Cover letter
            cover_letter = generate_cover_letter(resume, job)

            # b. Tailor résumé
            tailored_path = tailor_resume(resume, job, breakdown)

            # c. Application email
            email_text = generate_application_email(resume, job, cover_letter)

            # d. Write all output artifacts
            artifact_paths = write_output_artifacts(
                job, cover_letter, email_text, breakdown
            )
            print(f"\n  📂 Output for: {job.title} @ {job.company}")
            for artifact_type, path in artifact_paths.items():
                print(f"     • {artifact_type}: {Path(path).name}")
            print(f"     • tailored_resume: {Path(tailored_path).name}")

            # e. Safety gate (HITL when live)
            approved = human_approval_gate(
                job, breakdown, cover_letter, dry_run=args.dry_run
            )
            if not approved:
                app = Application(
                    job_id=job.id,
                    job_title=job.title,
                    company=job.company,
                    match_score=breakdown.total,
                    score_breakdown=breakdown.to_dict(),
                    status="rejected",
                    human_approved=False,
                    notes="Rejected by human operator.",
                    cover_letter=cover_letter,
                    tailored_resume_path=tailored_path,
                )
                audit.log_application(app)
                applications.append(app)
                continue

            # f. Submit or dry-run
            app = submit_application(
                resume=resume,
                job=job,
                cover_letter=cover_letter,
                tailored_resume_path=tailored_path,
                score_breakdown=breakdown,
                dry_run=args.dry_run,
                daily_cap=args.daily_cap,
            )
            app.human_approved = approved

            # g. Audit row
            audit.log_application(app)
            applications.append(app)

        except RuntimeError as exc:
            log.error("Pipeline halted: %s", exc)
            print(f"\n⛔ {exc}")
            break
        except Exception as exc:
            log.exception("Error processing '%s': %s", job.title, exc)
            app = Application(
                job_id=job.id,
                job_title=job.title,
                company=job.company,
                match_score=breakdown.total,
                score_breakdown=breakdown.to_dict(),
                status="error",
                notes=str(exc),
            )
            audit.log_application(app)
            applications.append(app)

    audit.close()

    # ---- 6. Write results summary ---------------------------------------
    log.info("Step 6/7: Writing results summary …")
    _write_results_summary(applications, matches)

    # ---- 7. Summary table -----------------------------------------------
    log.info("Step 7/7: Printing summary …")
    _print_summary(applications)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
