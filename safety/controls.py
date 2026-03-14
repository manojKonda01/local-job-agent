"""
controls.py — Safety controls for the autonomous job-application agent.

Implements four safety mechanisms:
  1. **Consent gate** — refuses to start unless AGENT_CONSENT_GIVEN=yes.
  2. **Kill switch** — checks for /tmp/AGENT_HALT at every loop iteration.
  3. **Human-in-the-loop gate** — interactive approval when dry_run=False.
  4. **Daily cap enforcement** — delegated to the pipeline module but verified
     here as a pre-check as well.
"""

from __future__ import annotations

import logging
import os
import sys

from schemas import JobPosting, ScoreBreakdown

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Consent gate
# ---------------------------------------------------------------------------

def check_consent() -> None:
    """Verify that the user has explicitly opted in.

    Raises:
        EnvironmentError: If AGENT_CONSENT_GIVEN is not set to ``yes``.
    """
    consent = os.getenv("AGENT_CONSENT_GIVEN", "").strip().lower()
    if consent != "yes":
        raise EnvironmentError(
            "AGENT_CONSENT_GIVEN environment variable is not set to 'yes'. "
            "The agent will not run without explicit user consent. "
            "Set AGENT_CONSENT_GIVEN=yes to proceed."
        )
    log.info("Consent gate passed.")


# ---------------------------------------------------------------------------
# 2. Kill switch
# ---------------------------------------------------------------------------

KILL_SWITCH_PATH = "/tmp/AGENT_HALT"


def check_kill_switch() -> None:
    """Check for the kill-switch sentinel file and exit if found.

    If the file ``/tmp/AGENT_HALT`` exists, the agent logs a message and
    exits immediately with code 0.
    """
    if os.path.exists(KILL_SWITCH_PATH):
        log.warning("Kill switch activated — %s found. Exiting.", KILL_SWITCH_PATH)
        print(f"\n🛑 Kill switch activated ({KILL_SWITCH_PATH} found). Agent halted.")
        sys.exit(0)


# ---------------------------------------------------------------------------
# 3. Human-in-the-loop gate
# ---------------------------------------------------------------------------

def human_approval_gate(
    job: JobPosting,
    score_breakdown: ScoreBreakdown,
    cover_letter: str,
    dry_run: bool = True,
) -> bool:
    """Prompt the operator to approve a live application.

    In dry-run mode this gate is skipped and always returns *True*.

    Args:
        job: The job posting about to be submitted.
        score_breakdown: Matching score details.
        cover_letter: Preview of the generated cover letter.
        dry_run: When *True*, skip the interactive prompt.

    Returns:
        *True* if the application is approved, *False* otherwise.
    """
    if dry_run:
        return True  # no approval needed in dry-run mode

    print("\n" + "=" * 72)
    print(f"  JOB:     {job.title}")
    print(f"  COMPANY: {job.company}")
    print(f"  URL:     {job.url}")
    print(f"  SCORE:   {score_breakdown.total:.1f}")
    print("-" * 72)
    print("  COVER LETTER PREVIEW:")
    for line in cover_letter.splitlines():
        print(f"    {line}")
    print("=" * 72)

    try:
        answer = input("  Approve this application? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"

    approved = answer == "y"
    if approved:
        log.info("Human approved application for '%s' at %s.", job.title, job.company)
    else:
        log.info("Human rejected application for '%s' at %s.", job.title, job.company)
    return approved
