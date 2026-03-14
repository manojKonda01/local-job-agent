"""
logger.py — SQLite audit logger for every application attempt.

Writes to a local SQLite database (default: ``./agent_audit.db``) with a
single table ``applications`` that captures the full lifecycle of each
application event — whether it was a dry-run, approved, or rejected.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime
from typing import Optional

from schemas import Application

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Database path
# ---------------------------------------------------------------------------

_DEFAULT_DB = os.getenv("AUDIT_DB_PATH", "agent_audit.db")

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS applications (
    id              TEXT PRIMARY KEY,
    job_id          TEXT NOT NULL,
    job_title       TEXT NOT NULL,
    company         TEXT NOT NULL,
    match_score     REAL NOT NULL,
    score_breakdown TEXT NOT NULL,   -- JSON
    status          TEXT NOT NULL,
    submitted_at    TEXT,
    human_approved  INTEGER,        -- 0/1/NULL
    notes           TEXT,
    created_at      TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Logger class
# ---------------------------------------------------------------------------

class AuditLogger:
    """SQLite-backed audit logger for application events.

    Usage::

        audit = AuditLogger()          # uses default DB path
        audit.log_application(app)     # write a row
        rows = audit.query_all()       # read all rows back
    """

    def __init__(self, db_path: str = _DEFAULT_DB) -> None:
        """Initialise the logger, creating the table if it does not exist.

        Args:
            db_path: Filesystem path to the SQLite database file.
        """
        self.db_path = db_path
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_CREATE_TABLE)
        self._conn.commit()
        log.info("Audit logger initialised at %s", self.db_path)

    # ---- write ----------------------------------------------------------

    def log_application(self, app: Application) -> None:
        """Insert a single Application record into the audit log.

        Args:
            app: The Application dataclass to persist.
        """
        self._conn.execute(
            """
            INSERT OR REPLACE INTO applications
                (id, job_id, job_title, company, match_score,
                 score_breakdown, status, submitted_at,
                 human_approved, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                app.id,
                app.job_id,
                app.job_title,
                app.company,
                app.match_score,
                json.dumps(app.score_breakdown),
                app.status,
                app.submitted_at,
                (
                    int(app.human_approved)
                    if app.human_approved is not None
                    else None
                ),
                app.notes,
                app.created_at,
            ),
        )
        self._conn.commit()
        log.info(
            "Audit row written: id=%s status=%s job='%s'",
            app.id,
            app.status,
            app.job_title,
        )

    # ---- read -----------------------------------------------------------

    def query_all(self) -> list[dict]:
        """Return every row in the applications table as a list of dicts.

        Returns:
            List of dicts, one per row.
        """
        cursor = self._conn.execute(
            "SELECT * FROM applications ORDER BY created_at DESC"
        )
        return [dict(row) for row in cursor.fetchall()]

    def query_by_status(self, status: str) -> list[dict]:
        """Return rows filtered by status.

        Args:
            status: One of ``dry_run``, ``submitted``, ``rejected``, etc.

        Returns:
            List of matching dicts.
        """
        cursor = self._conn.execute(
            "SELECT * FROM applications WHERE status = ? ORDER BY created_at DESC",
            (status,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def today_submission_count(self) -> int:
        """Count how many live submissions were made today (UTC).

        Returns:
            Integer count.
        """
        today = datetime.utcnow().strftime("%Y-%m-%d")
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM applications WHERE status = 'submitted' AND created_at LIKE ?",
            (f"{today}%",),
        )
        return cursor.fetchone()[0]

    # ---- lifecycle ------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
        log.info("Audit logger closed.")
