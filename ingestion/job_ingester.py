"""
job_ingester.py — Fetch job postings from public RSS feeds.

Supported sources (out of the box):
  • We Work Remotely  (weworkremotely.com)
  • RemoteOK           (remoteok.com)

Behaviour:
  • Per-source rate cap (default 50 postings each).
  • 2-second polite crawl delay between sources.
  • Deduplication by SHA-256(title + url).
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
import time
from typing import Any

import feedparser

from schemas import JobPosting

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default RSS feed registry — extend by adding entries here.
# ---------------------------------------------------------------------------

DEFAULT_FEEDS: list[dict[str, str]] = [
    {
        "name": "weworkremotely",
        "url": "https://weworkremotely.com/categories/remote-programming-jobs.rss",
    },
    {
        "name": "remoteok",
        "url": "https://remoteok.com/remote-jobs.rss",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dedup_hash(title: str, url: str) -> str:
    """SHA-256 hash of (title + url) for deduplication."""
    return hashlib.sha256(f"{title.strip().lower()}|{url.strip().lower()}".encode()).hexdigest()


def _strip_html(text: str) -> str:
    """Naively strip HTML tags and decode entities."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


_SENIORITY_KEYWORDS: dict[str, list[str]] = {
    "junior": ["junior", "jr", "entry level", "entry-level", "associate", "intern"],
    "mid": ["mid", "mid-level", "mid level", "intermediate"],
    "senior": ["senior", "sr", "staff"],
    "lead": ["lead", "principal", "architect", "head of", "director"],
}


def _infer_seniority(title: str, description: str) -> str:
    """Best-effort seniority inference from title and description text."""
    combined = f"{title} {description}".lower()
    for level, keywords in _SENIORITY_KEYWORDS.items():
        if any(kw in combined for kw in keywords):
            return level
    return "mid"  # default assumption


def _infer_remote(title: str, description: str, location: str) -> bool:
    """Best-effort remote flag inference."""
    combined = f"{title} {description} {location}".lower()
    return any(kw in combined for kw in ["remote", "anywhere", "distributed", "work from home"])


# ---------------------------------------------------------------------------
# Parsing a single feed
# ---------------------------------------------------------------------------

def _parse_feed(
    feed_url: str,
    source_name: str,
    max_entries: int = 50,
) -> list[JobPosting]:
    """Parse an RSS feed and return up to *max_entries* JobPosting objects.

    Args:
        feed_url: URL of the RSS feed.
        source_name: Human-readable source name for provenance.
        max_entries: Maximum number of entries to consume from the feed.

    Returns:
        List of JobPosting dataclass instances.
    """
    log.info("Fetching feed %s (%s) …", source_name, feed_url)
    parsed = feedparser.parse(feed_url)

    if parsed.bozo and parsed.bozo_exception:
        log.warning("Feed parse warning for %s: %s", source_name, parsed.bozo_exception)

    postings: list[JobPosting] = []
    for entry in parsed.entries[:max_entries]:
        title = entry.get("title", "").strip()
        link = entry.get("link", "").strip()
        if not title or not link:
            continue

        raw_desc = entry.get("summary", "") or entry.get("description", "")
        description = _strip_html(raw_desc)

        # Some feeds embed company in the title (e.g. "Company: Role")
        company = ""
        if ":" in title:
            parts = title.split(":", 1)
            company = parts[0].strip()
            title = parts[1].strip() if len(parts) > 1 else title

        location = entry.get("location", "") or ""
        date_posted = entry.get("published", "") or entry.get("updated", "") or ""

        posting = JobPosting(
            title=title,
            company=company,
            description=description,
            url=link,
            location=location,
            remote=_infer_remote(title, description, location),
            seniority=_infer_seniority(title, description),
            date_posted=date_posted,
            source=source_name,
            dedup_hash=_dedup_hash(title, link),
        )
        postings.append(posting)

    log.info("Parsed %d postings from %s", len(postings), source_name)
    return postings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_jobs(
    feeds: list[dict[str, str]] | None = None,
    per_source_cap: int = 50,
    crawl_delay: float = 2.0,
) -> list[JobPosting]:
    """Fetch job postings from all configured RSS feeds.

    Args:
        feeds: List of ``{"name": ..., "url": ...}`` dicts.  Falls back to
            ``DEFAULT_FEEDS`` when *None*.
        per_source_cap: Maximum postings to consume per feed.
        crawl_delay: Seconds to wait between sources (politeness).

    Returns:
        Deduplicated list of JobPosting instances.
    """
    feeds = feeds or DEFAULT_FEEDS
    all_postings: list[JobPosting] = []
    seen_hashes: set[str] = set()

    for idx, feed in enumerate(feeds):
        name = feed.get("name", f"feed_{idx}")
        url = feed.get("url", "")
        if not url:
            log.warning("Skipping feed %s — no URL", name)
            continue

        batch = _parse_feed(url, name, max_entries=per_source_cap)
        for posting in batch:
            if posting.dedup_hash not in seen_hashes:
                seen_hashes.add(posting.dedup_hash)
                all_postings.append(posting)
            else:
                log.debug("Duplicate skipped: %s", posting.title)

        # Polite crawl delay between sources (skip after the last one)
        if idx < len(feeds) - 1:
            log.info("Crawl delay %.1fs …", crawl_delay)
            time.sleep(crawl_delay)

    log.info("Total unique postings fetched: %d", len(all_postings))
    return all_postings
