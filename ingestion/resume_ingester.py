"""
resume_ingester.py — Parse PDF or JSON résumés into a normalised Resume dataclass.

Supports two input formats:
  • PDF  → pdfplumber text extraction → LLM structuring
  • JSON → direct load (optionally LLM-normalised)

The LLM backend is swappable: OpenAI when OPENAI_API_KEY is set, otherwise
a local Ollama instance at http://localhost:11434.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import pdfplumber
from dotenv import load_dotenv

from schemas import Education, Experience, Resume

load_dotenv()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a résumé parser. Given raw résumé text, extract the following "
    "fields and return valid JSON only — no markdown fences, no commentary:\n"
    "{\n"
    '  "full_name": "",\n'
    '  "email": "",\n'
    '  "phone": "",\n'
    '  "location": "",\n'
    '  "summary": "",\n'
    '  "skills": [],\n'
    '  "experience": [\n'
    '    {"company":"","title":"","start_date":"","end_date":"","description":"","location":""}\n'
    "  ],\n"
    '  "education": [\n'
    '    {"institution":"","degree":"","field_of_study":"","start_date":"","end_date":"","gpa":null}\n'
    "  ],\n"
    '  "certifications": []\n'
    "}\n"
    "Return ONLY the JSON object."
)


def _call_openai(text: str) -> dict[str, Any]:
    """Call the OpenAI chat-completions endpoint."""
    import openai

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": text[:12_000]},  # trim to stay within limits
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or "{}"
    return json.loads(raw)


def _call_ollama(text: str) -> dict[str, Any]:
    """Fall back to a local Ollama instance for LLM parsing."""
    import requests

    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": text[:12_000]},
        ],
        "stream": False,
        "format": "json",
    }
    resp = requests.post(f"{base}/api/chat", json=payload, timeout=120)
    resp.raise_for_status()
    raw = resp.json().get("message", {}).get("content", "{}")
    return json.loads(raw)


def _llm_parse(text: str) -> dict[str, Any]:
    """Route to OpenAI or Ollama depending on environment."""
    if os.getenv("OPENAI_API_KEY"):
        log.info("Using OpenAI for résumé parsing.")
        return _call_openai(text)
    log.info("OPENAI_API_KEY not set — falling back to local Ollama.")
    return _call_ollama(text)


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(path: str | Path) -> str:
    """Extract all text from a PDF using pdfplumber.

    Args:
        path: Filesystem path to the PDF file.

    Returns:
        Concatenated text from every page.
    """
    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    full_text = "\n".join(pages)
    log.info("Extracted %d characters from PDF %s", len(full_text), path)
    return full_text


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _build_experience(raw: list[dict[str, Any]]) -> list[Experience]:
    """Convert raw dicts to Experience dataclass instances."""
    return [
        Experience(
            company=e.get("company", ""),
            title=e.get("title", ""),
            start_date=e.get("start_date", ""),
            end_date=e.get("end_date", ""),
            description=e.get("description", ""),
            location=e.get("location", ""),
        )
        for e in raw
    ]


def _build_education(raw: list[dict[str, Any]]) -> list[Education]:
    """Convert raw dicts to Education dataclass instances."""
    return [
        Education(
            institution=e.get("institution", ""),
            degree=e.get("degree", ""),
            field_of_study=e.get("field_of_study", ""),
            start_date=e.get("start_date", ""),
            end_date=e.get("end_date", ""),
            gpa=e.get("gpa"),
        )
        for e in raw
    ]


def _dict_to_resume(data: dict[str, Any], raw_text: str = "") -> Resume:
    """Map a parsed dict (from LLM or JSON file) to a Resume dataclass."""
    return Resume(
        full_name=data.get("full_name", ""),
        email=data.get("email", ""),
        phone=data.get("phone", ""),
        location=data.get("location", ""),
        summary=data.get("summary", ""),
        skills=[s.strip() for s in data.get("skills", []) if isinstance(s, str)],
        experience=_build_experience(data.get("experience", [])),
        education=_build_education(data.get("education", [])),
        certifications=[
            c.strip() for c in data.get("certifications", []) if isinstance(c, str)
        ],
        raw_text=raw_text or data.get("raw_text", ""),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_resume(path: str | Path) -> Resume:
    """Ingest a résumé from PDF or JSON and return a normalised Resume.

    Args:
        path: Path to a ``.pdf`` or ``.json`` file.

    Returns:
        A fully populated Resume dataclass.

    Raises:
        ValueError: If the file extension is not ``.pdf`` or ``.json``.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        raw_text = extract_text_from_pdf(path)
        parsed = _llm_parse(raw_text)
        resume = _dict_to_resume(parsed, raw_text=raw_text)
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # If the JSON is already structured, use it directly; otherwise LLM-parse
        if "full_name" in data:
            resume = _dict_to_resume(data)
        else:
            raw_text = json.dumps(data, indent=2)
            parsed = _llm_parse(raw_text)
            resume = _dict_to_resume(parsed, raw_text=raw_text)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Use .pdf or .json")

    log.info("Ingested résumé for %s (%s)", resume.full_name, resume.email)
    return resume
