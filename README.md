# 🤖 Autonomous Job Application Agent

A modular, safety-first Python agent that autonomously discovers remote job postings, scores them against your résumé, generates tailored cover letters, and (optionally) submits applications — all while maintaining a full SQLite audit trail.

---

## Features

| Capability | Details |
|---|---|
| **Résumé ingestion** | PDF (pdfplumber) and JSON; LLM-normalised into structured data |
| **Job feed ingestion** | RSS feeds (We Work Remotely, RemoteOK) with rate limiting & dedup |
| **NLP matching** | 5-component weighted score (semantic similarity, skill overlap, seniority fit, location match, ATS keywords) |
| **Cover letter generation** | LLM-powered, ≤250 words, 3 paragraphs, zero fabrication policy |
| **Résumé tailoring** | Automatic JD keyword injection into summary |
| **Safety controls** | Consent gate, kill switch, human-in-the-loop approval, daily cap |
| **Audit logging** | Every attempt logged to SQLite with full score breakdown |
| **LLM flexibility** | OpenAI (gpt-4o-mini) or local Ollama — auto-detected from env vars |

---

## Quick Start

### 1. Clone & set up a virtual environment

```bash
git clone <repo-url> && cd job-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env — you must set AGENT_CONSENT_GIVEN=yes to run the agent.
# If you have an OpenAI API key, add it here. Otherwise, the agent will gracefully fall back to a local Ollama instance (llama3).
```

### 3. Add your résumé
Create an `input/` folder in the project root and drop your résumé in there as `resume.pdf` or `resume.json`. The agent will automatically find it!

```bash
mkdir input
cp /path/to/my/resume.pdf input/
```

### 4. Run your first test (Dry-Run Mode)

We always recommend running a dry-run first to see what jobs the agent finds without actually submitting anything:

```bash
AGENT_CONSENT_GIVEN=yes python agent.py --dry-run --threshold 65
```

### 5. Check your output!
All generated files will appear beautifully organized in an `output/` folder. For every job matched, you'll get:
- A tailored **résumé** (`.json`)
- A custom **cover letter** (`.txt`)
- A ready-to-send **email application** (`.txt`)
- A full **match scoring breakdown** (`.json`)
- Plus, an overall `match_results_summary.json` for the whole run.

### 6. Run for real (Live Mode)

When you're ready to start applying:

```bash
AGENT_CONSENT_GIVEN=yes python agent.py --threshold 70 --daily-cap 5
```

In live mode, the agent prints each job's details and cover letter preview, then respectfully asks **"Approve? [y/N]"** before officially submitting.

---

## CLI Reference

```
python agent.py --help
```

| Flag | Default | Description |
|---|---|---|
| `--resume` | *Auto-detected* | Path to résumé file. If omitted, it looks in the `input/` folder. |
| `--dry-run` | `False` | Try it out safely; write outputs but skip submission. |
| `--threshold` | `65.0` | Minimum match score (0-100) required to apply. |
| `--daily-cap` | `10` | Keep things sane: max live submissions per day. |
| `--per-source-cap` | `50` | Max postings fetched per RSS feed. |
| `--db` | `agent_audit.db` | Where your SQLite audit log lives. |

---

## Kill Switch

To **immediately stop** the agent at any point:

```bash
touch /tmp/AGENT_HALT
```

The agent routinely checks for this file at the top of every loop iteration and will exit gracefully with code 0. To resume operation later:

```bash
rm /tmp/AGENT_HALT
```

---

## Adding New RSS Feed Sources

Edit `ingestion/job_ingester.py` and append to the `DEFAULT_FEEDS` list:

```python
DEFAULT_FEEDS: list[dict[str, str]] = [
    # existing feeds …
    {
        "name": "my_new_source",
        "url": "https://example.com/jobs.rss",
    },
]
```

The agent automatically handles deduplication, rate limiting, and polite crawl delays for any new source you add.

---

## SQLite Audit Log

Every application attempt is recorded securely in the `applications` table.

### Query examples

```bash
# Open the audit database
sqlite3 agent_audit.db
```

```sql
-- All applications from today
SELECT job_title, company, match_score, status
FROM applications
WHERE created_at LIKE '2025-01-%'
ORDER BY match_score DESC;

-- Count submissions by status
SELECT status, COUNT(*) as count
FROM applications
GROUP BY status;

-- Top 10 highest-scoring matches
SELECT job_title, company, match_score, status
FROM applications
ORDER BY match_score DESC
LIMIT 10;

-- Full score breakdown for a specific application
SELECT job_title, company, score_breakdown
FROM applications
WHERE id = '<application-id>';

-- Daily submission count (safety check)
SELECT DATE(created_at) as day, COUNT(*) as submissions
FROM applications
WHERE status = 'submitted'
GROUP BY day;
```

---

## Project Structure

```
job-agent/
├── agent.py                    # Main orchestration loop & CLI
├── schemas.py                  # Dataclasses: Resume, JobPosting, Application
├── input/                      # 📥 Drop your resume.pdf or resume.json here
├── output/                     # 📤 All generated cover letters, emails, and tailored resumes land here!
├── ingestion/
│   ├── resume_ingester.py      # PDF + JSON → normalised Resume
│   └── job_ingester.py         # RSS feed fetcher with rate limiting
├── matching/
│   └── engine.py               # NLP scoring engine (sentence-transformers)
├── application/
│   └── pipeline.py             # Cover letter/email gen, résumé tailoring, submission
├── safety/
│   └── controls.py             # Consent gate, kill switch, HITL, daily cap
├── observability/
│   └── logger.py               # SQLite audit logger
├── requirements.txt
├── .env.example
└── README.md
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `AGENT_CONSENT_GIVEN` | ✅ | — | Must be `yes` for the agent to start |
| `OPENAI_API_KEY` | ❌ | — | OpenAI API key; if unset, uses Ollama |
| `OPENAI_MODEL` | ❌ | `gpt-4o-mini` | OpenAI model to use |
| `OLLAMA_BASE_URL` | ❌ | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | ❌ | `llama3` | Ollama model name |
| `AUDIT_DB_PATH` | ❌ | `agent_audit.db` | SQLite database path |

---

## Safety Architecture

1. **Consent gate** — The agent refuses to start unless `AGENT_CONSENT_GIVEN=yes`.
2. **Kill switch** — Drop `/tmp/AGENT_HALT` to stop the agent immediately.
3. **Human-in-the-loop** — In live mode, every application requires explicit `y` approval.
4. **Daily cap** — Raises `RuntimeError` if the configured daily limit is exceeded.
5. **No browser automation** — No Selenium, no Playwright, no ToS-violating scraping.
6. **No fabrication** — The cover letter prompt strictly prohibits inventing experience.

---

## License

MIT
