import asyncio
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd
import yaml
from groq import AsyncGroq
from jobspy import scrape_jobs
from pydantic import BaseModel

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

DB_PATH = "jobs.db"
GROQ_MODEL = "openai/gpt-oss-20b"
MAX_SCORES_PER_RUN = 25
ALERT_THRESHOLD = 75

# JobSpy search queries targeting UK & Remote CV / AI / Robotics roles
JOBSPY_SEARCHES = [
    {"search_term": "Computer Vision Engineer", "location": "United Kingdom"},
    {"search_term": "Machine Learning Engineer", "location": "United Kingdom"},
    {"search_term": "AI Engineer", "location": "United Kingdom"},
    {"search_term": "Robotics Perception Engineer", "location": "United Kingdom"},
]


class CompanyTarget(BaseModel):
    name: str
    ats: Literal["greenhouse", "lever", "ashby", "workable"]
    slug: str


class JobPosting(BaseModel):
    id: str
    source: str
    company: str
    title: str
    location: str
    url: str
    description: str


class JobEvaluation(BaseModel):
    score: int
    region: Literal["UK", "EU", "US", "Remote", "Global/Other"]
    match_summary: str
    matched_skills: list[str]
    missing_gaps: list[str]
    red_flags: list[str]


FALLBACK_CV = """
Bharath Reddy Mohan — Belfast, UK (Open to UK hybrid/relocation & Global/Remote).
Education: MSc Artificial Intelligence, Ulster University (Jan 2026 – May 2027).
Experience: 6 years technical experience (3D pipelines, Unity, procedural 3D environments, shaders, synthetic datasets, pipeline automation).
Stack: Python 3.12, PyTorch, NumPy, Scikit-learn, OpenCV, ONNX/WASM edge inference, Grad-CAM XAI, LangGraph, LangChain, FastAPI, Docker, PostgreSQL, AWS (EC2, Lambda, DynamoDB, RDS).
Projects: Cutis Derm AI (multi-spectral skin lesion VLM/XAI diagnostic app), Multi-Robot Hospital Hazard Detection (ROS & Gazebo Bug2 state machine), LedgerVi (LangGraph multi-agent auditing), OASIS Alzheimer's MRI research.
"""


def load_candidate_cv() -> str:
    if Path("cv.txt").exists():
        text = Path("cv.txt").read_text(encoding="utf-8").strip()
        if text:
            print("Loaded candidate CV from cv.txt")
            return text[:4500]
    if Path("cv.pdf").exists() and PdfReader is not None:
        reader = PdfReader("cv.pdf")
        text = "\n".join(p.extract_text() or "" for p in reader.pages).strip()
        if text:
            print("Loaded candidate CV from cv.pdf")
            return text[:4500]
    print("Using built-in candidate CV profile.")
    return FALLBACK_CV


def init_db(db_path: str = DB_PATH) -> tuple[sqlite3.Connection, bool]:
    is_first_run = not Path(db_path).exists()
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS seen_jobs (
            job_id TEXT PRIMARY KEY,
            source TEXT DEFAULT 'ats',
            company TEXT,
            title TEXT,
            location TEXT DEFAULT 'Unknown',
            region TEXT DEFAULT 'UK',
            score INTEGER,
            uk_ok INTEGER DEFAULT 1,
            match_summary TEXT DEFAULT '',
            matched_skills TEXT DEFAULT '[]',
            missing_gaps TEXT DEFAULT '[]',
            red_flags TEXT DEFAULT '[]',
            is_active INTEGER DEFAULT 1,
            url TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(seen_jobs)").fetchall()}
    migrations = {
        "source": "TEXT DEFAULT 'ats'",
        "location": "TEXT DEFAULT 'Unknown'",
        "region": "TEXT DEFAULT 'UK'",
        "match_summary": "TEXT DEFAULT ''",
        "matched_skills": "TEXT DEFAULT '[]'",
        "missing_gaps": "TEXT DEFAULT '[]'",
        "red_flags": "TEXT DEFAULT '[]'",
        "is_active": "INTEGER DEFAULT 1",
    }
    for col, col_def in migrations.items():
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE seen_jobs ADD COLUMN {col} {col_def}")
    conn.commit()
    return conn, is_first_run


# --- Deterministic Filters ---
TITLE_INCLUDE = re.compile(
    r"(computer vision|vision|machine learning|ml\b|ai\b|artificial intelligence|deep learning|"
    r"perception|imaging|robotics|multimodal|vlm|research engineer|applied scientist|3d|simulation)",
    re.IGNORECASE,
)
TITLE_EXCLUDE = re.compile(
    r"(director|vp\b|vice president|head of|intern\b|recruiter|sales|account|legal|clinical specialist|"
    r"people partner|designer|product manager|marketing|staff\b|principal\b|tech lead|manager)",
    re.IGNORECASE,
)

# Deterministic UK Security Clearance filter (SC, DV, BPSS, NATO, Eyes Only, British Citizen only)
CLEARANCE_EXCLUDE = re.compile(
    r"(\bsc\s*clearance\b|\bdv\s*clearance\b|\bdeveloped vetting\b|\bsecurity\s+cleared\b|"
    r"\bsecurity\s+clearance\b|\beligible\s+for\s+(uk\s+)?security\s+clearance\b|"
    r"\bmust\s+hold\s+(active\s+)?(sc|dv)\b|\bsole\s+uk\s+national\b|\bbritish\s+citizenship\s+required\b|"
    r"\bmod\s+clearance\b|\bnato\s+secret\b|\buk\s+eyes\s+only\b)",
    re.IGNORECASE,
)

US_LOC_RE = re.compile(
    r"\b(united states|usa|u\.s\.|california|san francisco|mountain view|palo alto|sunnyvale|"
    r"menlo park|new york|nyc|seattle|austin|boston|chicago|los angeles|texas|massachusetts|"
    r"washington, dc|,\s*(ca|ny|wa|tx|ma|il|co|ga|va|nc|pa|nj))\b",
    re.IGNORECASE,
)
UK_LOC_RE = re.compile(
    r"\b(united kingdom|uk\b|u\.k\.|london|belfast|cambridge|oxford|edinburgh|manchester|"
    r"bristol|england|scotland|wales|northern ireland)\b",
    re.IGNORECASE,
)


def passes_title_filter(title: str) -> bool:
    return bool(TITLE_INCLUDE.search(title)) and not bool(TITLE_EXCLUDE.search(title))


def requires_security_clearance(job: JobPosting) -> bool:
    blob = f"{job.title}\n{job.description}"
    return bool(CLEARANCE_EXCLUDE.search(blob))


def normalize_region(location: str, llm_region: str) -> str:
    loc = location or ""
    if US_LOC_RE.search(loc) and not UK_LOC_RE.search(loc):
        return "US"
    if UK_LOC_RE.search(loc) and not US_LOC_RE.search(loc):
        return "UK"
    if "remote" in loc.lower() and not US_LOC_RE.search(loc):
        return "Remote"
    return llm_region


# --- Ingestion 1: python-jobspy (LinkedIn / Indeed / Glassdoor) ---
def fetch_jobspy_jobs() -> list[JobPosting]:
    collected: list[JobPosting] = []
    seen_urls: set[str] = set()

    for query in JOBSPY_SEARCHES:
        try:
            df = scrape_jobs(
                site_name=["indeed", "linkedin", "glassdoor"],
                search_term=query["search_term"],
                location=query["location"],
                results_wanted=15,
                hours_old=72,
                country_indeed="UK",
                linkedin_fetch_description=True,
                verbose=0,
            )
            if df is None or df.empty:
                continue

            for _, row in df.iterrows():
                url = str(row.get("job_url") or "").strip()
                title = str(row.get("title") or "").strip()
                company = str(row.get("company") or "Unknown").strip()
                if not url or not title or url in seen_urls:
                    continue
                seen_urls.add(url)

                raw_loc = str(row.get("location") or "United Kingdom").strip()
                if raw_loc.lower() in ("nan", "none", ""):
                    raw_loc = "United Kingdom"

                desc = str(row.get("description") or "")
                if desc.lower() == "nan":
                    desc = ""

                site = str(row.get("site") or "jobspy").lower()
                uid = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]

                collected.append(JobPosting(
                    id=f"js_{uid}",
                    source=site,
                    company=company,
                    title=title,
                    location=raw_loc,
                    url=url,
                    description=desc[:3200],
                ))
        except Exception as e:
            print(f"[WARN] JobSpy query '{query['search_term']}' failed: {e}")

    print(f"[JOBSPY] Fetched {len(collected)} unique listings across LinkedIn/Indeed/Glassdoor.")
    return collected


# --- Ingestion 2: Direct ATS JSON Feeds (Greenhouse / Lever / Ashby / Workable) ---
async def fetch_company_jobs(client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
    jobs: list[JobPosting] = []
    try:
        if target.ats == "greenhouse":
            r = await client.get(f"https://boards-api.greenhouse.io/v1/boards/{target.slug}/jobs?content=true")
            if r.status_code == 404:
                print(f"[SKIP] {target.name}: '{target.slug}' not on Greenhouse")
                return []
            r.raise_for_status()
            for item in r.json().get("jobs", []):
                jobs.append(JobPosting(
                    id=f"gh_{item['id']}",
                    source="greenhouse",
                    company=target.name,
                    title=item["title"],
                    location=item.get("location", {}).get("name", "Unknown"),
                    url=item["absolute_url"],
                    description=item.get("content", "")[:3200],
                ))

        elif target.ats == "lever":
            r = await client.get(f"https://api.lever.co/v0/postings/{target.slug}?mode=json")
            if r.status_code == 404:
                print(f"[SKIP] {target.name}: '{target.slug}' not on Lever")
                return []
            r.raise_for_status()
            for item in r.json():
                jobs.append(JobPosting(
                    id=f"lv_{item['id']}",
                    source="lever",
                    company=target.name,
                    title=item["text"],
                    location=item.get("categories", {}).get("location", "Unknown"),
                    url=item["hostedUrl"],
                    description=item.get("descriptionPlain", "")[:3200],
                ))

        elif target.ats == "ashby":
            r = await client.get(f"https://api.ashbyhq.com/posting-api/job-board/{target.slug}")
            if r.status_code == 404:
                print(f"[SKIP] {target.name}: '{target.slug}' not on Ashby")
                return []
            r.raise_for_status()
            for item in r.json().get("jobs", []):
                jobs.append(JobPosting(
                    id=f"ab_{item['id']}",
                    source="ashby",
                    company=target.name,
                    title=item["title"],
                    location=item.get("location", "Unknown"),
                    url=item["jobUrl"],
                    description=item.get("descriptionPlain", "")[:3200],
                ))

        elif target.ats == "workable":
            r = await client.get(f"https://apply.workable.com/api/v1/widget/accounts/{target.slug}")
            if r.status_code == 404:
                print(f"[SKIP] {target.name}: '{target.slug}' not on Workable")
                return []
            r.raise_for_status()
            for item in r.json().get("jobs", []):
                loc = ", ".join(filter(None, [item.get("city"), item.get("country")])) or "Unknown"
                jobs.append(JobPosting(
                    id=f"wk_{item['shortcode']}",
                    source="workable",
                    company=target.name,
                    title=item["title"],
                    location=loc,
                    url=item["url"],
                    description=f"{item.get('department', '')} | {loc} | {item.get('employment_type', '')}",
                ))
    except Exception as e:
        print(f"[WARN] Failed fetching {target.name} ({target.ats}): {e}")
    return jobs


# --- Database Persistence ---
def needs_scoring(conn: sqlite3.Connection, job_id: str) -> bool:
    row = conn.execute(
        "SELECT score, match_summary FROM seen_jobs WHERE job_id = ?", (job_id,)
    ).fetchone()
    if row is None:
        return True
    return row[0] > 0 and not row[1]


def save_job_eval(conn: sqlite3.Connection, job: JobPosting, eval_res: JobEvaluation):
    true_region = normalize_region(job.location, eval_res.region)
    uk_ok = 1 if true_region in ("UK", "Remote") else 0
    conn.execute("""
        INSERT INTO seen_jobs (
            job_id, source, company, title, location, region, score, uk_ok,
            match_summary, matched_skills, missing_gaps, red_flags, is_active, url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
        ON CONFLICT(job_id) DO UPDATE SET
            source=excluded.source,
            location=excluded.location,
            region=excluded.region,
            score=excluded.score,
            uk_ok=excluded.uk_ok,
            match_summary=excluded.match_summary,
            matched_skills=excluded.matched_skills,
            missing_gaps=excluded.missing_gaps,
            red_flags=excluded.red_flags,
            is_active=1,
            url=excluded.url
    """, (
        job.id, job.source, job.company, job.title, job.location, true_region,
        eval_res.score, uk_ok, eval_res.match_summary,
        json.dumps(eval_res.matched_skills),
        json.dumps(eval_res.missing_gaps),
        json.dumps(eval_res.red_flags),
        job.url,
    ))
    conn.commit()


def mark_filtered_out(conn: sqlite3.Connection, job: JobPosting, reason: str = ""):
    conn.execute("""
        INSERT OR IGNORE INTO seen_jobs (job_id, source, company, title, location, score, match_summary, is_active, url)
        VALUES (?, ?, ?, ?, ?, 0, ?, 1, ?)
    """, (job.id, job.source, job.company, job.title, job.location, reason, job.url))
    conn.commit()


# --- Groq CV Scoring ---
async def score_job(groq_client: AsyncGroq, cv_text: str, job: JobPosting) -> JobEvaluation:
    prompt = f"""
Audit how well this candidate's CV fits the job posting. Give a +7 priority boost for UK or UK-friendly Remote roles (candidate is based in Belfast, UK).
If the role explicitly requires UK Security Clearance (SC/DV) or sole British citizenship, set score to 0.

Return ONLY valid JSON matching:
{{
  "score": int (0-100),
  "region": "UK" | "EU" | "US" | "Remote" | "Global/Other",
  "match_summary": "1-2 concise sentences citing specific CV projects/experience vs JD requirements",
  "matched_skills": ["3 to 5 specific matching skills/projects from the candidate's CV"],
  "missing_gaps": ["1 to 3 missing skills/requirements from JD, or empty list"],
  "red_flags": ["e.g. 'PhD required', '8+ YoE', 'Sponsorship unavailable', or empty list"]
}}

Scoring rubric:
- 85-100: Direct match for Computer Vision, Medical Imaging, Robotics Perception, 3D/Simulation AI, or Applied VLM/Agentic Engineer matching PyTorch/OpenCV/3D/FastAPI stack (+7 boost if UK/Remote).
- 75-84: Strong Junior/Mid ML or AI Engineer role where MSc AI + 6 yrs technical engineering background transfers well.
- 50-74: Partial fit (adjacent role or missing key stack requirements).
- <50: Unrelated domain, clearance-locked, or hard senior/PhD barrier.

Candidate CV:
{cv_text}

Source: {job.source}
Job Title: {job.title}
Company: {job.company}
Location: {job.location}
Description:
{job.description}
"""
    resp = await groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    data = json.loads(resp.choices[0].message.content)
    return JobEvaluation(**data)


# --- Telegram Bot Push Notification ---
def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


async def send_telegram_alert(
    client: httpx.AsyncClient,
    bot_token: str,
    chat_id: str,
    job: JobPosting,
    eval_res: JobEvaluation,
):
    if not bot_token or not chat_id:
        print("[WARN] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set — skipping Telegram push.")
        return

    true_region = normalize_region(job.location, eval_res.region)
    skills = _escape_html(", ".join(eval_res.matched_skills[:4]) or "Core AI/CV Stack")
    gaps = _escape_html(", ".join(eval_res.missing_gaps[:2]) or "None")
    flags = _escape_html(", ".join(eval_res.red_flags) or "None")
    summary = _escape_html(eval_res.match_summary)
    title = _escape_html(job.title)
    company = _escape_html(job.company)
    location = _escape_html(job.location)
    source = _escape_html(job.source.upper())

    text = (
        f"🎯 <b>[{eval_res.score}/100] {company} — {title}</b>\n"
        f"📍 <code>{location}</code> ({true_region}) · 🔎 <i>{source}</i>\n\n"
        f"✅ <b>Matched:</b> {skills}\n"
        f"💡 {summary}\n"
        f"△ <b>Gaps:</b> {gaps} | ⚠️ <b>Flags:</b> {flags}\n\n"
        f"🔗 <a href=\"{job.url}\">Apply Directly</a>"
    )

    api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    resp = await client.post(
        api_url,
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
    )
    if resp.status_code != 200:
        print(f"[TELEGRAM ERROR] HTTP {resp.status_code}: {resp.text}")
    else:
        print(f"[TELEGRAM SENT] [{eval_res.score}] {job.company} — {job.title}")
    await asyncio.sleep(0.6)


# --- Markdown & Dashboard JSON Exports ---
def export_markdown(conn: sqlite3.Connection, md_path: str = "JOBS.md"):
    rows = conn.execute("""
        SELECT score, region, source, company, title, location, url, created_at
        FROM seen_jobs
        WHERE score >= 65 AND is_active = 1
        ORDER BY score DESC, created_at DESC
    """).fetchall()

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# CV & AI Engineering Job Radar",
        f"*Last updated: {now} | Showing {len(rows)} active matches (Score ≥ 65)*\n",
        "| Score | Region | Source | Company | Role | Location | First Seen |",
        "| :---: | :---: | :---: | :--- | :--- | :--- | :--- |",
    ]
    for score, region, source, company, title, loc, url, created_at in rows:
        lines.append(
            f"| **{score}** | `{region}` | `{source}` | {company} | [{title}]({url}) | {loc} | {created_at[:10]} |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_dashboard_json(conn: sqlite3.Connection, json_path: str = "jobs.json"):
    rows = conn.execute("""
        SELECT job_id, score, region, company, title, location, match_summary,
               matched_skills, missing_gaps, red_flags, url, created_at, source
        FROM seen_jobs
        WHERE score >= 50
          AND is_active = 1
          AND datetime(created_at) >= datetime('now', '-14 days')
        ORDER BY score DESC, created_at DESC
    """).fetchall()

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "jobs": [
            {
                "id": r[0],
                "score": r[1],
                "region": normalize_region(r[5], r[2] or "Other"),
                "company": r[3],
                "title": r[4],
                "location": r[5] or "Unknown",
                "summary": r[6] or "",
                "matched_skills": json.loads(r[7] or "[]"),
                "missing_gaps": json.loads(r[8] or "[]"),
                "red_flags": json.loads(r[9] or "[]"),
                "url": r[10],
                "date": r[11][:10] if r[11] else "",
                "source": r[12] or "ats",
            }
            for r in rows
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# --- Main Orchestrator ---
async def run_pipeline():
    conn, is_first_run = init_db()
    cv_text = load_candidate_cv()
    groq_client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    with open("companies.yaml", "r", encoding="utf-8") as f:
        targets = [CompanyTarget(**c) for c in yaml.safe_load(f)]

    # Run synchronous JobSpy scraper in worker thread alongside async ATS JSON calls
    jobspy_task = asyncio.to_thread(fetch_jobspy_jobs)

    async with httpx.AsyncClient(timeout=15.0) as client:
        ats_results, jobspy_jobs = await asyncio.gather(
            asyncio.gather(*(fetch_company_jobs(client, t) for t in targets)),
            jobspy_task,
        )
        ats_jobs = [job for company_jobs in ats_results for job in company_jobs]
        print(f"[ATS] Fetched {len(ats_jobs)} total jobs across {len(targets)} companies.")

        # Deduplicate across JobSpy + ATS by normalized (company, title)
        deduped: list[JobPosting] = []
        seen_keys: set[tuple[str, str]] = set()
        for job in ats_jobs + jobspy_jobs:
            key = (job.company.lower().strip(), job.title.lower().strip())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(job)

        # Mark closed ATS roles inactive (keep JobSpy roles active within their 14-day window)
        live_ats_ids = {j.id for j in ats_jobs}
        if live_ats_ids:
            db_ats_ids = {
                r[0]
                for r in conn.execute(
                    "SELECT job_id FROM seen_jobs WHERE is_active = 1 AND source != 'indeed' AND source != 'linkedin' AND source != 'glassdoor'"
                ).fetchall()
            }
            closed_ids = db_ats_ids - live_ats_ids
            if closed_ids:
                conn.executemany(
                    "UPDATE seen_jobs SET is_active = 0 WHERE job_id = ?",
                    [(cid,) for cid in closed_ids],
                )
                conn.commit()

        new_matches = 0
        scored_this_run = 0
        clearance_skipped = 0

        for job in deduped:
            if not passes_title_filter(job.title):
                mark_filtered_out(conn, job, "title_excluded")
                continue

            if requires_security_clearance(job):
                clearance_skipped += 1
                mark_filtered_out(conn, job, "security_clearance_required")
                continue

            if not needs_scoring(conn, job.id):
                conn.execute("UPDATE seen_jobs SET is_active = 1 WHERE job_id = ?", (job.id,))
                continue

            if scored_this_run >= MAX_SCORES_PER_RUN:
                continue

            try:
                eval_res = await score_job(groq_client, cv_text, job)
                save_job_eval(conn, job, eval_res)
                scored_this_run += 1

                if eval_res.score >= ALERT_THRESHOLD:
                    new_matches += 1
                    print(f"[MATCH {eval_res.score}] [{eval_res.region}] ({job.source}) {job.company} — {job.title}")
                    await send_telegram_alert(client, tg_token, tg_chat_id, job, eval_res)

                await asyncio.sleep(0.45)
            except Exception as e:
                print(f"[WARN] Scoring failed for {job.company} - {job.title}: {e}")
                if "429" in str(e) or "rate_limit" in str(e).lower():
                    print("[STOP] Rate limit reached — halting scoring until next run.")
                    break

        conn.commit()
        export_markdown(conn)
        export_dashboard_json(conn)
        print(
            f"Run complete. Scored: {scored_this_run}/{MAX_SCORES_PER_RUN} | "
            f"Clearance skipped: {clearance_skipped} | 75+ Matches pushed: {new_matches} (first_run={is_first_run})."
        )


if __name__ == "__main__":
    asyncio.run(run_pipeline())