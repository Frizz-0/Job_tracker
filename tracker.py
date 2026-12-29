import asyncio
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import httpx
import pandas as pd
import yaml
from groq import AsyncGroq
from jobspy import scrape_jobs
from pydantic import BaseModel

from sponsor_filter import partition_jobs_by_sponsorship

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

DB_PATH = "jobs.db"
GROQ_MODEL = "openai/gpt-oss-20b"
MAX_SCORES_PER_RUN = 25
ALERT_THRESHOLD = 75
MIN_TARGET_SALARY_GBP = 38000  # Drops roles explicitly paying under £38k/yr; keeps £40k–£60k+ and unlisted

JOBSPY_SEARCHES = [
    {"search_term": "Computer Vision Engineer", "location": "United Kingdom"},
    {"search_term": "Machine Learning Engineer", "location": "United Kingdom"},
    {"search_term": "AI Engineer", "location": "United Kingdom"},
    {"search_term": "Applied AI Engineer", "location": "United Kingdom"},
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
    posted_at: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_text: str = ""
    visa_status: Literal["SPONSORED", "PSW_ONLY", "BLOCKED"] = "PSW_ONLY"


class JobEvaluation(BaseModel):
    score: int
    region: Literal["UK", "EU", "US", "Remote", "Global/Other"]
    salary_min_gbp: Optional[int] = None
    salary_max_gbp: Optional[int] = None
    match_summary: str
    matched_skills: list[str]
    missing_gaps: list[str]
    red_flags: list[str]


FALLBACK_CV = """
Bharath Reddy Mohan — Belfast, UK (Open to UK hybrid/relocation & UK Remote).
Education: MSc Artificial Intelligence, Ulster University (Jan 2026 – May 2027).
Experience: 6 years technical experience (production pipelines, Python automation, team leadership, synthetic datasets, simulation environments).
Stack: Python 3.12, PyTorch, NumPy, Scikit-learn, OpenCV, ONNX/WASM edge inference, Grad-CAM XAI, LangGraph, LangChain, ChromaDB, FastAPI, Docker, PostgreSQL, Supabase, AWS (EC2, Lambda, DynamoDB, RDS), Azure.
Projects: Cutis Derm AI (multi-spectral skin lesion VLM/XAI diagnostic app), Multi-Robot Hospital Hazard Detection (ROS & Gazebo Bug2 state machine), LedgerVi (LangGraph multi-agent compliance auditing with OWL/SHACL), OASIS Alzheimer's MRI research.
"""


def load_candidate_cv() -> str:
    if Path("cv.txt").exists():
        text = Path("cv.txt").read_text(encoding="utf-8").strip()
        if text:
            return text[:4500]
    if Path("cv.pdf").exists() and PdfReader is not None:
        reader = PdfReader("cv.pdf")
        text = "\n".join(p.extract_text() or "" for p in reader.pages).strip()
        if text:
            return text[:4500]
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
            visa_status TEXT DEFAULT 'PSW_ONLY',
            posted_at TEXT DEFAULT '',
            salary_min INTEGER,
            salary_max INTEGER,
            salary_text TEXT DEFAULT '',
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
        "visa_status": "TEXT DEFAULT 'PSW_ONLY'",
        "posted_at": "TEXT DEFAULT ''",
        "salary_min": "INTEGER",
        "salary_max": "INTEGER",
        "salary_text": "TEXT DEFAULT ''",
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


# --- Deterministic Filters (Mid-Level Focus: Excludes Senior / Lead / Staff / Principal) ---
TITLE_INCLUDE = re.compile(
    r"(computer vision|vision|machine learning|ml\b|ai\b|artificial intelligence|deep learning|"
    r"perception|imaging|robotics|multimodal|vlm|research engineer|applied scientist|forward deployed|simulation)",
    re.IGNORECASE,
)
TITLE_EXCLUDE = re.compile(
    r"(\bsenior\b|\bsr\.?\b|\blead\b|\bfounding\b|\bstaff\b|\bprincipal\b|\btech lead\b|"
    r"\bdirector\b|\bvp\b|\bvice president\b|\bhead of\b|\bmanager\b|\bintern\b|"
    r"\brecruiter\b|\bsales\b|\baccount\b|\blegal\b|\bclinical specialist\b|"
    r"\bpeople partner\b|\bdesigner\b|\bproduct manager\b|\bmarketing\b)",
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

GBP_SALARY_RE = re.compile(
    r"£\s*(\d{2,3})(?:,(\d{3})|k)\s*(?:[-–to]+\s*£?\s*(\d{2,3})(?:,(\d{3})|k))?",
    re.IGNORECASE,
)


def passes_title_filter(title: str) -> bool:
    return bool(TITLE_INCLUDE.search(title)) and not bool(TITLE_EXCLUDE.search(title))


def normalize_region(location: str, llm_region: str) -> str:
    loc = location or ""
    if US_LOC_RE.search(loc) and not UK_LOC_RE.search(loc):
        return "US"
    if UK_LOC_RE.search(loc) and not US_LOC_RE.search(loc):
        return "UK"
    if "remote" in loc.lower() and not US_LOC_RE.search(loc):
        return "Remote"
    return llm_region


def parse_gbp_salary_from_text(text: str) -> tuple[Optional[int], Optional[int], str]:
    match = GBP_SALARY_RE.search(text or "")
    if not match:
        return None, None, ""
    low_base, low_thou, high_base, high_thou = match.groups()
    s_min = int(low_base) * 1000 + (int(low_thou) if low_thou else 0)
    s_max = (int(high_base) * 1000 + (int(high_thou) if high_thou else 0)) if high_base else s_min
    if s_min < 15000 or s_min > 300000:
        return None, None, ""
    label = f"£{s_min // 1000}k–£{s_max // 1000}k" if s_max > s_min else f"£{s_min // 1000}k"
    return s_min, s_max, label


def format_salary_label(s_min: Optional[int], s_max: Optional[int]) -> str:
    if not s_min and not s_max:
        return ""
    lo = s_min or s_max
    hi = s_max or s_min
    return f"£{lo // 1000}k–£{hi // 1000}k" if hi > lo else f"£{lo // 1000}k"


def parse_iso_timestamp(raw_val) -> str:
    if raw_val is None or str(raw_val).lower() in ("", "nan", "none", "nat"):
        return ""
    if isinstance(raw_val, (int, float)):
        # Lever uses epoch milliseconds
        ts = raw_val / 1000.0 if raw_val > 1e11 else float(raw_val)
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    text = str(raw_val).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    except ValueError:
        return text


def format_relative_age(iso_str: str, fallback_created_at: str = "") -> tuple[str, bool]:
    """Returns (human_label like '4h ago', is_fresh_under_24h)."""
    target = iso_str or fallback_created_at
    if not target:
        return "Recently", False
    try:
        dt = datetime.fromisoformat(target.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        hours = max(0.0, delta.total_seconds() / 3600.0)
        if hours < 1:
            return f"{max(1, int(delta.total_seconds() // 60))}m ago", True
        if hours < 24:
            return f"{int(hours)}h ago", True
        days = int(hours // 24)
        return f"{days}d ago", False
    except Exception:
        return target[:10], False


# --- Ingestion 1: python-jobspy ---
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

                # Structured salary extraction (annualized if valid)
                s_min, s_max, s_text = None, None, ""
                raw_min = row.get("min_amount")
                raw_max = row.get("max_amount")
                interval = str(row.get("interval") or "").lower()
                currency = str(row.get("currency") or "GBP").upper()
                if currency == "GBP" and pd.notna(raw_min):
                    val_min = float(raw_min)
                    val_max = float(raw_max) if pd.notna(raw_max) else val_min
                    if interval == "yearly" or val_min >= 18000:
                        s_min, s_max = int(val_min), int(val_max)
                    elif interval == "daily" and 150 <= val_min <= 1500:
                        s_min, s_max = int(val_min * 220), int(val_max * 220)
                    s_text = format_salary_label(s_min, s_max)

                if not s_text:
                    s_min, s_max, s_text = parse_gbp_salary_from_text(f"{title}\n{desc}")

                posted_at = parse_iso_timestamp(row.get("date_posted"))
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
                    posted_at=posted_at,
                    salary_min=s_min,
                    salary_max=s_max,
                    salary_text=s_text,
                ))
        except Exception as e:
            print(f"[WARN] JobSpy query '{query['search_term']}' failed: {e}")

    print(f"[JOBSPY] Fetched {len(collected)} unique listings.")
    return collected


# --- Ingestion 2: Direct ATS JSON Feeds ---
async def fetch_company_jobs(client: httpx.AsyncClient, target: CompanyTarget) -> list[JobPosting]:
    jobs: list[JobPosting] = []
    try:
        if target.ats == "greenhouse":
            r = await client.get(f"https://boards-api.greenhouse.io/v1/boards/{target.slug}/jobs?content=true")
            if r.status_code == 404:
                return []
            r.raise_for_status()
            for item in r.json().get("jobs", []):
                desc = item.get("content", "")[:3200]
                s_min, s_max, s_text = parse_gbp_salary_from_text(desc)
                jobs.append(JobPosting(
                    id=f"gh_{item['id']}",
                    source="greenhouse",
                    company=target.name,
                    title=item["title"],
                    location=item.get("location", {}).get("name", "Unknown"),
                    url=item["absolute_url"],
                    description=desc,
                    posted_at=parse_iso_timestamp(item.get("first_published") or item.get("updated_at")),
                    salary_min=s_min,
                    salary_max=s_max,
                    salary_text=s_text,
                ))

        elif target.ats == "lever":
            r = await client.get(f"https://api.lever.co/v0/postings/{target.slug}?mode=json")
            if r.status_code == 404:
                return []
            r.raise_for_status()
            for item in r.json():
                desc = item.get("descriptionPlain", "")[:3200]
                sal = item.get("salaryRange") or {}
                s_min = int(sal["min"]) if sal.get("currency") == "GBP" and sal.get("min") else None
                s_max = int(sal["max"]) if sal.get("currency") == "GBP" and sal.get("max") else s_min
                s_text = format_salary_label(s_min, s_max)
                if not s_text:
                    s_min, s_max, s_text = parse_gbp_salary_from_text(desc)
                jobs.append(JobPosting(
                    id=f"lv_{item['id']}",
                    source="lever",
                    company=target.name,
                    title=item["text"],
                    location=item.get("categories", {}).get("location", "Unknown"),
                    url=item["hostedUrl"],
                    description=desc,
                    posted_at=parse_iso_timestamp(item.get("createdAt")),
                    salary_min=s_min,
                    salary_max=s_max,
                    salary_text=s_text,
                ))

        elif target.ats == "ashby":
            r = await client.get(
                f"https://api.ashbyhq.com/posting-api/job-board/{target.slug}?includeCompensation=true",
                headers={"User-Agent": "Mozilla/5.0 (JobTracker/1.0)"},
            )
            if r.status_code == 404:
                return []
            r.raise_for_status()
            for item in r.json().get("jobs", []):
                if item.get("isListed") is False:
                    continue
                desc = item.get("descriptionPlain", "")[:3200]
                s_min, s_max, s_text = parse_gbp_salary_from_text(
                    f"{json.dumps(item.get('compensation', {}))}\n{desc}"
                )
                jobs.append(JobPosting(
                    id=f"ab_{item['id']}",
                    source="ashby",
                    company=target.name,
                    title=item["title"],
                    location=item.get("location", "Unknown"),
                    url=item["jobUrl"],
                    description=desc,
                    posted_at=parse_iso_timestamp(item.get("publishedAt")),
                    salary_min=s_min,
                    salary_max=s_max,
                    salary_text=s_text,
                ))

        elif target.ats == "workable":
            r = await client.get(f"https://apply.workable.com/api/v1/widget/accounts/{target.slug}")
            if r.status_code == 404:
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
                    posted_at=parse_iso_timestamp(item.get("published_on")),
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
    s_min = job.salary_min or eval_res.salary_min_gbp
    s_max = job.salary_max or eval_res.salary_max_gbp
    s_text = job.salary_text or format_salary_label(s_min, s_max)

    conn.execute("""
        INSERT INTO seen_jobs (
            job_id, source, company, title, location, region, visa_status,
            posted_at, salary_min, salary_max, salary_text,
            score, uk_ok, match_summary, matched_skills, missing_gaps, red_flags, is_active, url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
        ON CONFLICT(job_id) DO UPDATE SET
            source=excluded.source,
            location=excluded.location,
            region=excluded.region,
            visa_status=excluded.visa_status,
            posted_at=COALESCE(NULLIF(excluded.posted_at, ''), seen_jobs.posted_at),
            salary_min=COALESCE(excluded.salary_min, seen_jobs.salary_min),
            salary_max=COALESCE(excluded.salary_max, seen_jobs.salary_max),
            salary_text=COALESCE(NULLIF(excluded.salary_text, ''), seen_jobs.salary_text),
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
        job.visa_status, job.posted_at or "", s_min, s_max, s_text,
        eval_res.score, uk_ok, eval_res.match_summary,
        json.dumps(eval_res.matched_skills),
        json.dumps(eval_res.missing_gaps),
        json.dumps(eval_res.red_flags),
        job.url,
    ))
    conn.commit()


def mark_filtered_out(conn: sqlite3.Connection, job: JobPosting, reason: str = ""):
    conn.execute("""
        INSERT OR IGNORE INTO seen_jobs (
            job_id, source, company, title, location, visa_status, posted_at, score, match_summary, is_active, url
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, 1, ?)
    """, (job.id, job.source, job.company, job.title, job.location, job.visa_status, job.posted_at or "", reason, job.url))
    conn.commit()


# --- Groq CV Scoring ---
async def score_job(groq_client: AsyncGroq, cv_text: str, job: JobPosting) -> JobEvaluation:
    prompt = f"""
Audit how well this candidate's CV fits a mid-level / early-career UK AI role (target £40,000–£60,000+ GBP).
Give a +7 boost for UK or UK-friendly Remote roles (candidate is in Belfast, UK).
If the role requires Senior/Staff/Principal 5+ YoE or UK Security Clearance (SC/DV), set score to 0.

Return ONLY valid JSON matching:
{{
  "score": int (0-100),
  "region": "UK" | "EU" | "US" | "Remote" | "Global/Other",
  "salary_min_gbp": int or null (annual GBP if mentioned in JD, else null),
  "salary_max_gbp": int or null (annual GBP if mentioned in JD, else null),
  "match_summary": "1-2 concise sentences citing specific CV projects/experience vs JD requirements",
  "matched_skills": ["3 to 5 specific matching skills/projects from the candidate's CV"],
  "missing_gaps": ["1 to 3 missing skills/requirements from JD, or empty list"],
  "red_flags": ["e.g. 'PhD required', 'Under £40k', 'Sponsorship unavailable', or empty list"]
}}

Candidate CV:
{cv_text}

UKVI Sponsor Status: {job.visa_status}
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
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


async def send_telegram_alert(
    client: httpx.AsyncClient,
    bot_token: str,
    chat_id: str,
    job: JobPosting,
    eval_res: JobEvaluation,
):
    if not bot_token or not chat_id:
        return

    true_region = normalize_region(job.location, eval_res.region)
    visa_badge = (
        "🟢 <b>UKVI A-RATED SPONSOR</b>"
        if job.visa_status == "SPONSORED"
        else "🟡 <b>PSW / GRADUATE VISA ONLY</b>"
    )
    age_label, _ = format_relative_age(job.posted_at or "")
    s_text = job.salary_text or format_salary_label(
        job.salary_min or eval_res.salary_min_gbp,
        job.salary_max or eval_res.salary_max_gbp,
    )
    salary_line = f" · 💷 <b>{_escape_html(s_text)}</b>" if s_text else ""

    skills = _escape_html(", ".join(eval_res.matched_skills[:4]) or "Core AI/CV Stack")
    gaps = _escape_html(", ".join(eval_res.missing_gaps[:2]) or "None")
    flags = _escape_html(", ".join(eval_res.red_flags) or "None")
    summary = _escape_html(eval_res.match_summary)
    title = _escape_html(job.title)
    company = _escape_html(job.company)
    location = _escape_html(job.location)
    source = _escape_html(job.source.upper())

    text = (
        f"{visa_badge}\n"
        f"🎯 <b>[{eval_res.score}/100] {company} — {title}</b>\n"
        f"📍 <code>{location}</code> ({true_region}){salary_line}\n"
        f"🕒 Posted <b>{_escape_html(age_label)}</b> · 🔎 <i>{source}</i>\n\n"
        f"✅ <b>Matched:</b> {skills}\n"
        f"💡 {summary}\n"
        f"△ <b>Gaps:</b> {gaps} | ⚠️ <b>Flags:</b> {flags}\n\n"
        f"🔗 <a href=\"{job.url}\">Apply Directly</a>"
    )

    api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    await client.post(
        api_url,
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
    )
    await asyncio.sleep(0.6)


# --- Separated Markdown & Dashboard JSON Exports ---
def export_markdown(conn: sqlite3.Connection, md_path: str = "JOBS.md"):
    rows = conn.execute("""
        SELECT visa_status, score, region, source, company, title, location,
               posted_at, salary_text, url, created_at
        FROM seen_jobs
        WHERE score >= 65 AND is_active = 1
          AND (salary_max IS NULL OR salary_max >= ?)
        ORDER BY score DESC, COALESCE(NULLIF(posted_at, ''), created_at) DESC
    """, (MIN_TARGET_SALARY_GBP,)).fetchall()

    sponsored_rows = [r for r in rows if r[0] == "SPONSORED"]
    psw_rows = [r for r in rows if r[0] != "SPONSORED"]

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# CV & AI Engineering Job Radar",
        f"*Last updated: {now} | Sponsored: {len(sponsored_rows)} | PSW/Grad Visa: {len(psw_rows)} (Score ≥ 65)*\n",
        "## 🟢 Priority 1: UKVI A-Rated Skilled Worker Sponsors",
        "| Score | Posted | Salary | Region | Company | Role | Location |",
        "| :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
    ]
    for _, score, region, _, company, title, loc, posted_at, sal, url, created_at in sponsored_rows:
        age, _ = format_relative_age(posted_at or "", created_at or "")
        lines.append(
            f"| **{score}** | {age} | {sal or 'Unlisted'} | `{region}` | {company} | [{title}]({url}) | {loc} |"
        )

    lines.extend([
        "\n## 🟡 Priority 2: PSW / Graduate Route Eligible (Non-Register)",
        "| Score | Posted | Salary | Region | Company | Role | Location |",
        "| :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
    ])
    for _, score, region, _, company, title, loc, posted_at, sal, url, created_at in psw_rows:
        age, _ = format_relative_age(posted_at or "", created_at or "")
        lines.append(
            f"| **{score}** | {age} | {sal or 'Unlisted'} | `{region}` | {company} | [{title}]({url}) | {loc} |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_dashboard_json(conn: sqlite3.Connection, json_path: str = "jobs.json"):
    rows = conn.execute("""
        SELECT job_id, score, region, company, title, location, match_summary,
               matched_skills, missing_gaps, red_flags, url, created_at, source,
               visa_status, posted_at, salary_min, salary_max, salary_text
        FROM seen_jobs
        WHERE score >= 50
          AND is_active = 1
          AND (salary_max IS NULL OR salary_max >= ?)
          AND datetime(created_at) >= datetime('now', '-14 days')
        ORDER BY score DESC, COALESCE(NULLIF(posted_at, ''), created_at) DESC
    """, (MIN_TARGET_SALARY_GBP,)).fetchall()

    formatted = []
    for r in rows:
        age_label, is_fresh = format_relative_age(r[14] or "", r[11] or "")
        formatted.append({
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
            "date": (r[14] or r[11] or "")[:10],
            "posted_at": r[14] or r[11] or "",
            "posted_ago": age_label,
            "is_fresh": is_fresh,
            "salary_min": r[15],
            "salary_max": r[16],
            "salary_text": r[17] or "",
            "source": r[12] or "ats",
            "visa_status": r[13] or "PSW_ONLY",
        })

    sponsored_list = [j for j in formatted if j["visa_status"] == "SPONSORED"]
    psw_list = [j for j in formatted if j["visa_status"] != "SPONSORED"]

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "counts": {
            "sponsored": len(sponsored_list),
            "psw_only": len(psw_list),
            "total": len(formatted),
        },
        "sponsored_jobs": sponsored_list,
        "psw_only_jobs": psw_list,
        "jobs": formatted,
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

    jobspy_task = asyncio.to_thread(fetch_jobspy_jobs)

    async with httpx.AsyncClient(timeout=15.0) as client:
        ats_results, jobspy_jobs = await asyncio.gather(
            asyncio.gather(*(fetch_company_jobs(client, t) for t in targets)),
            jobspy_task,
        )
        ats_jobs = [job for company_jobs in ats_results for job in company_jobs]

        deduped: list[JobPosting] = []
        seen_keys: set[tuple[str, str]] = set()
        for job in ats_jobs + jobspy_jobs:
            key = (job.company.lower().strip(), job.title.lower().strip())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(job)

        live_ats_ids = {j.id for j in ats_jobs}
        if live_ats_ids:
            db_ats_ids = {
                r[0]
                for r in conn.execute(
                    "SELECT job_id FROM seen_jobs WHERE is_active = 1 AND source NOT IN ('indeed', 'linkedin', 'glassdoor')"
                ).fetchall()
            }
            closed_ids = db_ats_ids - live_ats_ids
            if closed_ids:
                conn.executemany(
                    "UPDATE seen_jobs SET is_active = 0 WHERE job_id = ?",
                    [(cid,) for cid in closed_ids],
                )
                conn.commit()

        sponsored_jobs, psw_only_jobs, blocked_jobs = await partition_jobs_by_sponsorship(
            client, deduped
        )
        for blocked_job in blocked_jobs:
            mark_filtered_out(conn, blocked_job, "security_clearance_required")

        prioritized_jobs = sponsored_jobs + psw_only_jobs
        scored_this_run = 0

        for job in prioritized_jobs:
            if not passes_title_filter(job.title):
                mark_filtered_out(conn, job, "title_excluded_senior_or_irrelevant")
                continue

            # Skip if explicit salary is below £38,000/yr
            if job.salary_max and job.salary_max < MIN_TARGET_SALARY_GBP:
                mark_filtered_out(conn, job, f"salary_below_{MIN_TARGET_SALARY_GBP}")
                continue

            if not needs_scoring(conn, job.id):
                conn.execute(
                    "UPDATE seen_jobs SET is_active = 1, visa_status = ? WHERE job_id = ?",
                    (job.visa_status, job.id),
                )
                continue

            if scored_this_run >= MAX_SCORES_PER_RUN:
                continue

            try:
                eval_res = await score_job(groq_client, cv_text, job)
                # Drop if LLM detected an annual GBP salary cap under £38,000
                if eval_res.salary_max_gbp and eval_res.salary_max_gbp < MIN_TARGET_SALARY_GBP:
                    mark_filtered_out(conn, job, f"llm_salary_below_{MIN_TARGET_SALARY_GBP}")
                    continue

                save_job_eval(conn, job, eval_res)
                scored_this_run += 1

                if eval_res.score >= ALERT_THRESHOLD:
                    await send_telegram_alert(client, tg_token, tg_chat_id, job, eval_res)

                await asyncio.sleep(0.45)
            except Exception as e:
                print(f"[WARN] Scoring failed for {job.company} - {job.title}: {e}")
                if "429" in str(e) or "rate_limit" in str(e).lower():
                    break

        conn.commit()
        export_markdown(conn)
        export_dashboard_json(conn)
        print(f"Run complete. Scored: {scored_this_run}/{MAX_SCORES_PER_RUN}.")


if __name__ == "__main__":
    asyncio.run(run_pipeline())
