import io
import re
from typing import Any
import httpx
import pandas as pd
from bs4 import BeautifulSoup

GOV_UK_SPONSOR_PAGE = (
    "https://www.gov.uk/government/publications/register-of-licensed-sponsors-workers"
)

LEGAL_SUFFIXES = re.compile(
    r"\b(limited|ltd|plc|llp|inc|corp|corporation|holdings|group|uk|ireland|ni|"
    r"technologies|technology|solutions|services|software|systems|labs)\b",
    re.IGNORECASE,
)

CLEARANCE_BLOCKERS = re.compile(
    r"(\bsc\s*clearance\b|\bdv\s*clearance\b|\bdeveloped vetting\b|\bsecurity\s+cleared\b|"
    r"\bsecurity\s+clearance\b|\beligible\s+for\s+(uk\s+)?security\s+clearance\b|"
    r"\bmust\s+hold\s+(active\s+)?(sc|dv)\b|\bsole\s+uk\s+national\b|\bbritish\s+citizenship\s+required\b|"
    r"\bmod\s+clearance\b|\bnato\s+secret\b|\buk\s+eyes\s+only\b)",
    re.IGNORECASE,
)


def normalize_company(name: str) -> str:
    if not isinstance(name, str):
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", name.lower())
    cleaned = LEGAL_SUFFIXES.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


async def fetch_ukvi_sponsors(client: httpx.AsyncClient) -> set[str]:
    """Fetches the latest GOV.UK CSV and returns normalized A-rated Skilled Worker names."""
    headers = {"User-Agent": "Mozilla/5.0 (JobTracker-SponsorVerifier/1.0)"}
    page = await client.get(GOV_UK_SPONSOR_PAGE, headers=headers, timeout=30.0)
    page.raise_for_status()

    soup = BeautifulSoup(page.text, "html.parser")
    csv_link = next(
        (a["href"] for a in soup.find_all("a", href=True) if a["href"].lower().endswith(".csv")),
        None,
    )
    if not csv_link:
        raise RuntimeError("Could not locate CSV download link on GOV.UK sponsor page.")
    if csv_link.startswith("/"):
        csv_link = f"https://www.gov.uk{csv_link}"

    csv_resp = await client.get(csv_link, headers=headers, timeout=60.0)
    csv_resp.raise_for_status()

    df = pd.read_csv(io.BytesIO(csv_resp.content))
    df.columns = [c.strip() for c in df.columns]

    is_a_rated = df["Type & Rating"].astype(str).str.contains("A rating", case=False, na=False)
    is_skilled = df["Route"].astype(str).str.contains("Skilled Worker", case=False, na=False)
    valid_df = df[is_a_rated & is_skilled]

    sponsors = {
        normalize_company(org)
        for org in valid_df["Organisation Name"].dropna().unique()
    }
    sponsors.discard("")
    print(f"[UKVI] Loaded {len(sponsors):,} A-rated Skilled Worker sponsor entities.")
    return sponsors


def is_licensed_sponsor(company_name: str, sponsor_set: set[str]) -> bool:
    norm = normalize_company(company_name)
    if not norm or len(norm) < 2:
        return False
    if norm in sponsor_set:
        return True
    if len(norm) >= 5:
        return any(
            s.startswith(f"{norm} ") or s.endswith(f" {norm}")
            for s in sponsor_set
        )
    return False


async def partition_jobs_by_sponsorship(
    client: httpx.AsyncClient,
    jobs: list[Any],
) -> tuple[list[Any], list[Any], list[Any]]:
    """
    Tags each JobPosting with `visa_status` ('SPONSORED', 'PSW_ONLY', or 'BLOCKED')
    and returns (sponsored_jobs, psw_only_jobs, blocked_jobs).
    """
    try:
        sponsor_set = await fetch_ukvi_sponsors(client)
    except Exception as e:
        print(f"[WARN] UKVI sponsor CSV fetch failed ({e}); tagging all valid roles as PSW_ONLY.")
        sponsor_set = set()

    sponsored_jobs, psw_only_jobs, blocked_jobs = [], [], []

    for job in jobs:
        title = getattr(job, "title", "") or ""
        desc = getattr(job, "description", "") or ""
        company = getattr(job, "company", "") or ""

        if CLEARANCE_BLOCKERS.search(f"{title}\n{desc}"):
            job.visa_status = "BLOCKED"
            blocked_jobs.append(job)
        elif is_licensed_sponsor(company, sponsor_set):
            job.visa_status = "SPONSORED"
            sponsored_jobs.append(job)
        else:
            job.visa_status = "PSW_ONLY"
            psw_only_jobs.append(job)

    return sponsored_jobs, psw_only_jobs, blocked_jobs
