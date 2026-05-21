"""
IRDAI Regulations Scraper
=========================

Scrapes all IRDAI Consolidated & Gazette Notified Regulations from:
https://irdai.gov.in/consolidated-gazette-notified-regulations

Strategy:
1. Fetch the listing page with delta=200 to get all 192 records at once.
2. Parse the table to extract (title, date, ref_no, pdf_url).
3. Download PDFs in parallel using ThreadPoolExecutor.

Usage:
    python scripts/irdai_scraper.py --output-dir ./data/raw/IRDAI
"""

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from scraper_utils import safe_filename, polite_request, download_pdf


BASE_URL = "https://irdai.gov.in"
LISTING_URL = (
    "https://irdai.gov.in/consolidated-gazette-notified-regulations?"
    "p_p_id=com_irdai_document_media_IRDAIDocumentMediaPortlet&"
    "p_p_lifecycle=0&p_p_state=normal&p_p_mode=view&"
    "_com_irdai_document_media_IRDAIDocumentMediaPortlet_resetCur=false&"
    "_com_irdai_document_media_IRDAIDocumentMediaPortlet_delta=200"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

REQUEST_DELAY_SEC = 1.0
JITTER_SEC = 0.5
MAX_RETRIES = 5


@dataclass
class IRDAIRecord:
    """One row from IRDAI listing."""
    date: str
    title: str
    ref_no: str
    pdf_url: str
    local_pdf_path: Optional[str] = None
    status: str = "pending"  # pending | fetched | failed
    error: Optional[str] = None


def polite_get(url: str, session: requests.Session, **kwargs) -> Optional[requests.Response]:
    """Thin wrapper around scraper_utils.polite_request for GET requests."""
    return polite_request(url, session, method="GET", retries=MAX_RETRIES, **kwargs)


def parse_listing_page(html: str) -> list[IRDAIRecord]:
    """
    Extract records from the IRDAI listing page using specific cell classes.
    """
    soup = BeautifulSoup(html, "html.parser")
    records = []

    rows = soup.find_all("tr")
    for row in rows:
        # Targeted extraction by class names
        title_cell = row.find("td", class_="table-col-shortDesc")
        date_cell = row.find("td", class_="table-col-lastUpdated")
        ref_cell = row.find("td", class_="table-col-referenceNumber")
        doc_cell = row.find("td", class_="table-col-documents")

        if not (title_cell and date_cell):
            continue

        title = title_cell.get_text(strip=True)
        date = date_cell.get_text(strip=True)
        ref_no = ref_cell.get_text(strip=True) if ref_cell else ""

        # Column: Documents
        link = doc_cell.find("a", href=True) if doc_cell else None
        if not link:
            continue
        
        pdf_url = urljoin(BASE_URL, link["href"])
        
        records.append(IRDAIRecord(
            date=date,
            title=title,
            ref_no=ref_no,
            pdf_url=pdf_url
        ))

    return records




def save_records(records: list[IRDAIRecord], output_dir: Path):
    """Save the record index as both JSON and CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "irdai_regulations_index.json"
    with open(json_path, "w") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    csv_path = output_dir / "irdai_regulations_index.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "title", "ref_no", "pdf_url", "local_pdf_path", "status", "error"
        ])
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


def main():
    parser = argparse.ArgumentParser(description="Scrape IRDAI Regulations")
    parser.add_argument("--output-dir", default="./data/raw/IRDAI", help="Output directory")
    parser.add_argument("--max-workers", type=int, default=10, help="Concurrent workers for downloads")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    pdf_dir = output_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"=== Phase 1: Fetching listing from IRDAI ===")
    resp = polite_get(LISTING_URL, session)
    if not resp:
        print(" [FATAL] Could not fetch listing page.")
        return

    records = parse_listing_page(resp.text)
    print(f"Total records found: {len(records)}")
    
    if not records:
        print(" [WARN] No records found. IRDAI site structure may have changed.")
        return

    save_records(records, output_dir)

    print(f"\n=== Phase 2: Downloading {len(records)} PDFs (workers: {args.max_workers}) ===")

    def process_download(rec: IRDAIRecord):
        filename = f"{rec.date.replace('/', '-')}_{safe_filename(rec.title)}"
        output_path = pdf_dir / filename
        
        if download_pdf(rec.pdf_url, output_path, session):
            rec.local_pdf_path = str(output_path)
            rec.status = "fetched"
        else:
            rec.status = "failed"
            rec.error = "download failed"

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(process_download, r): r for r in records}
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Downloading PDFs"):
            pass

    save_records(records, output_dir)

    fetched = sum(1 for r in records if r.status == "fetched")
    print(f"\n=== Summary ===")
    print(f"  Total records:  {len(records)}")
    print(f"  PDFs fetched:   {fetched}")
    print(f"  Failed:         {len(records) - fetched}")
    print(f"  Index saved to: {output_dir / 'irdai_regulations_index.csv'}")


if __name__ == "__main__":
    main()
