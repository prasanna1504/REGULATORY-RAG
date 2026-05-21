"""
SEBI Regulations Scraper
=========================

Scrapes all SEBI Regulations from:
https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListingLegal=yes&sid=1&ssid=3&smid=0

How SEBI's site works:
- Listing page shows 25 records at a time (1095 total, ~44 pages)
- Pagination is POST-based: sends form data to HomeAction.do with nextValue param
- Each listing row links to a detail page (HTML, not PDF directly)
- Detail page contains the actual PDF download link

Strategy:
1. Crawl all 44 pages of listings → collect (title, date, detail_url) tuples
2. For each detail page → extract actual PDF URL
3. Download PDFs with polite rate limiting + retries

Usage:
    python scripts/sebi_scraper.py --output-dir ./data/raw/SEBI --max-pages 44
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


BASE_URL = "https://www.sebi.gov.in"
LISTING_URL = "https://www.sebi.gov.in/sebiweb/ajax/home/getnewslistinfo.jsp"
DETAIL_BASE_URL = "https://www.sebi.gov.in/sebiweb/home/HomeAction.do"

# Parameters seen in live AJAX request
LISTING_PARAMS_BASE = {
    "sid": "1",
    "ssid": "3",
    "smid": "-1",  # -1 means "-- All Regulation --"
    "ssidhidden": "3",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br, zstd",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "X-Requested-With": "XMLHttpRequest",
}

REQUEST_DELAY_SEC = 2.0  # Base delay
JITTER_SEC = 1.0        # Max random jitter added to delay
MAX_RETRIES = 5         # Increased retries for fragile connections


@dataclass
class RegulationRecord:
    """One row from SEBI listing."""
    date: str
    title: str
    detail_url: str
    pdf_url: Optional[str] = None
    local_pdf_path: Optional[str] = None
    status: str = "pending"  # pending | fetched | failed
    error: Optional[str] = None


def polite_get(url: str, session: requests.Session, **kwargs) -> Optional[requests.Response]:
    return polite_request(url, session, method="GET", retries=MAX_RETRIES, **kwargs)


def parse_listing_page(html: str) -> list[RegulationRecord]:
    """
    Extract records from a SEBI listing page.
    Table structure:
        <table>
            <tr><th>Date</th><th>Title</th></tr>
            <tr><td>Apr 01, 2026</td><td><a href="...">Title</a></td></tr>
            ...
        </table>
    """
    soup = BeautifulSoup(html, "html.parser")
    records = []

    # Find the main data table. SEBI wraps it in a <table> containing rows with
    # a date column and a title column. We identify it by finding rows with both
    # a date-like cell and an anchor linking to /legal/
    tables = soup.find_all("table")
    for table in tables:
        rows = table.find_all("tr")
        for row in rows:
            cells = row.find_all("td")
            if len(cells) < 2:
                continue

            date_text = cells[0].get_text(strip=True)
            # Match dates like "Apr 01, 2026" or "01 April 2026"
            if not re.search(r"\d{4}", date_text):
                continue

            link = cells[1].find("a", href=True)
            if not link:
                continue

            href = link["href"]
            if "/legal/" not in href:
                continue

            detail_url = urljoin(BASE_URL, href)
            title = link.get_text(strip=True)

            records.append(RegulationRecord(
                date=date_text,
                title=title,
                detail_url=detail_url
            ))

    return records


def fetch_listing_page(session: requests.Session, page_num: int) -> Optional[str]:
    """
    Fetch page N of the SEBI regulations listing using the AJAX endpoint.
    SEBI AJAX Pagination logic:
    - target page index is 'doDirect' (0-based)
    - current page is 'nextValue' (1-based)
    """
    # SEBI expects a POST with the full form state
    form_data = {
        **LISTING_PARAMS_BASE,
        "nextValue": str(page_num - 1 if page_num > 1 else 1),
        "next": "n",
        "search": "",
        "fromDate": "",
        "toDate": "",
        "fromYear": "",
        "toYear": "",
        "deptId": "",
        "intmid": "",
        "sText": "Legal",
        "ssText": "Regulations",
        "smText": "-- All Regulation --",
        "doDirect": str(page_num - 1),
    }
    
    headers = HEADERS.copy()
    headers["Referer"] = f"https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListingLegal=yes&sid=1&ssid=3&smid=0"
    headers["Origin"] = BASE_URL
    headers["Content-Type"] = "application/x-www-form-urlencoded"

    resp = polite_request(LISTING_URL, session, method="POST", retries=MAX_RETRIES, data=form_data, headers=headers)

    return resp.text if resp else None


def extract_pdf_url(detail_html: str, detail_url: str) -> Optional[str]:
    """
    From a detail page, find the PDF download link.
    SEBI detail pages typically have a link like:
        <a href="/sebi_data/attachdocs/apr-2026/1712345678900.pdf">Download</a>
    or a viewer wrapper:
        <a href="/web/?file=https://www.sebi.gov.in/sebi_data/attachdocs/apr-2026/1712345678900.pdf#page=1&zoom=auto,-15,792">Download</a>
    """
    soup = BeautifulSoup(detail_html, "html.parser")

    # 1. Search for links containing .pdf
    pdf_links = soup.find_all("a", href=re.compile(r"\.pdf", re.IGNORECASE))
    for link in pdf_links:
        href = link["href"]
        
        # Handle viewer wrapper pattern: /web/?file=URL
        if "/web/?file=" in href:
            match = re.search(r"file=(https?://[^#&]+)", href)
            if match:
                return match.group(1)
            
        # Standard direct link
        full_url = urljoin(BASE_URL, href)
        if full_url.lower().endswith(".pdf") or "/sebi_data/" in full_url:
            return full_url

    # 2. Alternative: look in embed/iframe/object tags
    for tag_name in ("embed", "iframe", "object"):
        tag = soup.find(tag_name, src=re.compile(r"\.pdf", re.IGNORECASE))
        if tag:
            href = tag.get("src")
            if "/web/?file=" in href:
                match = re.search(r"file=([^#&]+)", href)
                if match: return urljoin(BASE_URL, match.group(1))
            return urljoin(BASE_URL, href)
        
        tag = soup.find(tag_name, data=re.compile(r"\.pdf", re.IGNORECASE))
        if tag:
            href = tag.get("data")
            if "/web/?file=" in href:
                match = re.search(r"file=([^#&]+)", href)
                if match: return urljoin(BASE_URL, match.group(1))
            return urljoin(BASE_URL, href)

    return None




def save_records(records: list[RegulationRecord], output_dir: Path):
    """Save the record index as both JSON and CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "sebi_regulations_index.json"
    with open(json_path, "w") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    csv_path = output_dir / "sebi_regulations_index.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "title", "detail_url", "pdf_url", "local_pdf_path", "status", "error"
        ])
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


def main():
    parser = argparse.ArgumentParser(description="Scrape SEBI Regulations")
    parser.add_argument("--output-dir", default="./data/raw/SEBI", help="Output directory")
    parser.add_argument("--max-pages", type=int, default=44, help="Max listing pages to crawl")
    parser.add_argument("--max-workers", type=int, default=5, help="Concurrent workers for detail pages and downloads")
    parser.add_argument("--skip-download", action="store_true",
                        help="Only build the index, don't download PDFs")
    parser.add_argument("--limit-downloads", type=int, default=None,
                        help="Only download first N PDFs (for testing)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    pdf_dir = output_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    # ---- Phase 0: Session Warm-up ----
    # Visit home page to establish cookies/session
    print(f"=== Phase 0: Session warm-up (initial cookies) ===")
    session.headers.update(HEADERS)
    polite_get(BASE_URL, session)

    # ---- Phase 1: Crawl listing pages ----
    print(f"\n=== Phase 1: Crawling {args.max_pages} listing pages ===")
    all_records: list[RegulationRecord] = []

    for page_num in tqdm(range(1, args.max_pages + 1), desc="Listing pages"):
        html = fetch_listing_page(session, page_num)
        if html is None:
            print(f"  [SKIP] Page {page_num} — fetch failed")
            continue

        page_records = parse_listing_page(html)
        if not page_records:
            print(f"  [WARN] Page {page_num} — no records parsed. "
                  f"SEBI may have changed format, or pagination reached end.")
            if page_num > 1:
                break  # likely end of results
            continue

        all_records.extend(page_records)

    print(f"\nTotal listings collected: {len(all_records)}")
    save_records(all_records, output_dir)

    if args.skip_download:
        print("Skipping download phase (--skip-download)")
        return

    # ---- Phase 2: Fetch detail pages and extract PDF URLs ----
    print(f"\n=== Phase 2: Finding PDF links on {len(all_records)} detail pages (workers: {args.max_workers}) ===")

    def process_detail_page(rec: RegulationRecord):
        resp = polite_get(rec.detail_url, session)
        if resp is None:
            rec.status = "failed"
            rec.error = "detail page fetch failed"
            return
        
        pdf_url = extract_pdf_url(resp.text, rec.detail_url)
        if not pdf_url:
            rec.status = "failed"
            rec.error = "no PDF link found on detail page"
        else:
            rec.pdf_url = pdf_url

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [executor.submit(process_detail_page, r) for r in all_records]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Extracting PDF links"):
            pass

    save_records(all_records, output_dir)

    # ---- Phase 3: Download PDFs ----
    to_download = [r for r in all_records if r.pdf_url]
    if args.limit_downloads:
        to_download = to_download[:args.limit_downloads]

    print(f"\n=== Phase 3: Downloading {len(to_download)} PDFs (workers: {args.max_workers}) ===")

    def process_download(rec: RegulationRecord):
        # Including date in filename to avoid overwrites for records with same title
        date_prefix = rec.date.replace(",", "").replace(" ", "-")
        filename = f"{date_prefix}_{safe_filename(rec.title)}"
        output_path = pdf_dir / filename
        
        if download_pdf(rec.pdf_url, output_path, session):
            rec.local_pdf_path = str(output_path)
            rec.status = "fetched"
        else:
            rec.status = "failed"
            rec.error = rec.error or "download failed"

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [executor.submit(process_download, r) for r in to_download]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Downloading PDFs"):
            pass

    # ---- Phase 4: Save final index + summary ----
    save_records(all_records, output_dir)

    fetched = sum(1 for r in all_records if r.status == "fetched")
    failed = sum(1 for r in all_records if r.status == "failed")
    print(f"\n=== Summary ===")
    print(f"  Total records:  {len(all_records)}")
    print(f"  PDFs fetched:   {fetched}")
    print(f"  Failed:         {failed}")
    print(f"  Index saved to: {output_dir / 'sebi_regulations_index.json'}")
    print(f"  PDFs saved to:  {pdf_dir}/")


if __name__ == "__main__":
    main()
