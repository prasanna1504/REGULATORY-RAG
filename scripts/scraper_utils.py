"""Shared scraper utilities for IRDAI and SEBI scrapers.

Provides:
    safe_filename(name)          — filesystem-safe filename from a title
    polite_request(url, session) — GET/POST with retries, jitter, BLOCKED detection
    download_pdf(url, dest_path, session) — stream a PDF to disk with Content-Type check
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path
from typing import Optional

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,image/apng,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

_REQUEST_DELAY_SEC = 1.0
_JITTER_SEC = 0.5


def safe_filename(name: str, max_len: int = 100) -> str:
    """Make a filesystem-safe filename from a regulation title."""
    cleaned = re.sub(r"[^A-Za-z0-9_\- ]", "", name)
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    return cleaned[:max_len] + ".pdf"


def polite_request(
    url: str,
    session: requests.Session,
    method: str = "GET",
    retries: int = 3,
    backoff: float = 2.0,
    **kwargs,
) -> Optional[requests.Response]:
    """Unified request helper with retries, jittered delay, and BLOCKED detection.

    Parameters
    ----------
    url:
        Target URL.
    session:
        Requests session to use.
    method:
        HTTP method (default ``"GET"``).
    retries:
        Total number of attempts before giving up.
    backoff:
        Base delay (seconds) for exponential back-off between retries.
    **kwargs:
        Extra keyword arguments forwarded to ``session.request``.
    """
    for attempt in range(retries):
        try:
            if "headers" not in kwargs:
                kwargs["headers"] = HEADERS.copy()

            # Inject Referer from URL's base if not already set.
            if "Referer" not in kwargs["headers"]:
                from urllib.parse import urlparse
                parsed = urlparse(url)
                kwargs["headers"]["Referer"] = f"{parsed.scheme}://{parsed.netloc}/"

            resp = session.request(method, url, timeout=60, **kwargs)

            # Handle SEBI-style "BLOCKED" signal or Cloudflare 530.
            if resp.status_code == 530 or "BLOCKED" in resp.text.upper():
                raise requests.exceptions.RequestException(
                    f"Blocked by server (status={resp.status_code})"
                )

            resp.raise_for_status()

            # Polite delay after every successful request.
            time.sleep(_REQUEST_DELAY_SEC + random.random() * _JITTER_SEC)
            return resp

        except requests.exceptions.RequestException as exc:
            if attempt == retries - 1:
                print(f"  [FAIL] {method} {url}: {exc}")
                return None
            sleep_time = (backoff ** attempt) * _REQUEST_DELAY_SEC + random.random() * _JITTER_SEC
            print(
                f"  [retry {attempt + 1}/{retries}] {url} "
                f"after {sleep_time:.1f}s — {exc}"
            )
            time.sleep(sleep_time)

    return None


def download_pdf(
    url: str,
    dest_path: Path,
    session: requests.Session,
) -> bool:
    """Stream a PDF from *url* to *dest_path*. Returns ``True`` on success.

    Performs a Content-Type check to detect HTML error pages masquerading as
    PDFs (common on SEBI's CDN when a link is broken or blocked).
    """
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        return True  # Already downloaded.

    try:
        headers = HEADERS.copy()
        headers["Referer"] = url.split("/sebi_data/")[0] + "/" if "/sebi_data/" in url else url

        resp = session.get(url, headers=headers, timeout=120, stream=True)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "").lower()
        if "pdf" not in content_type and "octet-stream" not in content_type:
            snippet = (
                resp.text[:200].replace("\n", " ")
                if "text/html" in content_type
                else ""
            )
            print(
                f"  [WARN] {url} returned Content-Type '{content_type}', "
                f"not PDF. Snippet: {snippet}"
            )
            return False

        with open(dest_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    fh.write(chunk)

        return dest_path.stat().st_size > 1000

    except requests.exceptions.RequestException as exc:
        print(f"  [FAIL] download {url}: {exc}")
        if dest_path.exists():
            dest_path.unlink()
        return False
