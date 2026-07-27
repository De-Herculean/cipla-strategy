"""
Live web-fetch utility for "Website", "Government Website", "News Feed", and
"API" type resources in the Resource Manager.

This replaces the earlier placeholder behavior (which just bumped a version
number without actually re-fetching anything). It does a real HTTP GET,
strips script/style/nav noise, and returns clean visible text ready for
chunking + embedding.

Kept deliberately dependency-light (requests + BeautifulSoup, both install
cleanly everywhere including Streamlit Community Cloud) rather than pulling
in a heavier readability/boilerplate-removal library.
"""

from __future__ import annotations

from typing import Optional

import requests

DEFAULT_TIMEOUT = 15
USER_AGENT = (
    "Mozilla/5.0 (compatible; CiplaStrategyCopilot/1.0; "
    "+internal-research-tool)"
)


class FetchError(Exception):
    pass


def fetch_url_text(url: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Fetch a URL and return cleaned visible text. Raises FetchError on any
    failure (bad status, timeout, connection error, empty body) so callers
    can show a clear message instead of silently storing garbage.
    """
    if not url or not url.startswith(("http://", "https://")):
        raise FetchError(f"'{url}' is not a valid http(s) URL.")

    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    except requests.exceptions.RequestException as e:
        raise FetchError(f"Could not reach {url}: {e}") from e

    if resp.status_code != 200:
        raise FetchError(f"{url} returned HTTP {resp.status_code}")

    content_type = resp.headers.get("Content-Type", "")
    if "pdf" in content_type.lower():
        return _extract_pdf_bytes(resp.content)

    text = _extract_visible_text(resp.text)
    if not text.strip():
        raise FetchError(f"No extractable text found at {url} (page may be JS-rendered).")
    return text


def _extract_visible_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
    except ImportError as e:
        raise FetchError(
            "beautifulsoup4 isn't installed. Add 'beautifulsoup4' to requirements.txt."
        ) from e

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "svg"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def _extract_pdf_bytes(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
        import io

        reader = PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        raise FetchError(f"Fetched a PDF but couldn't extract text: {e}") from e
