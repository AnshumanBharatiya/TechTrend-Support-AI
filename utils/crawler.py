"""
utils/crawler.py

Crawls support-related pages starting from any URL format:
  - .htm / .html / .php / .asp / .aspx / extensionless /faq / /support etc.
  - Always crawls the exact URL provided first
  - Discovers more pages from links found on crawled pages

Returns a list of document dicts: {url, title, content, page_type}
"""

import json
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "defaults.json"
with open(_CONFIG_PATH, encoding="utf-8") as f:
    _CFG = json.load(f)

CRAWL_TARGETS: dict = _CFG["crawl_targets"]

SUPPORT_KEYWORDS = [
    "faq", "frequen", "question", "help", "support", "assist", "contact",
    "terms", "tos", "conditions", "privacy", "policy", "gdpr", "legal",
    "about", "pricing", "refund", "billing", "account",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}

SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".pdf", ".zip", ".gz", ".tar", ".rar",
    ".mp4", ".mp3", ".avi", ".mov", ".wmv",
    ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
    ".xml", ".json", ".csv",
}


def _log(message: str) -> None:
    """Use ASCII-only logs so Windows console encoding never crashes the crawl."""
    print(f"[Crawler] {message}")


def _get_extension(url: str) -> str:
    path = urlparse(url).path
    last = path.split("/")[-1]
    if "." in last:
        return "." + last.rsplit(".", 1)[-1].lower()
    return ""


def _is_crawlable(url: str) -> bool:
    ext = _get_extension(url)
    return ext not in SKIP_EXTENSIONS


def _classify_page(url: str, soup: BeautifulSoup) -> str:
    url_lower = url.lower()
    title_lower = (soup.title.string or "").lower() if soup.title else ""
    combined = url_lower + " " + title_lower

    if any(k in combined for k in ["faq", "frequen", "question"]):
        return "faq"
    if any(k in combined for k in ["privacy", "data-policy", "gdpr"]):
        return "privacy"
    if any(k in combined for k in ["terms", "tos", "conditions"]):
        return "terms"
    if any(k in combined for k in ["help", "support", "assist", "contact"]):
        return "support"
    return "general"


def _clean_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _extract_content(soup: BeautifulSoup) -> str:
    for tag in soup([
        "script", "style", "nav", "header", "footer", "aside", "form",
        "noscript", "svg", "img", "iframe", "ads", "advertisement",
    ]):
        tag.decompose()

    for selector in [
        "article", "main", '[role="main"]',
        ".content", "#content",
        ".faq", "#faq", ".faq-section",
        ".help-content", ".support-content", ".terms-content",
        ".page-content", ".entry-content", "#main-content",
    ]:
        el = soup.select_one(selector)
        if el:
            return _clean_text(el.get_text(separator="\n"))

    body = soup.find("body")
    return _clean_text(body.get_text(separator="\n")) if body else ""


def _fetch_page(url: str, timeout: int = 15) -> Optional[BeautifulSoup]:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "")
        if "html" not in ct and "text" not in ct:
            _log(f"WARN Non-HTML content at {url} ({ct})")
            return None
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as exc:
        _log(f"WARN Failed to fetch {url}: {exc}")
        return None


def _get_page_title(soup: BeautifulSoup, fallback: str = "") -> str:
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    return fallback


def _discover_links(seed_url: str, soup: BeautifulSoup) -> list[str]:
    base_domain = urlparse(seed_url).netloc
    found = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if (
            not href
            or href.startswith("#")
            or href.startswith("mailto:")
            or href.startswith("javascript:")
        ):
            continue

        full_url = urljoin(seed_url, href)
        parsed = urlparse(full_url)

        if parsed.netloc != base_domain:
            continue

        if not _is_crawlable(full_url):
            continue

        path_lower = parsed.path.lower()
        link_text = a.get_text(strip=True).lower()
        combined = path_lower + " " + link_text

        if any(kw in combined for kw in SUPPORT_KEYWORDS):
            clean = full_url.split("?")[0].split("#")[0]
            found.add(clean)

    return list(found)


def crawl_site(base_url: str, max_pages: int = 20, delay: float = 0.5) -> list[dict]:
    base_url = base_url.rstrip("/")

    to_visit: list[str] = [base_url]
    visited: set[str] = set()
    documents: list[dict] = []

    _log(f"START Starting crawl of {base_url} (max {max_pages} pages)")

    while to_visit and len(documents) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)

        if not _is_crawlable(url):
            _log(f"SKIP Non-HTML URL: {url}")
            continue

        soup = _fetch_page(url)
        if soup is None:
            continue

        content = _extract_content(soup)
        if len(content) < 80:
            _log(f"SKIP Too little content at {url} ({len(content)} chars)")
            continue

        page_type = _classify_page(url, soup)
        title = _get_page_title(soup, fallback=url)

        documents.append({
            "url": url,
            "title": title,
            "content": content,
            "page_type": page_type,
        })
        _log(f"OK [{page_type}] {title[:60]} - {len(content)} chars")

        new_links = _discover_links(url, soup)
        for link in new_links:
            if link not in visited and link not in to_visit:
                to_visit.append(link)

        time.sleep(delay)

    _log(f"DONE {len(documents)} pages crawled.")
    return documents


def crawl_single_url(url: str) -> Optional[dict]:
    if not _is_crawlable(url):
        _log(f"WARN Not a crawlable URL: {url}")
        return None

    soup = _fetch_page(url)
    if not soup:
        return None

    content = _extract_content(soup)
    if len(content) < 50:
        return None

    return {
        "url": url,
        "title": _get_page_title(soup, fallback=url),
        "content": content,
        "page_type": _classify_page(url, soup),
    }
