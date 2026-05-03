"""Paper fetcher: turn a URL / arXiv id / pasted text into plain text the
Reader agent can read.

Strategy:
- Bare arXiv id like "2310.12345" → https://arxiv.org/abs/<id>
- HTTP(S) URL → fetch with httpx; if PDF, extract via pypdf; otherwise strip
  HTML to plain text.
- Anything else → return the input as-is (treat as pasted abstract).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import httpx

ARXIV_ID_RE = re.compile(r"^\s*(\d{4}\.\d{4,5})(v\d+)?\s*$")
URL_RE = re.compile(r"^\s*https?://", re.IGNORECASE)
SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")

MAX_TEXT_CHARS = 30_000
USER_AGENT = "ReproAgent/0.1 (+https://example.invalid)"


@dataclass
class FetchResult:
    source: str           # canonical URL or "pasted-text"
    text: str
    content_type: str     # "pdf" | "html" | "text"


def fetch(input_str: str) -> FetchResult:
    s = input_str.strip()
    if not s:
        raise ValueError("empty input")

    # arXiv id → abs URL
    m = ARXIV_ID_RE.match(s)
    if m:
        url = f"https://arxiv.org/abs/{m.group(1)}"
        return _fetch_url(url)

    if URL_RE.match(s):
        return _fetch_url(s)

    # Treat as pasted abstract / raw text.
    return FetchResult(source="pasted-text", text=s[:MAX_TEXT_CHARS], content_type="text")


def _fetch_url(url: str) -> FetchResult:
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    with httpx.Client(follow_redirects=True, timeout=30.0, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        body = resp.content
        final_url = str(resp.url)

    if "application/pdf" in ctype or final_url.lower().endswith(".pdf"):
        return FetchResult(
            source=final_url,
            text=_pdf_to_text(body),
            content_type="pdf",
        )

    text = body.decode("utf-8", errors="ignore")
    return FetchResult(
        source=final_url,
        text=_html_to_text(text),
        content_type="html",
    )


def _pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    total = 0
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        parts.append(t)
        total += len(t)
        if total >= MAX_TEXT_CHARS:
            break
    text = "\n".join(parts)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text[:MAX_TEXT_CHARS]


def _html_to_text(html: str) -> str:
    html = SCRIPT_STYLE_RE.sub(" ", html)
    text = TAG_RE.sub(" ", html)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text[:MAX_TEXT_CHARS]
