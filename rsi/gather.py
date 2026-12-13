from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .curriculum import _clean_checks
from .data import dedupe_tasks, exclude_eval_leakage
from .prompts import (
    gather_task_messages,
    parse_json_lines,
    query_messages,
    strip_thinking,
)

log = logging.getLogger(__name__)

# Ordered auto-detection map for external web search APIs.
# Web search ONLY runs when at least one provider env var is configured.
WEB_PROVIDER_ENVS: dict[str, str] = {
    "serpapi": "SERPAPI_API_KEY",
    "tavily": "TAVILY_API_KEY",
    "brave": "BRAVE_API_KEY",
    "exa": "EXA_API_KEY",
    "serper": "SERPER_API_KEY",
    "searxng": "SEARXNG_URL",
}

ALL_GATHER_SOURCES = frozenset({"web", "arxiv", "wikipedia", "github", "urls", "local"})
_LOCAL_TEXT_EXTS = frozenset({".md", ".txt", ".rst", ".py", ".json", ".yaml", ".yml"})
_USER_AGENT = "rsi-loop/0.2 (+https://github.com/0xroyce/RSI)"


@dataclass
class SourceDoc:
    source: str  # web:serpapi | web:tavily | arxiv | wikipedia | github | url | local
    title: str
    url: str
    text: str
    fetched_at: str
    query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text or "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clip(text: str, max_chars: int) -> str:
    text = _clean_whitespace(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    boundary = max(cut.rfind("\n\n"), cut.rfind(". "))
    if boundary > max_chars // 2:
        return cut[: boundary + 1].strip()
    return cut.strip()


class _HTMLTextExtractor(HTMLParser):
    """Stdlib HTML-to-text extractor skipping scripts, styles, and navigation."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "section", "article"}
    )

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif low == "title":
            self._in_title = True
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif low == "title":
            self._in_title = False
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0:
            self.parts.append(data)


def _html_to_text(raw_html: str) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    parser.feed(raw_html)
    parser.close()
    title = _clean_whitespace(" ".join(parser.title_parts))
    body = _clean_whitespace("".join(parser.parts))
    return title, body


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: int = 15,
) -> tuple[bytes, str]:
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        ctype = resp.headers.get("Content-Type", "")
    return raw, ctype


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    raw, _ = _http_request(
        url, method=method, headers=headers, json_body=json_body, timeout=timeout
    )
    parsed = json.loads(raw.decode("utf-8", errors="replace"))
    return parsed if isinstance(parsed, dict) else {"results": parsed}


# ----------------------------------------------------------------- web search


def available_web_providers(
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Return web search providers whose API key / URL env var is set."""
    env = os.environ if environ is None else environ
    found: list[str] = []
    for provider, env_var in WEB_PROVIDER_ENVS.items():
        if (env.get(env_var) or "").strip():
            found.append(provider)
    return found


def _resolve_web_provider(
    requested: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str] | None:
    """Return (provider_name, api_key_or_url) if configured, else None."""
    env = os.environ if environ is None else environ
    req = (requested or "auto").strip().lower()
    if req == "auto":
        for provider, env_var in WEB_PROVIDER_ENVS.items():
            val = (env.get(env_var) or "").strip()
            if val:
                return provider, val
        return None
    env_var = WEB_PROVIDER_ENVS.get(req)
    if not env_var:
        return None
    val = (env.get(env_var) or "").strip()
    if not val:
        return None
    return req, val


def _search_serpapi(
    query: str, api_key: str, *, max_results: int, timeout: int, max_chars: int
) -> list[SourceDoc]:
    qs = urllib.parse.urlencode(
        {"engine": "google", "q": query, "num": max_results, "api_key": api_key}
    )
    data = _http_json(f"https://serpapi.com/search.json?{qs}", timeout=timeout)
    docs: list[SourceDoc] = []
    now = _now_iso()
    answer_box = data.get("answer_box")
    if isinstance(answer_box, dict):
        ab_text = " ".join(
            str(answer_box.get(k))
            for k in ("title", "answer", "snippet")
            if answer_box.get(k)
        )
        if ab_text.strip():
            docs.append(
                SourceDoc(
                    source="web:serpapi",
                    title=str(answer_box.get("title") or query),
                    url=str(answer_box.get("link") or ""),
                    text=_clip(ab_text, max_chars),
                    fetched_at=now,
                    query=query,
                )
            )
    for item in (data.get("organic_results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        snippet = str(item.get("snippet") or "")
        rich = item.get("rich_snippet")
        if isinstance(rich, dict):
            ext = (rich.get("top") or {}).get("extensions") or []
            if isinstance(ext, list) and ext:
                snippet = f"{snippet}\n" + " ".join(str(x) for x in ext)
        text = _clip(snippet, max_chars)
        if not text:
            continue
        docs.append(
            SourceDoc(
                source="web:serpapi",
                title=str(item.get("title") or item.get("link") or query),
                url=str(item.get("link") or ""),
                text=text,
                fetched_at=now,
                query=query,
            )
        )
    return docs[:max_results]


def _search_tavily(
    query: str, api_key: str, *, max_results: int, timeout: int, max_chars: int
) -> list[SourceDoc]:
    data = _http_json(
        "https://api.tavily.com/search",
        method="POST",
        json_body={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
        },
        timeout=timeout,
    )
    now = _now_iso()
    docs: list[SourceDoc] = []
    for item in (data.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        text = _clip(str(item.get("content") or item.get("raw_content") or ""), max_chars)
        if not text:
            continue
        docs.append(
            SourceDoc(
                source="web:tavily",
                title=str(item.get("title") or item.get("url") or query),
                url=str(item.get("url") or ""),
                text=text,
                fetched_at=now,
                query=query,
            )
        )
    return docs


def _search_brave(
    query: str, api_key: str, *, max_results: int, timeout: int, max_chars: int
) -> list[SourceDoc]:
    qs = urllib.parse.urlencode({"q": query, "count": max_results})
    data = _http_json(
        f"https://api.search.brave.com/res/v1/web/search?{qs}",
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        timeout=timeout,
    )
    now = _now_iso()
    docs: list[SourceDoc] = []
    results = (data.get("web") or {}).get("results") or []
    for item in results[:max_results]:
        if not isinstance(item, dict):
            continue
        parts = [str(item.get("description") or "")]
        extra = item.get("extra_snippets") or []
        if isinstance(extra, list):
            parts.extend(str(s) for s in extra if s)
        text = _clip("\n".join(p for p in parts if p), max_chars)
        if not text:
            continue
        docs.append(
            SourceDoc(
                source="web:brave",
                title=str(item.get("title") or item.get("url") or query),
                url=str(item.get("url") or ""),
                text=text,
                fetched_at=now,
                query=query,
            )
        )
    return docs


def _search_exa(
    query: str, api_key: str, *, max_results: int, timeout: int, max_chars: int
) -> list[SourceDoc]:
    data = _http_json(
        "https://api.exa.ai/search",
        method="POST",
        headers={"x-api-key": api_key},
        json_body={
            "query": query,
            "numResults": max_results,
            "contents": {"text": {"maxCharacters": max_chars}},
        },
        timeout=timeout,
    )
    now = _now_iso()
    docs: list[SourceDoc] = []
    for item in (data.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        raw_text = item.get("text")
        if not raw_text and isinstance(item.get("highlights"), list):
            raw_text = "\n".join(str(h) for h in item["highlights"] if h)
        text = _clip(str(raw_text or ""), max_chars)
        if not text:
            continue
        docs.append(
            SourceDoc(
                source="web:exa",
                title=str(item.get("title") or item.get("url") or query),
                url=str(item.get("url") or ""),
                text=text,
                fetched_at=now,
                query=query,
            )
        )
    return docs


def _search_serper(
    query: str, api_key: str, *, max_results: int, timeout: int, max_chars: int
) -> list[SourceDoc]:
    data = _http_json(
        "https://google.serper.dev/search",
        method="POST",
        headers={"X-API-KEY": api_key},
        json_body={"q": query, "num": max_results},
        timeout=timeout,
    )
    now = _now_iso()
    docs: list[SourceDoc] = []
    answer_box = data.get("answerBox")
    if isinstance(answer_box, dict):
        ab = " ".join(
            str(answer_box.get(k))
            for k in ("title", "answer", "snippet")
            if answer_box.get(k)
        )
        if ab.strip():
            docs.append(
                SourceDoc(
                    source="web:serper",
                    title=str(answer_box.get("title") or query),
                    url=str(answer_box.get("link") or ""),
                    text=_clip(ab, max_chars),
                    fetched_at=now,
                    query=query,
                )
            )
    for item in (data.get("organic") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        text = _clip(str(item.get("snippet") or ""), max_chars)
        if not text:
            continue
        docs.append(
            SourceDoc(
                source="web:serper",
                title=str(item.get("title") or item.get("link") or query),
                url=str(item.get("link") or ""),
                text=text,
                fetched_at=now,
                query=query,
            )
        )
    return docs[:max_results]


def _search_searxng(
    query: str, base_url: str, *, max_results: int, timeout: int, max_chars: int
) -> list[SourceDoc]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/search"):
        endpoint = f"{endpoint}/search"
    qs = urllib.parse.urlencode({"q": query, "format": "json"})
    data = _http_json(f"{endpoint}?{qs}", timeout=timeout)
    now = _now_iso()
    docs: list[SourceDoc] = []
    for item in (data.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        text = _clip(str(item.get("content") or ""), max_chars)
        if not text:
            continue
        docs.append(
            SourceDoc(
                source="web:searxng",
                title=str(item.get("title") or item.get("url") or query),
                url=str(item.get("url") or ""),
                text=text,
                fetched_at=now,
                query=query,
            )
        )
    return docs


_WEB_HANDLERS = {
    "serpapi": _search_serpapi,
    "tavily": _search_tavily,
    "brave": _search_brave,
    "exa": _search_exa,
    "serper": _search_serper,
    "searxng": _search_searxng,
}


def web_search(
    query: str,
    *,
    provider: str = "auto",
    max_results: int = 4,
    timeout: int = 15,
    fetch_pages: bool = False,
    max_excerpt_chars: int = 3000,
    environ: Mapping[str, str] | None = None,
) -> list[SourceDoc]:
    """Run web search ONLY if an API key/URL is configured; otherwise skip silently."""
    resolved = _resolve_web_provider(provider, environ=environ)
    if resolved is None:
        log.info(
            "no web search API configured (provider=%s); skipping web search",
            provider,
        )
        return []
    name, secret = resolved
    handler = _WEB_HANDLERS[name]
    docs = handler(
        query,
        secret,
        max_results=max(1, int(max_results)),
        timeout=timeout,
        max_chars=max_excerpt_chars,
    )
    if fetch_pages:
        enriched: list[SourceDoc] = []
        for doc in docs:
            if doc.url and len(doc.text) < 400:
                try:
                    fetched = fetch_url(
                        doc.url, timeout=timeout, max_excerpt_chars=max_excerpt_chars
                    )
                    if fetched and len(fetched.text) > len(doc.text):
                        doc = SourceDoc(
                            source=doc.source,
                            title=doc.title or fetched.title,
                            url=doc.url,
                            text=fetched.text,
                            fetched_at=doc.fetched_at,
                            query=query,
                        )
                except Exception as exc:
                    log.debug("optional page fetch failed for %s: %s", doc.url, exc)
            enriched.append(doc)
        return enriched
    return docs


# ------------------------------------------------------------ keyless sources


def fetch_arxiv(
    query: str,
    *,
    max_results: int = 3,
    timeout: int = 15,
    max_excerpt_chars: int = 3000,
) -> list[SourceDoc]:
    qs = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, int(max_results)),
            "sortBy": "relevance",
        }
    )
    raw, _ = _http_request(
        f"https://export.arxiv.org/api/query?{qs}", timeout=timeout
    )
    root = ET.fromstring(raw.decode("utf-8", errors="replace"))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    now = _now_iso()
    docs: list[SourceDoc] = []
    for entry in root.findall("a:entry", ns)[:max_results]:
        title = _clean_whitespace(entry.findtext("a:title", "", ns))
        summary = _clean_whitespace(entry.findtext("a:summary", "", ns))
        url = _clean_whitespace(entry.findtext("a:id", "", ns))
        published = _clean_whitespace(entry.findtext("a:published", "", ns))[:10]
        authors = [
            _clean_whitespace(a.findtext("a:name", "", ns))
            for a in entry.findall("a:author", ns)[:5]
        ]
        if not summary:
            continue
        header = f"{title} ({published}; {', '.join(a for a in authors if a)})"
        docs.append(
            SourceDoc(
                source="arxiv",
                title=title or url,
                url=url,
                text=_clip(f"{header}\n\n{summary}", max_excerpt_chars),
                fetched_at=now,
                query=query,
            )
        )
    return docs


def fetch_wikipedia(
    query: str,
    *,
    max_results: int = 3,
    timeout: int = 15,
    max_excerpt_chars: int = 3000,
) -> list[SourceDoc]:
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": max(1, int(max_results)),
            "prop": "extracts|info",
            "exintro": "1",
            "explaintext": "1",
            "inprop": "url",
            "format": "json",
        }
    )
    data = _http_json(f"https://en.wikipedia.org/w/api.php?{qs}", timeout=timeout)
    pages = (data.get("query") or {}).get("pages") or {}
    now = _now_iso()
    docs: list[SourceDoc] = []
    ordered = sorted(
        (p for p in pages.values() if isinstance(p, dict)),
        key=lambda p: int(p.get("index", 999)),
    )
    for page in ordered[:max_results]:
        title = str(page.get("title") or "")
        extract = _clip(str(page.get("extract") or ""), max_excerpt_chars)
        url = str(page.get("fullurl") or "")
        if not extract:
            continue
        docs.append(
            SourceDoc(
                source="wikipedia",
                title=title or query,
                url=url,
                text=extract,
                fetched_at=now,
                query=query,
            )
        )
    return docs


def fetch_github(
    query_or_repo: str,
    *,
    max_results: int = 3,
    timeout: int = 15,
    max_excerpt_chars: int = 3000,
    environ: Mapping[str, str] | None = None,
) -> list[SourceDoc]:
    """Fetch a GitHub repo's README (`owner/repo`) or search public GitHub repos."""
    env = os.environ if environ is None else environ
    headers = {"Accept": "application/vnd.github+json"}
    gh_token = (env.get("GITHUB_TOKEN") or "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    now = _now_iso()
    cleaned = query_or_repo.strip().removeprefix("https://github.com/").strip("/")

    # Direct `owner/repo` lookup
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", cleaned):
        readme_headers = {**headers, "Accept": "application/vnd.github.raw+json"}
        raw, _ = _http_request(
            f"https://api.github.com/repos/{cleaned}/readme",
            headers=readme_headers,
            timeout=timeout,
        )
        text = _clip(raw.decode("utf-8", errors="replace"), max_excerpt_chars)
        if not text:
            return []
        return [
            SourceDoc(
                source="github",
                title=f"GitHub: {cleaned}",
                url=f"https://github.com/{cleaned}",
                text=text,
                fetched_at=now,
                query=query_or_repo,
            )
        ]

    # Keyword repository search
    qs = urllib.parse.urlencode(
        {"q": query_or_repo, "sort": "stars", "per_page": max(1, int(max_results))}
    )
    data = _http_json(
        f"https://api.github.com/search/repositories?{qs}",
        headers=headers,
        timeout=timeout,
    )
    docs: list[SourceDoc] = []
    for repo in (data.get("items") or [])[:max_results]:
        if not isinstance(repo, dict):
            continue
        full_name = str(repo.get("full_name") or "")
        desc = str(repo.get("description") or "")
        url = str(repo.get("html_url") or "")
        topics = ", ".join(str(t) for t in (repo.get("topics") or [])[:8])
        summary_parts = [f"Repository: {full_name}"]
        if desc:
            summary_parts.append(f"Description: {desc}")
        if topics:
            summary_parts.append(f"Topics: {topics}")
        # Try fetching README excerpt for richer grounding.
        if full_name:
            try:
                readme_raw, _ = _http_request(
                    f"https://api.github.com/repos/{full_name}/readme",
                    headers={**headers, "Accept": "application/vnd.github.raw+json"},
                    timeout=timeout,
                )
                readme_txt = readme_raw.decode("utf-8", errors="replace").strip()
                if readme_txt:
                    summary_parts.append(readme_txt)
            except Exception:
                pass
        text = _clip("\n\n".join(summary_parts), max_excerpt_chars)
        if text:
            docs.append(
                SourceDoc(
                    source="github",
                    title=f"GitHub: {full_name or query_or_repo}",
                    url=url,
                    text=text,
                    fetched_at=now,
                    query=query_or_repo,
                )
            )
    return docs


def fetch_url(
    url: str,
    *,
    timeout: int = 15,
    max_excerpt_chars: int = 4000,
) -> SourceDoc | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {url!r}")
    raw, ctype = _http_request(url, timeout=timeout)
    decoded = raw.decode("utf-8", errors="replace")
    if "html" in ctype.lower() or "<html" in decoded[:500].lower():
        title, body = _html_to_text(decoded)
    else:
        title = Path(parsed.path).name or parsed.netloc
        body = _clean_whitespace(decoded)
    body = _clip(body, max_excerpt_chars)
    if not body:
        return None
    return SourceDoc(
        source="url",
        title=title or url,
        url=url,
        text=body,
        fetched_at=_now_iso(),
        query=url,
    )


def _chunk_text(text: str, max_chars: int, max_chunks: int) -> list[str]:
    text = _clean_whitespace(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    paragraphs = text.split("\n\n")
    buf: list[str] = []
    buf_len = 0
    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, buf_len = [], 0
            for start in range(0, len(para), max_chars):
                chunks.append(para[start : start + max_chars].strip())
                if len(chunks) >= max_chunks:
                    return chunks[:max_chunks]
            continue
        added = len(para) + (2 if buf else 0)
        if buf and buf_len + added > max_chars:
            chunks.append("\n\n".join(buf))
            if len(chunks) >= max_chunks:
                return chunks[:max_chunks]
            buf, buf_len = [para], len(para)
        else:
            buf.append(para)
            buf_len += added
    if buf and len(chunks) < max_chunks:
        chunks.append("\n\n".join(buf))
    return chunks[:max_chunks]


def _read_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        log.warning("pypdf not installed; skipping PDF %s (install pypdf to enable)", path)
        return ""
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def load_local_docs(
    paths: list[str | Path],
    *,
    max_excerpt_chars: int = 3000,
    max_chunks_per_file: int = 4,
) -> list[SourceDoc]:
    """Load local Markdown/text/code/PDF files or folders into chunked SourceDocs."""
    files: list[Path] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            log.warning("local gather path not found: %s", p)
            continue
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and not any(part.startswith(".") for part in child.parts)
                    and (child.suffix.lower() in _LOCAL_TEXT_EXTS or child.suffix.lower() == ".pdf")
                ):
                    files.append(child)

    now = _now_iso()
    docs: list[SourceDoc] = []
    for file_path in files:
        try:
            if file_path.suffix.lower() == ".pdf":
                content = _read_pdf_text(file_path)
            else:
                content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("failed reading %s: %s", file_path, exc)
            continue
        chunks = _chunk_text(content, max_excerpt_chars, max_chunks_per_file)
        for idx, chunk in enumerate(chunks):
            suffix = f" (part {idx + 1}/{len(chunks)})" if len(chunks) > 1 else ""
            docs.append(
                SourceDoc(
                    source="local",
                    title=f"{file_path.name}{suffix}",
                    url=str(file_path),
                    text=chunk,
                    fetched_at=now,
                    query=str(file_path),
                )
            )
    return docs


# ---------------------------------------------- query & document orchestration


def propose_search_queries(
    engine: Any | None,
    cfg: RSIConfig,
    *,
    topics: list[str] | None = None,
    failed_tasks: list[dict[str, Any]] | None = None,
    num_queries: int | None = None,
) -> list[str]:
    """Combine explicit topics with failure-driven search queries from the model."""
    limit = max(1, int(num_queries or cfg.gather.queries_per_iteration))
    queries: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        cleaned = _clean_whitespace(q).strip('"\'')
        key = cleaned.lower()
        if cleaned and len(cleaned) >= 3 and key not in seen:
            seen.add(key)
            queries.append(cleaned)

    for topic in (topics if topics is not None else cfg.gather.topics):
        _add(str(topic))

    if (
        engine is not None
        and len(queries) < limit
        and cfg.gather.from_failures
        and failed_tasks
    ):
        need = limit - len(queries)
        msgs = query_messages(
            domain=cfg.propose.domain,
            topics=queries,
            failed_tasks=failed_tasks[:8],
            n=need,
        )
        raw = engine.generate_messages(
            [msgs],
            max_new_tokens=256,
            temperature=0.4,
            top_p=0.95,
        )[0]
        parsed = parse_json_lines(raw, required_key="query")
        for item in parsed:
            q = item.get("query")
            if isinstance(q, str):
                _add(q)
        if len(queries) < limit:
            for line in strip_thinking(raw).splitlines():
                line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
                if line and not line.startswith("{"):
                    _add(line)

    return queries[:limit]


def _dedupe_docs(docs: list[SourceDoc], limit: int) -> list[SourceDoc]:
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    kept: list[SourceDoc] = []
    for doc in docs:
        if not doc.text.strip():
            continue
        url_key = doc.url.strip().lower() if doc.url else ""
        # Local files have multiple chunks sharing the same path, so hash by content for local.
        if url_key and doc.source != "local":
            if url_key in seen_urls:
                continue
            seen_urls.add(url_key)
        digest = hashlib.sha1(doc.text[:600].strip().lower().encode()).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        kept.append(doc)
        if len(kept) >= limit:
            break
    return kept


def gather_documents(
    cfg: RSIConfig,
    *,
    queries: list[str] | None = None,
    sources: list[str] | None = None,
    local_paths: list[str | Path] | None = None,
    urls: list[str] | None = None,
    github_repos: list[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[SourceDoc]:
    """Fetch documents across configured keyless + optional web search sources."""
    active_sources = [s.strip().lower() for s in (sources if sources is not None else cfg.gather.sources)]
    active_queries = [q.strip() for q in (queries if queries is not None else cfg.gather.topics) if q and q.strip()]
    active_urls = list(urls if urls is not None else cfg.gather.urls)
    active_local = list(local_paths if local_paths is not None else cfg.gather.local_paths)
    active_repos = list(github_repos if github_repos is not None else cfg.gather.github_repos)

    per_src = max(1, int(cfg.gather.max_results_per_source))
    timeout = max(1, int(cfg.gather.timeout))
    max_chars = max(500, int(cfg.gather.max_excerpt_chars))
    docs: list[SourceDoc] = []

    # 1. Local documents (zero network)
    if "local" in active_sources and active_local:
        docs.extend(load_local_docs(active_local, max_excerpt_chars=max_chars))

    # 2. Direct URLs
    if "urls" in active_sources and active_urls:
        for url in active_urls:
            try:
                doc = fetch_url(url, timeout=timeout, max_excerpt_chars=max_chars)
                if doc:
                    docs.append(doc)
            except Exception as exc:
                log.warning("fetch_url failed for %s: %s", url, exc)

    # 3. Direct GitHub repos
    if "github" in active_sources and active_repos:
        for repo in active_repos:
            try:
                docs.extend(
                    fetch_github(
                        repo,
                        max_results=per_src,
                        timeout=timeout,
                        max_excerpt_chars=max_chars,
                        environ=environ,
                    )
                )
            except Exception as exc:
                log.warning("fetch_github failed for %s: %s", repo, exc)

    # 4. Web search API (strictly skipped if no API key/URL is configured)
    if "web" in active_sources and active_queries:
        if _resolve_web_provider(cfg.gather.web_provider, environ=environ) is None:
            log.info(
                "web search skipped: no API key/URL set for provider=%r (supported: %s)",
                cfg.gather.web_provider,
                ", ".join(WEB_PROVIDER_ENVS.values()),
            )
        else:
            for q in active_queries:
                try:
                    docs.extend(
                        web_search(
                            q,
                            provider=cfg.gather.web_provider,
                            max_results=per_src,
                            timeout=timeout,
                            fetch_pages=cfg.gather.fetch_web_pages,
                            max_excerpt_chars=max_chars,
                            environ=environ,
                        )
                    )
                except Exception as exc:
                    log.warning("web_search failed for %r: %s", q, exc)

    # 5. Keyless search sources (arXiv, Wikipedia, GitHub search)
    for q in active_queries:
        if "arxiv" in active_sources:
            try:
                docs.extend(
                    fetch_arxiv(
                        q,
                        max_results=per_src,
                        timeout=timeout,
                        max_excerpt_chars=max_chars,
                    )
                )
            except Exception as exc:
                log.warning("fetch_arxiv failed for %r: %s", q, exc)
        if "wikipedia" in active_sources:
            try:
                docs.extend(
                    fetch_wikipedia(
                        q,
                        max_results=per_src,
                        timeout=timeout,
                        max_excerpt_chars=max_chars,
                    )
                )
            except Exception as exc:
                log.warning("fetch_wikipedia failed for %r: %s", q, exc)
        if "github" in active_sources and not active_repos:
            try:
                docs.extend(
                    fetch_github(
                        q,
                        max_results=per_src,
                        timeout=timeout,
                        max_excerpt_chars=max_chars,
                        environ=environ,
                    )
                )
            except Exception as exc:
                log.warning("fetch_github search failed for %r: %s", q, exc)

    deduped = _dedupe_docs(docs, limit=max(1, int(cfg.gather.max_docs)))
    log.info(
        "gathered %d unique source docs (from %d raw across %s)",
        len(deduped),
        len(docs),
        ", ".join(active_sources),
    )
    return deduped


# --------------------------------------------------- source-grounded synthesis


def _task_from_gathered(
    raw: dict[str, Any],
    doc: SourceDoc,
    iteration: int,
    max_excerpt_chars: int,
) -> dict[str, Any] | None:
    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or len(prompt.strip().split()) < 4:
        return None
    reference = raw.get("reference")
    if reference is not None and not isinstance(reference, str):
        reference = str(reference)
    ref_clean = reference.strip() if reference and reference.strip() else None
    checks = _clean_checks(raw.get("checks"))

    # Verify proposed check against synthesized reference; strip inconsistent checks.
    meta: dict[str, Any] = {
        "source_kind": doc.source,
        "source_title": doc.title,
        "source_url": doc.url,
        "source_query": doc.query,
        "source_excerpt": doc.text[:max_excerpt_chars],
        "fetched_at": doc.fetched_at,
        "gather_iteration": iteration,
    }
    if checks and ref_clean:
        verdict = grade_task({"checks": checks}, ref_clean)
        if verdict.passed is not True:
            checks = None
            meta["gather_check_rejected"] = verdict.detail

    digest = hashlib.sha1(prompt.strip().encode()).hexdigest()[:10]
    return {
        "id": f"gather-{iteration:02d}-{digest}",
        "prompt": prompt.strip(),
        "reference": ref_clean,
        "checks": checks,
        "bucket": "gathered",
        "source": "gathered",
        "meta": meta,
    }


def synthesize_tasks(
    engine: Any,
    docs: list[SourceDoc],
    cfg: RSIConfig,
    *,
    iteration: int = 0,
    against_eval: list[dict[str, Any]] | None = None,
    against_pool: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Synthesize source-grounded, leakage-filtered tasks from fetched SourceDocs."""
    if not docs:
        return []
    n_per_doc = max(1, int(cfg.gather.tasks_per_doc))
    max_chars = max(500, int(cfg.gather.max_excerpt_chars))
    batch = [
        gather_task_messages(
            title=doc.title,
            url=doc.url,
            source=doc.source,
            excerpt=doc.text[:max_chars],
            n=n_per_doc,
        )
        for doc in docs
    ]
    outputs = engine.generate_messages(
        batch,
        max_new_tokens=cfg.propose.max_new_tokens,
        temperature=0.5,
        top_p=0.95,
    )
    tasks: list[dict[str, Any]] = []
    for doc, raw_out in zip(docs, outputs):
        for obj in parse_json_lines(raw_out):
            task = _task_from_gathered(obj, doc, iteration, max_chars)
            if task is not None:
                tasks.append(task)

    if against_eval:
        tasks = exclude_eval_leakage(
            tasks,
            against_eval,
            threshold=cfg.data.leakage_threshold,
        )
    tasks = dedupe_tasks(
        tasks,
        threshold=cfg.propose.similarity_threshold,
        against=against_pool or (),
    )
    tasks = tasks[: max(1, int(cfg.gather.max_tasks))]
    log.info("synthesized %d grounded tasks from %d source docs", len(tasks), len(docs))
    return tasks


def gather_tasks(
    engine: Any,
    cfg: RSIConfig,
    *,
    iteration: int = 0,
    failed_tasks: list[dict[str, Any]] | None = None,
    against_eval: list[dict[str, Any]] | None = None,
    against_pool: list[dict[str, Any]] | None = None,
    topics: list[str] | None = None,
    sources: list[str] | None = None,
    local_paths: list[str | Path] | None = None,
    urls: list[str] | None = None,
    github_repos: list[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[SourceDoc]]:
    """End-to-end external knowledge gathering -> source-grounded RSI tasks."""
    queries = propose_search_queries(
        engine,
        cfg,
        topics=topics,
        failed_tasks=failed_tasks,
    )
    docs = gather_documents(
        cfg,
        queries=queries,
        sources=sources,
        local_paths=local_paths,
        urls=urls,
        github_repos=github_repos,
        environ=environ,
    )
    if not docs:
        return [], []
    tasks = synthesize_tasks(
        engine,
        docs,
        cfg,
        iteration=iteration,
        against_eval=against_eval,
        against_pool=against_pool,
    )
    return tasks, docs
