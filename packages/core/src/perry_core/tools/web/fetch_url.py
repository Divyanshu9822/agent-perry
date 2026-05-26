"""Fetch a URL and extract its readable content."""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field
from trafilatura import extract, extract_metadata

from perry_core.tools.base import BaseDeclarativeTool, ToolInvocation
from perry_core.tools.types import ToolKind, ToolResult, ToolError, ToolErrorType


_MAX_CACHE_ENTRIES = 64
_FETCH_CACHE: "OrderedDict[str, ToolResult]" = OrderedDict()


def _cache_get(key: str) -> Optional[ToolResult]:
    if key in _FETCH_CACHE:
        _FETCH_CACHE.move_to_end(key)
        return _FETCH_CACHE[key]
    return None


def _cache_put(key: str, value: ToolResult) -> None:
    _FETCH_CACHE[key] = value
    _FETCH_CACHE.move_to_end(key)
    while len(_FETCH_CACHE) > _MAX_CACHE_ENTRIES:
        _FETCH_CACHE.popitem(last=False)


_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_DEFAULT_TIMEOUT = 15.0
_MAX_REDIRECTS = 5
_MAX_BODY_BYTES = 10 * 1024 * 1024
_STREAM_CHUNK_BYTES = 64 * 1024


class FetchUrlParams(BaseModel):
    url: str = Field(..., description="HTTP or HTTPS URL to fetch.")
    extract: str = Field(
        "main",
        description=(
            "'main' (default) extracts the readable article body via trafilatura, "
            "stripping nav, ads, and boilerplate. 'full' returns the entire page "
            "text with comments and less aggressive cleaning."
        ),
    )
    max_chars: int = Field(
        12_000,
        description=(
            "Hard cap on returned content length. Pages longer than this are "
            "truncated with a notice. Default 12000 (~3k tokens)."
        ),
    )

    class Config:
        frozen = True


class FetchUrlInvocation(ToolInvocation[FetchUrlParams, ToolResult]):

    def get_description(self) -> str:
        return (
            f"Fetch {self.params.url} "
            f"(extract={self.params.extract}, max_chars={self.params.max_chars})"
        )

    async def execute(self) -> ToolResult:
        url = self.params.url.strip()

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return _err(
                f"Unsupported URL scheme '{parsed.scheme or '(none)'}'. "
                f"Only http(s) is allowed."
            )
        if not parsed.netloc:
            return _err(f"URL is missing a host: {url}")

        cache_key = f"{url}#{self.params.extract}#{self.params.max_chars}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return ToolResult(
                llm_content=cached.llm_content + "\n\n_(served from session cache)_",
                return_display=cached.return_display,
            )

        # Stream so we can bail at _MAX_BODY_BYTES before decoding or running trafilatura.
        body: Optional[str] = None
        content_type: str = ""
        final_url: str = url
        try:
            async with httpx.AsyncClient(
                timeout=_DEFAULT_TIMEOUT,
                follow_redirects=True,
                max_redirects=_MAX_REDIRECTS,
                headers={
                    "User-Agent": _USER_AGENT,
                    "Accept": "text/html, application/json, text/*, */*",
                    "Accept-Language": "en;q=0.9",
                },
            ) as client:
                async with client.stream("GET", url) as response:
                    if response.status_code >= 400:
                        return _err(
                            f"HTTP {response.status_code} {response.reason_phrase} "
                            f"at {response.url}"
                        )

                    content_type = (
                        (response.headers.get("content-type") or "")
                        .split(";")[0].strip().lower()
                    )
                    final_url = str(response.url)

                    cl_raw = response.headers.get("content-length")
                    if cl_raw:
                        try:
                            if int(cl_raw) > _MAX_BODY_BYTES:
                                return _err(
                                    f"Body too large: server reports "
                                    f"{int(cl_raw):,} bytes (cap "
                                    f"{_MAX_BODY_BYTES // (1024*1024)} MB)."
                                )
                        except ValueError:
                            pass

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes(_STREAM_CHUNK_BYTES):
                        total += len(chunk)
                        if total > _MAX_BODY_BYTES:
                            return _err(
                                f"Body exceeded {_MAX_BODY_BYTES // (1024*1024)} MB "
                                f"cap mid-stream — aborted at {total:,} bytes."
                            )
                        chunks.append(chunk)

                    encoding = response.charset_encoding or "utf-8"
                    body = b"".join(chunks).decode(encoding, errors="replace")
        except httpx.TimeoutException:
            return _err(f"Timed out after {_DEFAULT_TIMEOUT:.0f}s fetching {url}")
        except httpx.TooManyRedirects:
            return _err(f"Too many redirects (> {_MAX_REDIRECTS}) fetching {url}")
        except httpx.RequestError as e:
            return _err(f"Network error fetching {url}: {type(e).__name__}: {e}")

        try:
            content, kind, metadata = _process_body(
                body, content_type, url, self.params.extract
            )
        except _Unsupported as exc:
            return _err(str(exc))

        if not content or not content.strip():
            return _err(
                f"Fetched {url} ({content_type or 'unknown content-type'}, "
                f"{len(body)} bytes raw) but extracted no usable text. "
                f"The page may be JavaScript-rendered or empty."
            )

        original_len = len(content)
        truncated = original_len > self.params.max_chars
        if truncated:
            content = content[: self.params.max_chars].rstrip()
            content += (
                f"\n\n[Content truncated at {self.params.max_chars} chars "
                f"(original was {original_len}). "
                f"Call fetch_url again with a higher max_chars to read more.]"
            )

        result = _build_result(
            url=final_url,
            content=content,
            kind=kind,
            content_type=content_type,
            metadata=metadata,
            truncated=truncated,
            original_len=original_len,
        )
        _cache_put(cache_key, result)
        return result


class _Unsupported(Exception):
    pass


def _process_body(
    body: str, content_type: str, url: str, extract_mode: str
) -> tuple[str, str, dict]:
    """Return (content, kind, metadata) dispatched by content type."""
    if content_type == "application/json":
        return body, "json", {}

    if content_type == "application/pdf":
        raise _Unsupported(
            f"PDF content is not yet supported (URL: {url}). "
            f"Skip this source or convert to HTML first."
        )

    if content_type.startswith("text/html") or "html" in content_type or content_type == "":
        return _extract_html(body, url, extract_mode)

    if content_type.startswith("text/") or content_type in ("application/xml",):
        return body, "text", {}

    raise _Unsupported(
        f"Unsupported content type '{content_type}' at {url}. "
        f"Only HTML, JSON, and plain text are handled."
    )


def _extract_html(html: str, url: str, mode: str) -> tuple[str, str, dict]:
    if mode == "main":
        content = extract(
            html,
            url=url,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_comments=False,
            favor_precision=True,
        )
    else:
        content = extract(
            html,
            url=url,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_comments=True,
            favor_recall=True,
        )

    metadata: dict = {}
    try:
        meta = extract_metadata(html, default_url=url)
        if meta is not None:
            for field in ("title", "author", "date", "sitename", "language", "description"):
                value = getattr(meta, field, None)
                if value:
                    metadata[field] = value
    except Exception:
        pass

    return (content or ""), "html", metadata


def _build_result(
    url: str,
    content: str,
    kind: str,
    content_type: str,
    metadata: dict,
    truncated: bool,
    original_len: int,
) -> ToolResult:
    header_lines = [f"# Source: {url}"]
    if metadata.get("title"):
        header_lines.append(f"**Title:** {metadata['title']}")
    if metadata.get("author"):
        header_lines.append(f"**Author:** {metadata['author']}")
    if metadata.get("date"):
        header_lines.append(f"**Date:** {metadata['date']}")
    if metadata.get("sitename"):
        header_lines.append(f"**Site:** {metadata['sitename']}")
    header_lines.append(f"**Content-Type:** {content_type or 'unknown'}")
    length_note = f"{len(content):,} chars"
    if truncated:
        length_note += f" (truncated from {original_len:,})"
    header_lines.append(f"**Length:** {length_note}")
    header = "\n".join(header_lines)

    llm_content = f"{header}\n\n---\n\n{content}"

    display_title = metadata.get("title") or url
    excerpt = content[:500].strip()
    if len(content) > 500:
        excerpt += "…"
    return_display = f"### 📄 {display_title}\n\n{excerpt}"

    return ToolResult(
        llm_content=llm_content,
        return_display=return_display,
    )


def _err(msg: str) -> ToolResult:
    return ToolResult(
        llm_content=f"Error: {msg}",
        return_display=f"❌ {msg}",
        error=ToolError(message=msg, type=ToolErrorType.EXECUTION_FAILED),
    )


class FetchUrlTool(BaseDeclarativeTool[FetchUrlParams, ToolResult]):

    def __init__(self):
        super().__init__(
            name="fetch_url",
            display_name="Fetch URL",
            description=(
                "Fetch an HTTP(S) URL and return its readable content. "
                "Use this AFTER web_search to actually read the page contents — "
                "search only returns titles and snippets; this returns the full text. "
                "For HTML pages, returns markdown of the main article body by default "
                "(extract='main'), with metadata (title, author, date, sitename) for "
                "citations. Use extract='full' for the entire page. Also handles JSON "
                "and plain text. PDFs and JavaScript-rendered pages are not supported. "
                "Results are cached for the session."
            ),
            kind=ToolKind.READ,
            parameter_schema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP or HTTPS URL to fetch.",
                    },
                    "extract": {
                        "type": "string",
                        "enum": ["main", "full"],
                        "description": (
                            "'main' (default) extracts just the readable article body; "
                            "'full' returns the entire page text."
                        ),
                        "default": "main",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": (
                            "Hard cap on returned content length. Longer pages are "
                            "truncated. Default 12000."
                        ),
                        "default": 12000,
                        "minimum": 500,
                        "maximum": 50000,
                    },
                },
                "required": ["url"],
            },
            params_model=FetchUrlParams,
        )

    def _validate_value_constraints(self, params: dict) -> Optional[str]:
        url = (params.get("url") or "").strip()
        if not url:
            return "URL cannot be empty"
        if not (url.startswith("http://") or url.startswith("https://")):
            return f"URL must start with http:// or https:// (got: {url[:40]}…)"
        extract_mode = params.get("extract", "main")
        if extract_mode not in ("main", "full"):
            return f"extract must be 'main' or 'full' (got: {extract_mode!r})"
        return None

    def create_invocation(self, params: FetchUrlParams) -> ToolInvocation:
        return FetchUrlInvocation(params)
