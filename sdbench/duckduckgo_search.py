"""DuckDuckGo Lite web search and explicit Bing image search on one budget.

The web parser supports the archived result-link/result-snippet layout. It
unwraps one observed DuckDuckGo /l/ redirect without fetching the destination.
There is no provider fallback, retry or separate download budget.
"""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
import uuid

from .search_tools import MAX_HTML_BYTES, SearchResultsError, SearchTools
from .web_tools import _private_file, validate_url


PROVIDER = "duckduckgo-lite"
ENDPOINT = "https://lite.duckduckgo.com/lite/"


def _check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("search deadline exceeded")


def _is_internal(url):
    host = urlsplit(url).hostname.rstrip(".").lower()
    return host == "duckduckgo.com" or host.endswith(".duckduckgo.com")


def _source_url(value):
    if (not isinstance(value, str) or len(value) > 8192 or "\\" in value
            or any(ord(char) <= 32 or ord(char) == 127 for char in value)):
        return None
    try:
        url = validate_url(urljoin(ENDPOINT, value))
        parts = urlsplit(url)
        if _is_internal(url):
            # This is the sole redirect shape observed in the archived Lite HTML.
            if parts.hostname.rstrip(".").lower() != "duckduckgo.com" or parts.path != "/l/":
                return None
            if re.search(r"%(?![0-9a-fA-F]{2})", parts.query):
                return None
            query = parse_qs(parts.query, keep_blank_values=True, errors="strict")
            targets = query.get("uddg", [])
            if len(targets) != 1:
                return None
            # parse_qs performs the only percent decode. HTMLParser already
            # decoded HTML entities in href, so neither operation is repeated.
            url = validate_url(targets[0])
            if _is_internal(url):
                return None
        return url if len(url) <= 2048 else None
    except (ValueError, UnicodeError):
        return None


def _clean(text, limit):
    return " ".join(text.split())[:limit]


class _LiteResults(HTMLParser):
    def __init__(self, max_results):
        super().__init__(convert_charrefs=True)
        self.max_results = max_results
        self.results, self.seen = [], set()
        self.item = None
        self.in_anchor = self.in_snippet = False
        self.hidden = 0
        self.challenge = False
        self.document_title, self.in_document_title = "", False

    def _finish_item(self):
        if self.item is not None:
            url = _source_url(self.item["url"])
            title = _clean(self.item["title"], 256)
            if url and title and url not in self.seen and len(self.results) < self.max_results:
                self.seen.add(url)
                self.results.append({"title": title, "url": url,
                                     "snippet": _clean(self.item["snippet"], 1000)})
        self.item = None
        self.in_anchor = self.in_snippet = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"script", "style"}:
            self.hidden += 1
        if self.hidden:
            return
        marker = (attrs.get("id", "") + " " + attrs.get("class", "")).lower()
        if any(term in marker for term in ("captcha", "challenge-form", "anomaly-modal", "cf-chl")):
            self.challenge = True
        if tag == "title":
            self.in_document_title = True
        classes = attrs.get("class", "").split()
        if tag == "a" and "result-link" in classes:
            self._finish_item()
            self.item = {"url": attrs.get("href", ""), "title": "", "snippet": ""}
            self.in_anchor = True
        elif tag == "td" and "result-snippet" in classes and self.item is not None:
            self.in_snippet = True

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
            return
        if self.hidden:
            return
        if tag == "title":
            self.in_document_title = False
        elif tag == "a":
            self.in_anchor = False
        elif tag == "td":
            self.in_snippet = False

    def handle_data(self, data):
        if self.hidden:
            return
        if self.in_document_title:
            self.document_title += data[:max(0, 512 - len(self.document_title))]
        if self.item is not None:
            if self.in_anchor:
                self.item["title"] += data[:max(0, 256 - len(self.item["title"]))]
            if self.in_snippet:
                self.item["snippet"] += data[:max(0, 1000 - len(self.item["snippet"]))]


def _parse_results(html, max_results, deadline):
    parser = _LiteResults(max_results)
    for offset in range(0, len(html), 16384):
        _check_time(deadline)
        parser.feed(html[offset:offset + 16384])
    parser.close()
    parser._finish_item()
    _check_time(deadline)
    title = parser.document_title.lower()
    if parser.challenge or any(term in title for term in
                               ("captcha", "verify you are human", "human verification", "人机验证")):
        raise SearchResultsError("search challenge page detected")
    if not parser.results:
        raise SearchResultsError("no usable search results in the archived HTML")
    return parser.results


class DuckDuckGoSearchTools:
    """Callable ``(action, remaining_seconds)``; web Lite, images existing Bing.

    ``web_tools`` is the same caller-owned WebTools used for page/image visits.
    ``max_results`` accepts integers 1..5, matching SearchTools's public API.
    """

    def __init__(self, web_tools, max_results=5):
        # Reuse the existing constructor's directory and result-count contract.
        self.image_search = SearchTools(web_tools, max_results=max_results)
        self.web_tools = web_tools
        self.directory = self.image_search.directory
        self.max_results = max_results

    def __call__(self, action, remaining_seconds):
        started = time.monotonic()
        if (type(remaining_seconds) not in (int, float) or not math.isfinite(remaining_seconds)
                or remaining_seconds <= 0):
            raise ValueError("remaining_seconds must be positive and finite")
        if (not isinstance(action, dict) or set(action) != {"action", "query"}
                or action["action"] not in ("search_web", "search_images")):
            raise ValueError("search requires only an action and query")
        query = action["query"]
        if (not isinstance(query, str) or not query.strip() or len(query) > 512
                or any(unicodedata.category(char).startswith("C") for char in query)):
            raise ValueError("query must contain 1..512 characters without controls")
        if action["action"] == "search_images":
            return self.image_search(action, remaining_seconds - (time.monotonic() - started))
        endpoint = ENDPOINT + "?" + urlencode({"q": query})
        deadline = started + remaining_seconds
        reserve = min(0.25, remaining_seconds * 0.1)
        metadata = self.directory / (time.strftime("%Y%m%d-%H%M%S")
                                     + ".search." + uuid.uuid4().hex + ".json")
        result = {"provider": PROVIDER, "endpoint": endpoint, "query": query,
                  "action": action["action"], "results": [],
                  "search_metadata_path": str(metadata)}
        with _private_file(metadata) as stream:
            try:
                fetch = self.web_tools({"action": "visit_page", "url": endpoint},
                                       deadline - time.monotonic() - reserve)
                result = {**fetch, **result}
                _check_time(deadline)
                if fetch.get("exit_code") == 0 and not fetch.get("error_type"):
                    if fetch.get("http_status") != 200:
                        raise SearchResultsError("search requires HTTP 200")
                    if fetch.get("content_type", "").split(";", 1)[0].lower() \
                            not in {"text/html", "application/xhtml+xml"}:
                        raise SearchResultsError("search requires an HTML response")
                    path = Path(fetch["decoded_path"]).absolute()
                    if (path.resolve() != path or self.directory not in path.parents
                            or not path.is_file() or path.stat().st_size > MAX_HTML_BYTES):
                        raise SearchResultsError("search payload path or size is invalid")
                    with path.open("rb") as body:
                        raw = body.read(MAX_HTML_BYTES + 1)
                    if (len(raw) > MAX_HTML_BYTES or len(raw) != fetch["decoded_bytes"]
                            or hashlib.sha256(raw).hexdigest() != fetch["decoded_sha256"]):
                        raise SearchResultsError("search payload does not match download evidence")
                    results = _parse_results(raw.decode("utf-8", errors="replace"),
                                             self.max_results, deadline)
                    limit = getattr(self.web_tools, "max_text_chars", 16000)
                    while results:
                        content = json.dumps({"provider": PROVIDER, "endpoint": endpoint,
                                              "query": query, "results": results}, ensure_ascii=False)
                        if len(content) <= limit:
                            break
                        results.pop()
                    if not results:
                        raise SearchResultsError("search results exceed the context budget")
                    _check_time(deadline)
                    result.update(results=results, content=content)
            except Exception as error:
                result.update(exit_code=1, error_type=type(error).__name__, results=[],
                              error=str(error) if isinstance(error, SearchResultsError)
                              else "search operation failed or exceeded its deadline")
                result["content"] = "Search error: " + result["error"]
            result["search_elapsed_seconds"] = time.monotonic() - started
            stream.write(json.dumps(result, ensure_ascii=True, allow_nan=False).encode("utf-8"))
        return result
