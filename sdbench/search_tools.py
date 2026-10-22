"""Minimal Bing regional HTML search over a caller-owned WebTools budget.

Candidates are links, not image observations. No candidate is downloaded here.
The parser supports the observed b_algo/iusc layouts and skips Bing wrappers.
"""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import time
import unicodedata
from urllib.parse import urlencode, urljoin, urlsplit
import uuid

from .web_tools import ROOT, _private_file, validate_url


MAX_HTML_BYTES = 3 * 1024 * 1024
PROVIDER = "https://cn.bing.com"


class SearchResultsError(ValueError):
    """Controlled parse diagnostic suitable for the observation archive."""


def _check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("search deadline exceeded")


def _source_url(value):
    if not isinstance(value, str) or len(value) > 2048:
        return None
    try:
        url = validate_url(urljoin(PROVIDER, value))
    except ValueError:
        return None
    host = urlsplit(url).hostname.rstrip(".")
    # Bing's internal redirect/detail URLs are not independently verified sources.
    if host == "bing.com" or host.endswith(".bing.com"):
        return None
    return url if len(url) <= 2048 else None


def _clean(text, limit):
    return " ".join(text.split())[:limit]


class _BingResults(HTMLParser):
    def __init__(self, action, max_results):
        super().__init__(convert_charrefs=True)
        self.action, self.max_results = action, max_results
        self.results, self.seen = [], set()
        self.hidden = 0
        self.challenge = False
        self.document_title, self.in_document_title = "", False
        self.item = None
        self.li_depth = 0
        self.in_h2 = self.in_anchor = self.in_p = False

    def _add(self, result, key):
        if key not in self.seen and len(self.results) < self.max_results:
            self.seen.add(key)
            self.results.append(result)

    def _finish_web(self):
        if self.item:
            url = _source_url(self.item["url"])
            title = _clean(self.item["title"], 256)
            if url and title:
                self._add({"title": title, "url": url,
                           "snippet": _clean(self.item["snippet"], 1000)}, url)
        self.item = None
        self.in_h2 = self.in_anchor = self.in_p = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"script", "style"}:
            self.hidden += 1
        if self.hidden:
            return
        marker = (attrs.get("id", "") + " " + attrs.get("class", "")).lower()
        if "captcha" in marker or "challenge-form" in marker or "cf-chl" in marker:
            self.challenge = True
        if tag == "title":
            self.in_document_title = True
        classes = attrs.get("class", "").split()
        if self.action == "search_images":
            if tag == "a" and "iusc" in classes:
                try:
                    item = json.loads(attrs.get("m", ""))
                    image_url = _source_url(item.get("murl"))
                    source_url = _source_url(item.get("purl"))
                    title = item.get("t")
                    if image_url and source_url and isinstance(title, str) and title.strip():
                        self._add({"title": _clean(title, 256), "image_url": image_url,
                                   "source_url": source_url}, image_url)
                except (ValueError, TypeError, AttributeError, RecursionError):
                    pass  # Bad candidate metadata does not invalidate other candidates.
            return
        if tag == "li" and "b_algo" in classes:
            self._finish_web()
            self.item = {"title": "", "url": None, "snippet": ""}
            self.li_depth = 1
        elif self.item is not None:
            if tag == "li":
                self.li_depth += 1
            elif tag == "h2":
                self.in_h2 = True
            elif tag == "a" and self.in_h2 and self.item["url"] is None:
                self.item["url"] = attrs.get("href", "")
                self.in_anchor = True
            elif tag == "p":
                self.in_p = True

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
            return
        if self.hidden:
            return
        if tag == "title":
            self.in_document_title = False
        if self.item is None:
            return
        if tag == "li":
            self.li_depth -= 1
            if self.li_depth <= 0:
                self._finish_web()
        elif tag == "h2":
            self.in_h2 = self.in_anchor = False
        elif tag == "a":
            self.in_anchor = False
        elif tag == "p":
            self.in_p = False

    def handle_data(self, data):
        if self.hidden:
            return
        if self.in_document_title:
            self.document_title += data[:max(0, 512 - len(self.document_title))]
        if self.item is not None:
            if self.in_anchor:
                self.item["title"] += data[:max(0, 256 - len(self.item["title"]))]
            if self.in_p:
                self.item["snippet"] += data[:max(0, 1000 - len(self.item["snippet"]))]


def _parse_results(html, action, max_results, deadline):
    parser = _BingResults(action, max_results)
    for offset in range(0, len(html), 16384):
        _check_time(deadline)
        parser.feed(html[offset:offset + 16384])
    parser.close()
    parser._finish_web()
    _check_time(deadline)
    title = parser.document_title.lower()
    if parser.challenge or any(term in title for term in
                               ("captcha", "verify you are human", "human verification", "人机验证")):
        raise SearchResultsError("search challenge page detected")
    if not parser.results:
        raise SearchResultsError("no usable search results in the archived HTML")
    return parser.results


class SearchTools:
    """Execute search_web/search_images using the supplied shared WebTools."""

    def __init__(self, web_tools, max_results=5):
        if type(max_results) is not int or not 1 <= max_results <= 5:
            raise ValueError("max_results must be an integer in [1, 5]")
        directory = Path(web_tools.directory).absolute()
        if (directory.resolve() != directory or ROOT / "outputs" not in directory.parents
                or not directory.is_dir() or not callable(web_tools)):
            raise ValueError("search requires WebTools with a real project outputs directory")
        self.web_tools, self.directory, self.max_results = web_tools, directory, max_results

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
        query = query.strip()
        endpoint = PROVIDER + ("/search?" if action["action"] == "search_web"
                               else "/images/search?") + urlencode({"q": query})
        deadline = started + remaining_seconds
        reserve = min(0.25, remaining_seconds * 0.1)
        metadata = self.directory / (time.strftime("%Y%m%d-%H%M%S")
                                     + ".search." + uuid.uuid4().hex + ".json")
        result = {"provider": "bing", "endpoint": endpoint, "query": query,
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
                                             action["action"], self.max_results, deadline)
                    limit = getattr(self.web_tools, "max_text_chars", 16000)
                    while results:
                        content = json.dumps({"provider": "bing", "endpoint": endpoint,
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
