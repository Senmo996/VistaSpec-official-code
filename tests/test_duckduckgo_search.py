"""Offline DuckDuckGo Lite search checks; no network, models or GPU."""
import gzip
import hashlib
from html import escape
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, quote, urlsplit

import test_web_tools as web_fixture
from test_search_tools import FakeWebTools, image_result
from test_web_tools import response


ROOT = Path(__file__).resolve().parents[1]


def lite_result(url="https://www.python.org/", title="Welcome <b>Python</b>",
                snippet="A <em>real</em> programming language"):
    return (f'<tr><td>1.&nbsp;</td><td><a class="result-link" '
            f'href="{escape(url, quote=True)}">{title}</a></td></tr>'
            f'<tr><td>&nbsp;</td><td class="result-snippet">{snippet}</td></tr>'
            '<tr><td></td><td><span class="link-text">display only</span></td></tr>')


def wrapper(url):
    return "//duckduckgo.com/l/?uddg=" + quote(url, safe="") + "&rut=observed-hash"


class AvailabilityTest(unittest.TestCase):
    def test_duckduckgo_search_adapter_exists(self):
        self.assertIsNotNone(importlib.util.find_spec("sdbench.duckduckgo_search"))


@unittest.skipIf(importlib.util.find_spec("sdbench.duckduckgo_search") is None,
                 "DuckDuckGo Lite adapter not implemented yet")
class DuckDuckGoSearchTest(unittest.TestCase):
    def setUp(self):
        from sdbench.duckduckgo_search import DuckDuckGoSearchTools
        from sdbench.web_tools import WebTools
        self.SearchTools, self.WebTools = DuckDuckGoSearchTools, WebTools
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=parent, prefix="duck-lite-cpu-")
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.requests = []

    def transport(self, **fixture):
        fixture.setdefault("responses", [response(lite_result().encode(), mime="text/html")])
        requests = self.requests

        def command(tools, config):
            requests.append(config.copy())
            return [sys.executable, "-B", "-c", web_fixture.FAKE_TRANSPORT,
                    json.dumps(config), json.dumps(fixture)]
        return patch.object(self.WebTools, "_command", command)

    def invoke(self, web, query="Python programming logo", *, action="search_web", **kwargs):
        return self.SearchTools(web, **kwargs)({"action": action, "query": query}, 3)

    def test_real_webtools_nested_fields_full_query_and_wire_evidence(self):
        url = "https://www.python.org/doc/a%2Fb?q=one&lang=中文"
        html = ('<html><title>Results at DuckDuckGo</title><table>'
                '<tr><td><a href="https://unrelated.example/">ignored</a></td></tr>'
                + lite_result(wrapper(url)) + '</table></html>').encode()
        wire = gzip.compress(html, mtime=1)
        item = response(wire, mime="text/html; charset=utf-8")
        item["headers"] = {"Content-Encoding": "gzip"}
        query = '  "Python" & 中文 + exact  '
        web = self.WebTools(self.directory)
        with self.transport(responses=[item]):
            result = self.invoke(web, query)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["provider"], "duckduckgo-lite")
        self.assertEqual(result["query"], query)
        self.assertEqual(result["results"], [{"title": "Welcome Python", "url": url,
                                             "snippet": "A real programming language"}])
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        parts = urlsplit(request["url"])
        self.assertEqual((parts.scheme, parts.netloc, parts.path),
                         ("https", "lite.duckduckgo.com", "/lite/"))
        self.assertEqual(parse_qs(parts.query)["q"], [query])
        self.assertEqual(request["action"], "visit_page")
        self.assertLess(request["timeout_seconds"], 3)
        self.assertEqual(result["endpoint"], request["url"])
        self.assertEqual(Path(result["body_path"]).read_bytes(), wire)
        self.assertEqual(Path(result["decoded_path"]).read_bytes(), html)
        self.assertEqual(result["sha256"], hashlib.sha256(wire).hexdigest())
        self.assertEqual(result["decoded_sha256"], hashlib.sha256(html).hexdigest())
        original = json.loads(Path(result["metadata_path"]).read_text())
        self.assertNotIn("provider", original)
        self.assertNotIn("results", original)
        saved = Path(result["search_metadata_path"])
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(saved.read_text()), result)
        self.assertEqual(json.loads(result["content"])["results"], result["results"])
        self.assertEqual(web.stats["calls"], 1)
        self.assertEqual(web.stats["successful_images"], 0)

    def test_order_deduplication_and_snippets_do_not_cross_invalid_candidates(self):
        html = lite_result(wrapper("https://first.example/a"), "First", "first snippet")
        html += lite_result("http://127.0.0.1/", "Invalid", "wrong snippet")
        html += lite_result("https://first.example/a", "Duplicate", "duplicate snippet")
        html += "".join(lite_result(f"https://example.org/{i}", f"Title {i}", f"Snippet {i}")
                        for i in range(8))
        result = self.invoke(FakeWebTools(self.directory, html), max_results=3)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["results"], [
            {"title": "First", "url": "https://first.example/a", "snippet": "first snippet"},
            {"title": "Title 0", "url": "https://example.org/0", "snippet": "Snippet 0"},
            {"title": "Title 1", "url": "https://example.org/1", "snippet": "Snippet 1"}])

    def test_unsafe_internal_nested_and_malformed_wrappers_are_skipped(self):
        urls = ["file:///etc/passwd", "http://127.0.0.1/", "http://10.0.0.1/",
                "https://user:pass@example.org/", "https://example.org/line\nbreak",
                "https://duckduckgo.com/", "https://lite.duckduckgo.com./lite/?q=x",
                "/lite/?q=x", "/l/?rut=no-destination", "//duckduckgo.com/l/?uddg=",
                "//duckduckgo.com/l/?uddg=https%ZZinvalid", "https://example.org/" + "x" * 2048,
                "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example&uddg=https%3A%2F%2Fb.example",
                "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example&uddg=",
                "https://duckduckgo.com/not-l/?uddg=https%3A%2F%2Fa.example",
                wrapper("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example"),
                wrapper("https://user:pass@example.org/"), wrapper("http://192.168.1.1/"),
                wrapper("https%3A%2F%2Fdouble-encoded.example%2F"),
                wrapper("https://example.org/with\x00control")]
        html = "".join(lite_result(url) for url in urls) + lite_result()
        result = self.invoke(FakeWebTools(self.directory, html))
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual([item["url"] for item in result["results"]], ["https://www.python.org/"])

    def test_safe_direct_external_anchor_and_single_decode_preserve_url_entities(self):
        target = "https://source.example/a%2Fb?x=one%26two&entity=%26amp%3B"
        html = lite_result(wrapper(target)) + lite_result("//other.example/path?x=1&y=2")
        result = self.invoke(FakeWebTools(self.directory, html))
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual([item["url"] for item in result["results"]],
                         [target, "https://other.example/path?x=1&y=2"])

    def test_long_fields_context_budget_keeps_complete_prefix(self):
        html = "".join(lite_result(f"https://example.org/{i}", "t" * 5000, "s" * 5000)
                        for i in range(5))
        web = FakeWebTools(self.directory, html)
        web.max_text_chars = 2400
        result = self.invoke(web)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(len(result["results"][0]["title"]), 256)
        self.assertEqual(len(result["results"][0]["snippet"]), 1000)
        self.assertLessEqual(len(result["content"]), 2400)

    def test_challenge_wins_over_results_and_scripts_are_ignored(self):
        for challenge in ('<form id="challenge-form"></form>',
                          '<div class="anomaly-modal__modal"></div>',
                          '<div id="captcha"></div>', '<title>Verify you are human</title>'):
            with self.subTest(challenge=challenge):
                result = self.invoke(FakeWebTools(self.directory, lite_result() + challenge))
                self.assertEqual(result["exit_code"], 1)
                self.assertEqual(result["error_type"], "SearchResultsError")
                self.assertIn("challenge", result["error"])
                self.assertEqual(result["results"], [])
        html = '<script>' + lite_result("https://fake.example/") + '</script>'
        html += '<style>' + lite_result("https://css.example/") + '</style>' + lite_result()
        result = self.invoke(FakeWebTools(self.directory, html))
        self.assertEqual([item["url"] for item in result["results"]], ["https://www.python.org/"])

    def test_empty_unrecognized_and_context_too_small_fail_explicitly(self):
        for html in ("", "<html>No results found</html>", '<td class="result-snippet">orphan</td>',
                     '<a class="result-link" href="https://example.org/"></a>'):
            with self.subTest(html=html):
                result = self.invoke(FakeWebTools(self.directory, html))
                self.assertEqual(result["exit_code"], 1)
                self.assertIn("no usable search results", result["error"])
                self.assertEqual(result["results"], [])
        web = FakeWebTools(self.directory, lite_result())
        web.max_text_chars = 1
        result = self.invoke(web)
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("context budget", result["error"])

    def test_non_200_and_non_html_are_not_parsed_or_retried(self):
        for overrides in ({"http_status": 202}, {"content_type": "text/plain"}):
            with self.subTest(overrides=overrides):
                web = FakeWebTools(self.directory, lite_result(), **overrides)
                result = self.invoke(web)
                self.assertEqual(result["exit_code"], 1)
                self.assertEqual(result["results"], [])
                self.assertEqual(len(web.calls), 1)

    def test_transport_error_remains_original_and_never_falls_back(self):
        web = FakeWebTools(self.directory, lite_result(), exit_code=1,
                           error_type="TimeoutError", error="deadline", content="timeout")
        prior = web.metadata.read_bytes()
        result = self.invoke(web)
        self.assertEqual(result["error_type"], "TimeoutError")
        self.assertEqual(result["content"], "timeout")
        self.assertEqual(result["provider"], "duckduckgo-lite")
        self.assertEqual(len(web.calls), 1)
        self.assertEqual(web.metadata.read_bytes(), prior)

    def test_corrupt_oversized_or_outside_payload_rejected(self):
        for variant in ("changed", "oversized", "outside", "size", "hash"):
            with self.subTest(variant=variant):
                web = FakeWebTools(self.directory, lite_result())
                path = Path(web.observation["decoded_path"])
                if variant == "changed":
                    path.write_text(lite_result("https://changed.example/"))
                elif variant == "oversized":
                    path.write_bytes(b"x" * (3 * 1024 * 1024 + 1))
                elif variant == "outside":
                    web.observation["decoded_path"] = str(ROOT / "AGENTS.md")
                elif variant == "size":
                    web.observation["decoded_bytes"] += 1
                else:
                    web.observation["decoded_sha256"] = "0" * 64
                result = self.invoke(web)
                self.assertEqual(result["exit_code"], 1)
                self.assertEqual(result["results"], [])
                self.assertEqual(len(web.calls), 1)

    def test_invalid_input_never_fetches(self):
        web = FakeWebTools(self.directory, lite_result())
        search = self.SearchTools(web)
        for query in ("", " ", "x" * 513, "line\nbreak", "tab\tquery", "\x00", None, 3):
            with self.subTest(query=query), self.assertRaises(ValueError):
                search({"action": "search_web", "query": query}, 3)
        for seconds in (0, -1, True, float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                search({"action": "search_web", "query": "valid"}, seconds)
        for action in ({"action": "visit_page", "query": "valid"},
                       {"action": "search_web", "query": "valid", "url": "https://example.org"}):
            with self.assertRaises(ValueError):
                search(action, 3)
        for limit in (0, 6, True, 1.5):
            with self.assertRaises(ValueError):
                self.SearchTools(web, max_results=limit)
        self.assertEqual(web.calls, [])

    def test_expired_transport_keeps_evidence_and_chunked_parse_checks_deadline(self):
        web = FakeWebTools(self.directory, lite_result())
        search = self.SearchTools(web)
        with patch("sdbench.duckduckgo_search.time.monotonic", side_effect=[0, 0, 4, 4, 4]):
            result = search({"action": "search_web", "query": "Python"}, 3)
        self.assertEqual(result["error_type"], "TimeoutError")
        self.assertEqual(result["metadata_path"], str(web.metadata))
        self.assertTrue(Path(result["search_metadata_path"]).is_file())
        from sdbench.duckduckgo_search import _parse_results
        # The deadline expires between chunks, although a result already exists.
        html = lite_result() + (" " * 40000)
        with patch("sdbench.duckduckgo_search.time.monotonic", side_effect=[0, 4]):
            with self.assertRaises(TimeoutError):
                _parse_results(html, 5, 3)

    def test_images_delegate_to_bing_and_share_web_call_budget(self):
        web = self.WebTools(self.directory, max_calls=2)
        search = self.SearchTools(web)
        with self.transport():
            first = search({"action": "search_web", "query": "Python"}, 3)
        with self.transport(responses=[response(image_result().encode(), mime="text/html")]):
            image = search({"action": "search_images", "query": "Python picture"}, 3)
            exhausted = search({"action": "search_web", "query": "Python again"}, 3)
        self.assertEqual(first["exit_code"], 0, first)
        self.assertEqual(image["exit_code"], 0, image)
        self.assertEqual(image["provider"], "bing")
        self.assertEqual(image["results"][0]["image_url"], "https://images.example/original.png")
        self.assertEqual(urlsplit(self.requests[1]["url"]).netloc, "cn.bing.com")
        self.assertEqual(urlsplit(self.requests[1]["url"]).path, "/images/search")
        self.assertEqual(web.stats["calls"], 2)
        self.assertEqual(web.stats["successful_images"], 0)
        self.assertEqual(exhausted["exit_code"], 1)
        self.assertEqual(len(self.requests), 2)


if __name__ == "__main__":
    unittest.main()
