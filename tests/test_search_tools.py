"""Offline Bing parser/agent checks; no search requests or image downloads."""
import hashlib
from html import escape
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit


ROOT = Path(__file__).resolve().parents[1]


def web_result(url="https://www.python.org/", title="Welcome <strong>Python</strong>",
               snippet="A <em>real</em> programming language"):
    return (f'<li class="b_algo"><a href="https://unrelated.example/">ignored</a>'
            f'<h2><a href="{escape(url, quote=True)}">{title}</a></h2>'
            f'<div class="b_caption"><p>{snippet}</p></div></li>')


def image_result(url="https://images.example/original.png",
                 source="https://source.example/article", title="Original picture"):
    data = escape(json.dumps({"murl": url, "purl": source, "t": title,
                              "turl": "https://thumbnail.example/small.jpg"}), quote=True)
    return f'<a class="iusc" m="{data}"><img src="https://thumbnail.example/small.jpg"></a>'


class FakeWebTools:
    def __init__(self, directory, html, **overrides):
        self.directory = directory
        body = directory / "saved.body"
        body.write_bytes(html.encode("utf-8"))
        self.metadata = directory / "saved.json"
        digest = hashlib.sha256(body.read_bytes()).hexdigest()
        self.observation = {"exit_code": 0, "http_status": 200,
                            "content_type": "text/html; charset=utf-8", "content": "preview",
                            "decoded_path": str(body), "decoded_sha256": digest,
                            "decoded_bytes": body.stat().st_size,
                            "body_path": str(body), "sha256": digest,
                            "metadata_path": str(self.metadata), "bytes": body.stat().st_size,
                            **overrides}
        self.metadata.write_text(json.dumps(self.observation))
        self.calls = []
        self.stats = {"successful_images": 0, "distinct_successful_images": 0}

    def __call__(self, action, remaining):
        self.calls.append((action, remaining))
        return self.observation


class AvailabilityTest(unittest.TestCase):
    def test_search_tools_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("sdbench.search_tools"))


@unittest.skipIf(importlib.util.find_spec("sdbench.search_tools") is None,
                 "search implementation not yet present")
class SearchToolsTest(unittest.TestCase):
    def setUp(self):
        from sdbench.search_tools import SearchTools
        self.SearchTools = SearchTools
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.scratch = tempfile.TemporaryDirectory(
            dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-search-cpu-"))
        self.addCleanup(self.scratch.cleanup)
        self.directory = Path(self.scratch.name)

    def invoke(self, web, action="search_web", query="Python programming logo", **kwargs):
        return self.SearchTools(web, **kwargs)({"action": action, "query": query}, 3)

    def test_web_nested_title_snippet_endpoint_and_original_evidence(self):
        web = FakeWebTools(self.directory, "<ol>" + web_result() + "</ol>")
        prior = web.metadata.read_bytes()
        result = self.invoke(web, query="Python & 中文")
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["provider"], "bing")
        self.assertEqual(result["results"][0]["title"], "Welcome Python")
        self.assertEqual(result["results"][0]["snippet"], "A real programming language")
        self.assertEqual(result["results"][0]["url"], "https://www.python.org/")
        self.assertIn("https://www.python.org/", result["content"])
        self.assertIn("Python & 中文", result["content"])
        requested = web.calls[0][0]
        self.assertEqual(requested["action"], "visit_page")
        self.assertEqual(urlsplit(requested["url"]).netloc, "cn.bing.com")
        self.assertEqual(urlsplit(requested["url"]).path, "/search")
        self.assertEqual(parse_qs(urlsplit(requested["url"]).query)["q"], ["Python & 中文"])
        self.assertLess(web.calls[0][1], 3)
        self.assertEqual(result["endpoint"], requested["url"])
        self.assertEqual(result["metadata_path"], str(web.metadata))
        self.assertEqual(result["sha256"], web.observation["sha256"])
        self.assertEqual(web.metadata.read_bytes(), prior)
        self.assertNotIn("results", web.observation)
        search_path = Path(result["search_metadata_path"])
        self.assertEqual(search_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(search_path.read_text()), result)

    def test_images_return_original_and_source_urls_without_thumbnail_downloads(self):
        web = FakeWebTools(self.directory, image_result())
        result = self.invoke(web, "search_images")
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["results"][0]["image_url"], "https://images.example/original.png")
        self.assertEqual(result["results"][0]["source_url"], "https://source.example/article")
        self.assertNotIn("thumbnail.example", result["content"])
        self.assertIsInstance(result["content"], str)
        self.assertEqual(len(web.calls), 1)
        self.assertEqual(urlsplit(web.calls[0][0]["url"]).path, "/images/search")
        self.assertEqual(web.stats["successful_images"], 0)
        self.assertEqual(web.stats["distinct_successful_images"], 0)

    def test_order_deduplication_and_result_limit(self):
        html = web_result("https://example.org/first") * 2
        html += "".join(web_result(f"https://example.org/{i}") for i in range(8))
        result = self.invoke(FakeWebTools(self.directory, html), max_results=3)
        self.assertEqual([x["url"] for x in result["results"]],
                         ["https://example.org/first", "https://example.org/0", "https://example.org/1"])
        image_html = image_result() * 2 + image_result("https://images.example/second.png")
        result = self.invoke(FakeWebTools(self.directory, image_html), "search_images")
        self.assertEqual(len(result["results"]), 2)

    def test_long_fields_and_context_keep_complete_prefix_results(self):
        html = web_result("https://example.org/" + "x" * 2048)
        html += "".join(web_result(f"https://example.org/{i}", "t" * 10000, "s" * 10000)
                        for i in range(5))
        web = FakeWebTools(self.directory, html)
        web.max_text_chars = 2400
        result = self.invoke(web)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(len(result["results"]), 1)
        first = result["results"][0]
        self.assertEqual(len(first["title"]), 256)
        self.assertEqual(len(first["snippet"]), 1000)
        self.assertEqual(first["url"], "https://example.org/0")
        self.assertLessEqual(len(result["content"]), 2400)
        self.assertEqual(json.loads(result["content"])["results"], result["results"])

    def test_invalid_source_urls_wrappers_and_malformed_image_metadata_are_skipped(self):
        html = "".join(web_result(url) for url in (
            "file:///etc/passwd", "http://127.0.0.1/", "https://user:pass@example.org/",
            "https://cn.bing.com/ck/a?u=unverified", "/ck/a?u=unverified")) + web_result()
        result = self.invoke(FakeWebTools(self.directory, html))
        self.assertEqual([x["url"] for x in result["results"]], ["https://www.python.org/"])
        html = ('<a class="iusc" m="broken JSON"></a>'
                + image_result("http://127.0.0.1/a.png")
                + image_result(source="file:///secret") + image_result())
        result = self.invoke(FakeWebTools(self.directory, html), "search_images")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["title"], "Original picture")

    def test_trailing_dot_bing_wrappers_are_not_web_or_image_sources(self):
        wrappers = ("https://cn.bing.com./ck/a?u=unverified",
                    "https://bing.com./images/search?q=x")
        html = "".join(web_result(url) for url in wrappers) + web_result()
        result = self.invoke(FakeWebTools(self.directory, html))
        self.assertEqual([item["url"] for item in result["results"]],
                         ["https://www.python.org/"])
        html = "".join(image_result(source=url) + image_result(url=url) for url in wrappers)
        result = self.invoke(FakeWebTools(self.directory, html + image_result()), "search_images")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["source_url"], "https://source.example/article")

    def test_challenge_wrong_html_and_no_results_are_explicit_failures(self):
        for html in ("<html><p>nothing here</p></html>",
                     '<html><form id="b_captcha">Verify you are human</form></html>',
                     '<script>var fake="b_algo";</script>',
                     '<form id="b_captcha"></form>' + web_result()):
            with self.subTest(html=html):
                result = self.invoke(FakeWebTools(self.directory, html))
                self.assertNotEqual(result["exit_code"], 0)
                self.assertTrue(result["error_type"])
                self.assertEqual(result["results"], [])
                self.assertTrue(Path(result["search_metadata_path"]).is_file())

    def test_transport_failure_preserves_error_and_http_202_is_rejected(self):
        web = FakeWebTools(self.directory, web_result(), exit_code=1,
                           error_type="TimeoutError", error="deadline", content="timeout")
        result = self.invoke(web)
        self.assertEqual(result["error_type"], "TimeoutError")
        self.assertEqual(result["content"], "timeout")
        self.assertEqual(len(web.calls), 1)
        web = FakeWebTools(self.directory, web_result(), http_status=202)
        result = self.invoke(web)
        self.assertNotEqual(result["exit_code"], 0)
        self.assertTrue(result["error_type"])
        self.assertEqual(result["results"], [])

    def test_invalid_query_action_budget_and_max_results_never_fetch(self):
        web = FakeWebTools(self.directory, web_result())
        tools = self.SearchTools(web)
        for action in ({"action": "search_web", "query": value} for value in
                       ("", "   ", "a" * 513, "line\nbreak", "tab\tquery", "\x00", None, 5)):
            with self.subTest(action=action), self.assertRaises(ValueError):
                tools(action, 3)
        for action in ({"action": "visit_page", "query": "a"},
                       {"action": "search_web", "query": "a", "url": "https://example.org/"}):
            with self.assertRaises(ValueError):
                tools(action, 3)
        for value in (0, -1, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                tools({"action": "search_web", "query": "a"}, value)
        for value in (0, 6, True, 1.5):
            with self.assertRaises(ValueError):
                self.SearchTools(web, max_results=value)
        self.assertEqual(web.calls, [])

    def test_oversized_outside_or_changed_payload_is_rejected(self):
        web = FakeWebTools(self.directory, web_result())
        path = Path(web.observation["decoded_path"])
        for variant in ("oversized", "outside", "changed"):
            with self.subTest(variant=variant):
                web.observation["decoded_path"] = str(path)
                if variant == "oversized":
                    path.write_bytes(b"x" * (3 * 1024 * 1024 + 1))
                elif variant == "outside":
                    web.observation["decoded_path"] = str(ROOT / "AGENTS.md")
                else:
                    path.write_text(web_result("https://changed.example/"))
                result = self.invoke(web)
                self.assertTrue(result["error_type"])
                self.assertEqual(result["results"], [])

    def test_expired_transport_does_not_continue_parsing_and_keeps_evidence(self):
        web = FakeWebTools(self.directory, web_result())
        tools = self.SearchTools(web)
        with patch("sdbench.search_tools.time.monotonic", side_effect=[0, 0, 4, 4, 4, 4]):
            result = tools({"action": "search_web", "query": "Python"}, 3)
        self.assertEqual(result["error_type"], "TimeoutError")
        self.assertTrue(Path(result["search_metadata_path"]).is_file())
        self.assertEqual(result["results"], [])

    def test_search_links_reach_next_agent_request(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 10
            def __init__(self):
                self.requests = []
            def send(self, request):
                self.requests.append(request)
                action = ({"action": "search_images", "query": "Python logo"}
                          if len(self.requests) == 1 else {"action": "finish", "answer": "found"})
                return {"response": {"output_text": json.dumps(action),
                                     "output_token_ids": [1], "timings": {}}, "cycles": []}
        web = FakeWebTools(self.directory, image_result())
        client = Client()
        result = run_agent(client, {
            "request_id": "search-fixture", "benchmark": "fixture", "task_id": "one",
            "turn_id": 0, "messages": [{"role": "user", "content": "Find a logo."}],
            "generation": {"max_new_tokens": 32}}, self.SearchTools(web), "Use search.",
            directory=self.directory / "agent", max_turns=2, max_seconds=5)
        self.assertEqual(result["termination"], "finished")
        content = client.requests[1]["messages"][-1]["content"]
        self.assertIn("https://images.example/original.png", content)
        self.assertIn("https://source.example/article", content)
        self.assertIn("Python logo", content)


if __name__ == "__main__":
    unittest.main()
