"""Offline CPU checks for real web observations; no external network requests."""
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zlib


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_URL = "https://public.example/start"
# The subprocess still runs production URL checks, body reading, extraction and
# Pillow. Only DNS and the HTTP transport are replaced by in-memory fixtures.
FAKE_TRANSPORT = r"""
import base64, io, json, os, socket, sys, time
from email.message import Message
from sdbench import web_fetch
fixture = json.loads(sys.argv[2])
def resolve(*args, **kwargs):
    if fixture.get("forbid_dns"):
        raise AssertionError("local target DNS must not run")
    if fixture.get("hang") == "dns":
        time.sleep(10)
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (fixture.get("ip", "8.8.8.8"), 443))]
socket.getaddrinfo = resolve
web_fetch.urllib.request.getproxies = lambda: fixture.get("proxies", {})
web_fetch.urllib.request.proxy_bypass = lambda host: fixture.get("proxy_bypass", False)
class Response:
    def __init__(self, item):
        self.status = item.get("status", 200)
        self.headers = Message()
        self.headers["Content-Type"] = item.get("mime", "text/plain")
        if "location" in item:
            self.headers["Location"] = item["location"]
        for key, value in item.get("headers", {}).items():
            self.headers[key] = value
        for key, value in item.get("extra_headers", []):
            self.headers[key] = value
        self.body = io.BytesIO(base64.b64decode(item.get("body", "")))
        self.read_count = 0
    def read(self, count):
        self.read_count += 1
        if fixture.get("hang") == "read" and self.read_count > 1:
            time.sleep(10)
        if fixture.get("fail_read") and self.read_count > 1:
            raise OSError("proxy-secret-must-not-appear")
        return self.body.read(min(count, fixture.get("chunk_size", count)))
    read1 = read
    def close(self):
        pass
class Opener:
    def __init__(self):
        self.index = 0
    def open(self, request, timeout):
        item = fixture["responses"][self.index]
        self.index += 1
        return Response(item)
web_fetch.urllib.request.build_opener = lambda *args: Opener()
if fixture.get("hang") == "decode":
    from PIL import Image
    Image.open = lambda *args, **kwargs: time.sleep(10)
if fixture.get("pid_path"):
    with open(fixture["pid_path"], "w") as stream:
        stream.write(str(os.getpid()))
web_fetch.main(json.loads(sys.argv[1]))
"""


def response(body=b"hello", *, status=200, mime="text/plain", location=None):
    result = {"body": base64.b64encode(body).decode("ascii"),
              "status": status, "mime": mime}
    if location is not None:
        result["location"] = location
    return result


class AvailabilityTest(unittest.TestCase):
    def test_web_tools_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("sdbench.web_tools"))


@unittest.skipIf(importlib.util.find_spec("sdbench.web_tools") is None,
                 "web observation implementation not yet present")
class WebToolsTest(unittest.TestCase):
    def setUp(self):
        from sdbench.web_tools import WebTools
        self.WebTools = WebTools
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.scratch = tempfile.TemporaryDirectory(
            dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-web-cpu-"))
        self.addCleanup(self.scratch.cleanup)
        self.directory = Path(self.scratch.name)

    def transport(self, **fixture):
        fixture.setdefault("responses", [response()])
        def command(tools, config):
            return [sys.executable, "-B", "-c", FAKE_TRANSPORT,
                    json.dumps(config), json.dumps(fixture)]
        return patch.object(self.WebTools, "_command", command)

    def invoke(self, tools, action="visit_page", url=PUBLIC_URL, seconds=3):
        return tools({"action": action, "url": url}, seconds)

    @staticmethod
    def image_bytes():
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (3, 2), "blue").save(stream, format="PNG")
        return stream.getvalue()

    def test_import_is_standard_library_only(self):
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; import sdbench.web_tools; "
             "assert 'torch' not in sys.modules; assert 'PIL' not in sys.modules"],
            capture_output=True, text=True, timeout=3, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_html_uses_final_url_and_ignores_script_and_style(self):
        body = (b"<html><style>hidden-css</style><script>hidden-js</script>"
                b"<h1>Visible &amp; real</h1><a href='../guide'>Guide</a>"
                b"<img src='photo.png'><p>Tail</p></html>")
        tools = self.WebTools(self.directory)
        with self.transport(responses=[
                response(status=302, location="/docs/index"),
                response(body, mime="text/html; charset=utf-8")]):
            result = self.invoke(tools)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertIn("Visible & real", result["content"])
        self.assertNotIn("hidden-", result["content"])
        self.assertEqual(result["final_url"], "https://public.example/docs/index")
        self.assertEqual(result["links"], ["https://public.example/guide"])
        self.assertEqual(result["images"], ["https://public.example/docs/photo.png"])
        self.assertEqual(len(result["redirects"]), 1)
        self.assertEqual(Path(result["body_path"]).read_bytes(), body)
        self.assertEqual(result["bytes"], len(body))
        self.assertEqual(json.loads(Path(result["metadata_path"]).read_text()), result)
        for path in self.directory.iterdir():
            self.assertEqual(path.stat().st_mode & 0o777, 0o600, path)

    def test_image_is_original_and_duplicate_hash_is_counted_once(self):
        original = self.image_bytes()
        tools = self.WebTools(self.directory)
        with self.transport(responses=[response(original, mime="image/png")]):
            first = self.invoke(tools, "view_image")
            second = self.invoke(tools, "view_image")
        for result in (first, second):
            self.assertEqual(result["exit_code"], 0, result)
            self.assertEqual([block["type"] for block in result["content"]], ["text", "image"])
            path = Path(result["content"][1]["path"])
            self.assertTrue(path.is_absolute())
            self.assertEqual(path.read_bytes(), original)
        self.assertNotEqual(first["body_path"], second["body_path"])
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertEqual(tools.stats["successful_images"], 2)
        self.assertEqual(tools.stats["distinct_successful_images"], 1)
        self.assertEqual(tools.stats["bytes_downloaded"], len(original) * 2)

    def test_gzip_html_uses_decoded_content_and_preserves_original_wire_body(self):
        decoded = b"<p>Actual text</p><a href='/guide'>Guide</a><img src='/photo.png'>"
        wire = gzip.compress(decoded, mtime=1)
        fixture = response(wire, mime="text/html")
        fixture["headers"] = {"Content-Encoding": "gzip"}
        with self.transport(responses=[fixture]):
            result = self.invoke(self.WebTools(self.directory))
        self.assertEqual(result["exit_code"], 0, result)
        self.assertIn("Actual text", result["content"])
        self.assertEqual(result["images"], ["https://public.example/photo.png"])
        self.assertEqual(result["links"], ["https://public.example/guide"])
        self.assertEqual(Path(result["body_path"]).read_bytes(), wire)
        self.assertEqual(Path(result["decoded_path"]).read_bytes(), decoded)
        self.assertEqual(result["content_encoding"], "gzip")
        self.assertEqual(result["decoded_bytes"], len(decoded))
        self.assertEqual(result["decoded_sha256"], hashlib.sha256(decoded).hexdigest())
        self.assertEqual(result["sha256"], hashlib.sha256(wire).hexdigest())
        self.assertEqual(result["bytes"], len(wire))
        self.assertNotEqual(result["decoded_path"], result["body_path"])
        self.assertEqual(Path(result["decoded_path"]).stat().st_mode & 0o777, 0o600)

    def test_gzip_image_deduplication_uses_consumed_image_not_gzip_header(self):
        decoded = self.image_bytes()
        tools = self.WebTools(self.directory)
        results = []
        for mtime in (1, 2):
            fixture = response(gzip.compress(decoded, mtime=mtime), mime="image/png")
            fixture["headers"] = {"Content-Encoding": "gzip"}
            with self.transport(responses=[fixture]):
                result = self.invoke(tools, "view_image")
            self.assertEqual(result["exit_code"], 0, result)
            self.assertEqual(result["content"][1]["path"], result["decoded_path"])
            self.assertEqual(Path(result["content"][1]["path"]).read_bytes(), decoded)
            self.assertEqual(result["image_sha256"], hashlib.sha256(decoded).hexdigest())
            results.append(result)
        self.assertNotEqual(results[0]["sha256"], results[1]["sha256"])
        self.assertEqual(tools.stats["successful_images"], 2)
        self.assertEqual(tools.stats["distinct_successful_images"], 1)
        self.assertEqual(tools.stats["successful_image_hashes"], [results[0]["image_sha256"]])

    def test_encoded_failures_keep_bounded_decoded_evidence_and_original_wire_bytes(self):
        cases = [
            ("gzip", gzip.compress(b"x" * 10000, mtime=1)),
            ("gzip", gzip.compress(b"short", mtime=1)[:-4]),
            ("gzip", b"invalid compressed data"),
            ("br", b"unsupported compressed data"),
        ]
        for encoding, wire in cases:
            with self.subTest(encoding=encoding, wire_size=len(wire)):
                fixture = response(wire, mime="text/html")
                fixture["headers"] = {"Content-Encoding": encoding}
                tools = self.WebTools(self.directory, max_bytes_per_call=64)
                with self.transport(responses=[fixture]):
                    result = self.invoke(tools)
                self.assertTrue(result.get("error_type"), result)
                self.assertEqual(Path(result["body_path"]).read_bytes(), wire)
                self.assertEqual(result["max_decoded_bytes"], 64)
                self.assertLessEqual(result["decoded_bytes"], 64)
                self.assertEqual(tools.stats["bytes_downloaded"], len(wire))
                if result["decoded_path"]:
                    self.assertEqual(Path(result["decoded_path"]).stat().st_size,
                                     result["decoded_bytes"])

    def test_deflate_decodes_and_identity_reuses_raw_body(self):
        for encoding, wire in (("deflate", zlib.compress(b"decoded text")),
                               ("identity", b"decoded text")):
            with self.subTest(encoding=encoding):
                fixture = response(wire)
                fixture["headers"] = {"Content-Encoding": encoding}
                with self.transport(responses=[fixture]):
                    result = self.invoke(self.WebTools(self.directory))
                self.assertEqual(result["exit_code"], 0, result)
                self.assertIn("decoded text", result["content"])
                self.assertEqual(Path(result["decoded_path"]).read_bytes(), b"decoded text")
                self.assertEqual(result["decoded_path"] == result["body_path"],
                                 encoding == "identity")

    def test_repeated_content_encoding_headers_reject_stacked_gzip_and_preserve_raw(self):
        wire = gzip.compress(gzip.compress(b"<p>Actual HTML</p>", mtime=1), mtime=2)
        fixture = response(wire, mime="text/html")
        fixture["headers"] = {"Content-Encoding": "gzip"}
        fixture["extra_headers"] = [["Content-Encoding", "gzip"]]
        with self.transport(responses=[fixture]):
            result = self.invoke(self.WebTools(self.directory))
        self.assertTrue(result.get("error_type"), result)
        self.assertEqual(result["content_encoding"], "gzip, gzip")
        self.assertEqual(Path(result["body_path"]).read_bytes(), wire)
        self.assertIsNone(result["decoded_path"])

    def test_false_mime_invalid_image_and_http_error_are_archived(self):
        tools = self.WebTools(self.directory)
        cases = [
            (response(b"not image", mime="image/png"), "view_image"),
            (response(self.image_bytes(), mime="text/plain"), "view_image"),
            (response(b"error body", status=404), "visit_page"),
            (response(b"%PDF", mime="application/pdf"), "visit_page"),
        ]
        for fixture, action in cases:
            with self.subTest(action=action, mime=fixture["mime"]), \
                    self.transport(responses=[fixture]):
                result = self.invoke(tools, action)
                self.assertNotEqual(result["exit_code"], 0)
                self.assertTrue(result["error_type"])
                self.assertEqual(Path(result["body_path"]).read_bytes(),
                                 base64.b64decode(fixture["body"]))
                self.assertTrue(Path(result["metadata_path"]).is_file())
        self.assertEqual(tools.stats["failed_calls"], 4)
        self.assertEqual(tools.stats["successful_images"], 0)

    def test_download_caps_count_errors_and_total_budget(self):
        tools = self.WebTools(self.directory, max_bytes_per_call=7, max_total_bytes=10)
        with self.transport(responses=[response(b"0123456789", status=500)]):
            first = self.invoke(tools)
            second = self.invoke(tools)
        self.assertEqual((first["bytes"], second["bytes"]), (7, 3))
        self.assertEqual(tools.stats["bytes_downloaded"], 10)
        self.assertTrue(first["error_type"])
        with self.assertRaises(ValueError):
            self.invoke(tools)
        self.assertEqual(tools.stats["calls"], 2)

    def test_redirect_limit_retains_actual_hops_and_does_not_read_redirect_bodies(self):
        tools = self.WebTools(self.directory, max_redirects=1)
        with self.transport(responses=[
                response(b"unread body", status=302, location="/next"),
                response(b"unread body2", status=302, location="/more")]):
            result = self.invoke(tools)
        self.assertTrue(result["error_type"])
        self.assertEqual(result["http_status"], 302)
        self.assertEqual(result["final_url"], "https://public.example/next")
        self.assertEqual(result["bytes"], 0)
        self.assertEqual(len(result["redirects"]), 2)

    def test_partial_read_error_counts_and_retains_received_bytes_without_proxy_secret(self):
        tools = self.WebTools(self.directory)
        with self.transport(responses=[response(b"abcdef")], chunk_size=3, fail_read=True):
            result = self.invoke(tools)
        self.assertTrue(result["error_type"])
        self.assertEqual(result["bytes"], 3)
        self.assertEqual(Path(result["body_path"]).read_bytes(), b"abc")
        self.assertEqual(tools.stats["bytes_downloaded"], 3)
        self.assertNotIn("proxy-secret", json.dumps(result))

    def test_short_content_length_body_is_a_preserved_failure(self):
        fixture = response(b"short")
        fixture["headers"] = {"Content-Length": "10"}
        tools = self.WebTools(self.directory)
        with self.transport(responses=[fixture]):
            result = self.invoke(tools)
        self.assertTrue(result.get("error_type"), result)
        self.assertEqual(result["bytes"], 5)
        self.assertEqual(Path(result["body_path"]).read_bytes(), b"short")

    def test_url_action_and_nonfinite_budget_rejected(self):
        tools = self.WebTools(self.directory)
        for url in ("file:///etc/passwd", "http://localhost/", "http://127.0.0.1/",
                    "http://10.0.0.1/", "http://[::1]/", "https://u:p@example.org/",
                    "http://169.254.169.254/", "http://example.org\\@127.0.0.1/"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.invoke(tools, url=url)
        with self.assertRaises(ValueError):
            self.invoke(tools, action="search")
        for value in (float("nan"), float("inf"), -1, 0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.invoke(tools, seconds=value)
        self.assertEqual(tools.stats["calls"], 0)

    def test_constructor_rejects_invalid_budgets_and_external_directory(self):
        for key in ("max_calls", "max_bytes_per_call", "max_total_bytes",
                    "timeout_seconds", "max_text_chars", "max_redirects"):
            for value in (float("nan"), float("inf"), True, -1):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.WebTools(self.directory, **{key: value})
        with self.assertRaises(ValueError):
            self.WebTools("/tmp/web-tools-forbidden")

    def test_private_dns_and_private_redirect_are_rejected_before_request(self):
        for fixture in (
                {"ip": "10.2.3.4", "responses": []},
                {"responses": [response(status=302, location="http://127.0.0.1/")]}):
            with self.subTest(fixture=fixture), self.transport(**fixture):
                result = self.invoke(self.WebTools(self.directory))
            self.assertTrue(result["error_type"])
            self.assertEqual(result["bytes"], 0)

    def test_exact_operator_host_uses_active_proxy_without_local_target_dns(self):
        tools = self.WebTools(self.directory, proxy_dns_hosts=["public.example"])
        with self.transport(forbid_dns=True, proxies={"https": "http://proxy-secret:3128"}):
            result = self.invoke(tools)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["dns_policy"], "configured_proxy_exact_host_allowlist")
        self.assertEqual(result["proxy_dns_hosts"], ["public.example"])
        journal = Path(result["progress_path"]).read_text()
        self.assertIn("configured_proxy_exact_host_allowlist", journal)
        self.assertIn('"proxy_dns_hosts": ["public.example"]', journal)
        self.assertNotIn("proxy-secret", json.dumps(result) + journal)

    def test_proxy_dns_opt_in_requires_exact_host_active_scheme_and_no_bypass(self):
        cases = [
            ({}, ["public.example"]),  # No configured proxy.
            ({"proxies": {"http": "http://proxy.invalid:3128"}}, ["public.example"]),
            ({"proxies": {"https": "http://proxy.invalid:3128"}, "proxy_bypass": True},
             ["public.example"]),
            ({"proxies": {"https": "http://proxy.invalid:3128"}}, []),
            ({"proxies": {"https": "http://proxy.invalid:3128"}}, ["other.example"]),
        ]
        for fixture, hosts in cases:
            with self.subTest(fixture=fixture, hosts=hosts), \
                    self.transport(ip="10.2.3.4", responses=[], **fixture):
                result = self.invoke(self.WebTools(self.directory, proxy_dns_hosts=hosts))
            self.assertTrue(result["error_type"])
            self.assertEqual(result["dns_policy"], "strict_public_dns")
            self.assertEqual(result["bytes"], 0)

    def test_proxy_dns_redirect_rechecks_unlisted_and_private_targets(self):
        for target in ("https://other.example/next", "http://127.0.0.1/private"):
            with self.subTest(target=target), self.transport(
                    proxies={"https": "http://proxy.invalid:3128"}, ip="10.2.3.4",
                    responses=[response(status=302, location=target)]):
                result = self.invoke(self.WebTools(
                    self.directory, proxy_dns_hosts=["public.example"]))
            self.assertTrue(result["error_type"])
            self.assertEqual(result["bytes"], 0)
            self.assertEqual(result["redirects"][0]["location"], target)
            if "other.example" in target:
                self.assertEqual(result["dns_policy"], "strict_public_dns")

    def test_proxy_dns_hosts_reject_nonexact_nonpublic_host_syntax(self):
        for hosts in ("public.example", [123], ["PUBLIC.EXAMPLE"], ["*.example.org"],
                      ["user:pass@example.org"], ["https://example.org"], ["example.org/path"],
                      ["example.org:443"], ["example.org."], ["example..org"],
                      ["localhost"], ["host.local"], ["host.internal"], ["host.home.arpa"],
                      ["127.0.0.1"], ["8.8.8.8"], ["0x7f.0x0.0x0.0x1"],
                      ["[2606:4700:4700::1111]"]):
            with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                self.WebTools(self.directory, proxy_dns_hosts=hosts)

    def test_hard_deadline_bounds_dns_read_and_image_decode_and_reaps_child(self):
        for stage in ("dns", "read", "decode"):
            pid_path = self.directory / f"{stage}.pid"
            with self.subTest(stage=stage), self.transport(
                    responses=[response(self.image_bytes(), mime="image/png")],
                    hang=stage, chunk_size=3, pid_path=str(pid_path)):
                tools = self.WebTools(self.directory, timeout_seconds=0.6)
                started = time.monotonic()
                result = self.invoke(tools, "view_image", seconds=0.4)
                self.assertLess(time.monotonic() - started, 0.55)
                self.assertEqual(result["error_type"], "TimeoutError")
                self.assertTrue(Path(result["metadata_path"]).is_file())
                self.assertFalse(Path("/proc", pid_path.read_text()).exists())
                if stage == "read":
                    self.assertEqual(result["bytes"], 3)

    def test_tiny_remaining_budget_never_spawns_or_consumes_a_call(self):
        tools = self.WebTools(self.directory)
        with patch("sdbench.web_tools.subprocess.Popen",
                   side_effect=AssertionError("must not spawn")) as spawn:
            for seconds in (1e-6, 0.001, 0.01):
                with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                    self.invoke(tools, seconds=seconds)
        spawn.assert_not_called()
        self.assertEqual(tools.stats["calls"], 0)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_expired_preparation_budget_never_spawns(self):
        tools = self.WebTools(self.directory)
        from sdbench.web_tools import validate_url
        def slow_validate(url):
            time.sleep(0.12)
            return validate_url(url)
        with patch("sdbench.web_tools.validate_url", slow_validate), \
                patch("sdbench.web_tools.subprocess.Popen",
                      side_effect=AssertionError("must not spawn")) as spawn:
            with self.assertRaises(ValueError):
                self.invoke(tools, seconds=0.1)
        spawn.assert_not_called()
        self.assertEqual(tools.stats["calls"], 0)

    def test_cleanup_wait_exhaustion_hands_real_child_to_reaper(self):
        original_wait = subprocess.Popen.wait
        original_spawn = subprocess.Popen
        processes = []
        reaped = threading.Event()
        def spawn(*args, **kwargs):
            process = original_spawn(*args, **kwargs)
            processes.append(process)
            return process
        def delayed_wait(process, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(process.args, timeout)
            code = original_wait(process)
            reaped.set()
            return code
        try:
            with self.transport(hang="dns"), \
                    patch("sdbench.web_tools.subprocess.Popen", spawn), \
                    patch.object(original_spawn, "wait", delayed_wait):
                result = self.invoke(self.WebTools(self.directory), seconds=0.2)
                self.assertEqual(result["error_type"], "TimeoutError")
                self.assertTrue(reaped.wait(timeout=0.5),
                                "cleanup timeout abandoned owned child")
                self.assertEqual(len(processes), 1)
                self.assertFalse(Path("/proc", str(processes[0].pid)).exists())
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                original_wait(process)

    def test_parent_interrupt_propagates_after_child_cleanup_and_failure_archive(self):
        pid_path = self.directory / "interrupt.pid"
        tools = self.WebTools(self.directory)
        def interrupt(signum, frame):
            raise TimeoutError("caller deadline")
        old_handler = signal.signal(signal.SIGALRM, interrupt)
        try:
            with self.transport(hang="dns", pid_path=str(pid_path)):
                signal.setitimer(signal.ITIMER_REAL, 0.2)
                with self.assertRaisesRegex(TimeoutError, "caller deadline"):
                    self.invoke(tools, seconds=3)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            # Clean up a regressed implementation without leaving test children.
            if pid_path.exists() and Path("/proc", pid_path.read_text()).exists():
                os.kill(int(pid_path.read_text()), signal.SIGKILL)
                os.waitpid(int(pid_path.read_text()), 0)
                self.fail("interrupted tool leaked its child")
        records = list(self.directory.glob("*.web.*.json"))
        self.assertEqual(len(records), 1)
        metadata = json.loads(records[0].read_text())
        self.assertEqual(metadata["error_type"], "TimeoutError")
        self.assertEqual(tools.stats["failed_calls"], 1)

    def test_output_is_bounded_and_existing_artifacts_are_preserved(self):
        prior = self.directory / "prior.json"
        prior.write_text("old evidence")
        tools = self.WebTools(self.directory, max_text_chars=40, max_calls=1)
        with self.transport(responses=[response(b"x" * 200)]):
            result = self.invoke(tools)
        self.assertLessEqual(len(result["content"]), 40)
        self.assertEqual(prior.read_text(), "old evidence")
        with self.assertRaises(ValueError):
            self.invoke(tools)

    def test_original_image_observation_reaches_next_agent_request(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 10
            def __init__(self):
                self.requests = []
            def send(self, request):
                self.requests.append(request)
                action = ({"action": "view_image", "url": PUBLIC_URL}
                          if len(self.requests) == 1
                          else {"action": "finish", "answer": "image observed"})
                return {"response": {"output_text": json.dumps(action),
                                     "output_token_ids": [1], "timings": {}}, "cycles": []}
        client = Client()
        tools = self.WebTools(self.directory / "downloads")
        with self.transport(responses=[response(self.image_bytes(), mime="image/png")]):
            result = run_agent(client, {
                "request_id": "image-fixture", "benchmark": "fixture", "task_id": "one",
                "turn_id": 0, "messages": [{"role": "user", "content": "Inspect image."}],
                "generation": {"max_new_tokens": 32}}, tools, "Use tools.",
                directory=self.directory / "agent", max_turns=2, max_seconds=5)
        self.assertEqual(result["termination"], "finished")
        content = client.requests[1]["messages"][-1]["content"]
        self.assertEqual(content[1]["type"], "image")
        self.assertEqual(Path(content[1]["path"]).read_bytes(), self.image_bytes())

    def test_page_image_url_is_visible_in_next_agent_request(self):
        from sdbench.agent import run_agent
        class Client:
            request_timeout = 10
            def __init__(self):
                self.requests = []
            def send(self, request):
                self.requests.append(request)
                action = ({"action": "visit_page", "url": PUBLIC_URL}
                          if len(self.requests) == 1
                          else {"action": "finish", "answer": "page observed"})
                return {"response": {"output_text": json.dumps(action),
                                     "output_token_ids": [1], "timings": {}}, "cycles": []}
        client = Client()
        tools = self.WebTools(self.directory / "downloads", max_text_chars=400)
        with self.transport(responses=[response(
                b"<p>Visible " + b"x" * 2000
                + b"</p><a href='/guide'>Guide</a><img src='/original.png'>",
                mime="text/html")]):
            result = run_agent(client, {
                "request_id": "page-fixture", "benchmark": "fixture", "task_id": "one",
                "turn_id": 0, "messages": [{"role": "user", "content": "Inspect page."}],
                "generation": {"max_new_tokens": 32}}, tools, "Use tools.",
                directory=self.directory / "agent", max_turns=2, max_seconds=5)
        self.assertEqual(result["termination"], "finished")
        content = client.requests[1]["messages"][-1]["content"]
        self.assertIn("https://public.example/original.png", content)
        self.assertIn("https://public.example/guide", content)
        self.assertIn(PUBLIC_URL, content)
        self.assertIn("Visible", content)
        self.assertLessEqual(len(content), 400)


if __name__ == "__main__":
    unittest.main()
