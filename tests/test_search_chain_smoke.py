"""Offline checks of the bounded public fixture chain; no model or network."""
import hashlib
from html import escape
import importlib.util
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts/stage1/run_search_chain_smoke.py"
IMAGE = "https://p1.ssl.qhimg.com/actual/result.png?size=original&v=1"
SOURCE = "https://source.example/python-logo"
BUDGET = {"max_calls": 4, "max_bytes_per_call": 3145728,
          "max_total_bytes": 12582912, "max_redirects": 3,
          "timeout_seconds": 30, "total_seconds": 150}
HOSTS = ["cn.bing.com", "p1.ssl.qhimg.com", "www.bing.com", "www.python.org"]


class AvailabilityTest(unittest.TestCase):
    def test_driver_exists(self):
        self.assertTrue(DRIVER.is_file(), "public search-chain smoke driver is missing")


@unittest.skipUnless(DRIVER.is_file(), "driver not implemented yet")
class SearchChainSmokeTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("search_chain_smoke", DRIVER)
        self.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.driver)
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=parent, prefix="search-chain-cpu-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.run = self.root / "outputs/experiments/smoke/web-observation/fixture"
        self.run.mkdir(parents=True)
        (self.run / "run.json").write_text(json.dumps({
            "run_tag": "fixture", "run_type": "smoke", "logs": {"status": "fixture.status"},
            "budget": BUDGET, "proxy_dns_hosts": HOSTS}))
        self.actions = []
        self.mode = "success"
        test = self

        class Transport:
            def __init__(self, directory, **kwargs):
                test.assertEqual(kwargs, {**{k: v for k, v in BUDGET.items()
                                           if k != "total_seconds"}, "proxy_dns_hosts": HOSTS})
                self.directory = directory
                self.max_text_chars = 16000
                self.counts = {"calls": 0, "successful_calls": 0, "failed_calls": 0,
                               "bytes_downloaded": 0, "successful_images": 0,
                               "distinct_successful_images": 0, "successful_image_hashes": []}

            @property
            def stats(self):
                result = dict(self.counts)
                if test.mode == "bad_stats":
                    result["calls"] += 1
                return result

            def __call__(self, action, remaining):
                test.assertGreater(remaining, 0)
                test.assertLessEqual(remaining, 150)
                test.actions.append(action.copy())
                self.counts["calls"] += 1
                if test.mode == "signal":
                    signal.raise_signal(signal.SIGTERM)
                if test.mode == "transport_error":
                    self.counts["failed_calls"] += 1
                    return {"exit_code": 1, "error_type": "TransportError",
                            "content": "transport failed", "bytes": 0}
                url = action["url"]
                if url.startswith("https://cn.bing.com/search?"):
                    target = "https://www.python.org/" if test.mode != "missing_web" else "https://other.example/"
                    html = f'<li class="b_algo"><h2><a href="{target}">Python</a></h2><p>Python site</p></li>'
                elif url.startswith("https://cn.bing.com/images/search?"):
                    candidate = {"murl": IMAGE, "purl": SOURCE, "t": "Returned Python logo"}
                    if test.mode == "missing_image":
                        candidate["murl"] = "https://elsewhere.example/image.png"
                    html = '<a class="iusc" m="' + escape(json.dumps(candidate), quote=True) + '"></a>'
                    if test.mode == "empty_images":
                        html = "<html>No results</html>"
                elif action["action"] == "visit_page":
                    test.assertEqual(url, "https://www.python.org/")
                    html = "Python is a programming language"
                else:
                    test.assertEqual(url, IMAGE)
                    html = "synthetic transport image bytes"
                raw = html.encode()
                body = self.directory / f"payload-{self.counts['calls']}.body"
                body.write_bytes(raw)
                digest = hashlib.sha256(raw).hexdigest()
                result = {"exit_code": 0, "http_status": 200, "content_type": "text/html",
                          "content": "Source: " + url + "\nText:\n" + html + "\nLinks:\n\nImages:\n",
                          "body_path": str(body), "decoded_path": str(body),
                          "bytes": len(raw), "sha256": digest,
                          "decoded_bytes": len(raw), "decoded_sha256": digest}
                self.counts["successful_calls"] += 1
                self.counts["bytes_downloaded"] += len(raw)
                if action["action"] == "view_image":
                    self.counts.update(successful_images=1, distinct_successful_images=1,
                                       successful_image_hashes=[digest])
                    result.update(image_sha256=digest, content=[{"type": "text", "text": url},
                                  {"type": "image", "path": str(body)}])
                    if test.mode == "forged_hash":
                        result["image_sha256"] = "0" * 64
                    if test.mode == "forged_path":
                        result["content"][1]["path"] = str(test.run / "run.json")
                return result

        self.transport = Transport

    def invoke(self):
        with patch.object(self.driver, "ROOT", self.root), \
                patch.object(self.driver, "WebTools", self.transport), \
                patch.object(sys, "argv", ["driver", str(self.run)]):
            code = self.driver.main()
        summary = json.loads((self.run / "summary.json").read_text())
        observations = [json.loads(line) for line in
                        (self.run / "results/observations.jsonl").read_text().splitlines()]
        return code, summary, observations

    def test_success_preserves_returned_urls_full_history_and_image_hash(self):
        code, summary, observations = self.invoke()
        self.assertEqual(code, 0, summary)
        self.assertEqual(summary["mode"], "public_fixture_tool_chain")
        self.assertEqual(summary["model_calls"], 0)
        self.assertFalse(summary["quality_evaluated"])
        self.assertEqual(summary["status_path"], "fixture.status")
        self.assertEqual(summary["proxy_dns_hosts"], HOSTS)
        self.assertEqual(self.actions[-1], {"action": "view_image", "url": IMAGE})
        requests = [json.loads(line) for line in (self.run / "results/requests.jsonl").read_text().splitlines()]
        self.assertEqual([request["turn_id"] for request in requests], [1, 2, 3, 4])
        self.assertEqual(len({request["request_id"] for request in requests}), 4)
        for index, request in enumerate(requests, 1):
            self.assertEqual(len(request["messages"]), 1 + 2 * index)
            self.assertEqual(request["generation"]["max_new_tokens"], 32)
            for step, observation in enumerate(observations[:index]):
                self.assertEqual(json.loads(request["messages"][1 + step * 2]["content"]), observation["action"])
                self.assertEqual(request["messages"][2 + step * 2]["content"], observation["observation"]["content"])
        last = requests[-1]
        self.assertIn(SOURCE, last["messages"][-3]["content"])
        image = last["messages"][-1]["content"][1]
        self.assertEqual(hashlib.sha256(Path(image["path"]).read_bytes()).hexdigest(),
                         observations[-1]["observation"]["image_sha256"])
        for name in ("observations.jsonl", "requests.jsonl"):
            self.assertEqual((self.run / "results" / name).stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.run / "summary.json").stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_missing_web_candidate_fails_without_fallback(self):
        self.mode = "missing_web"
        code, summary, observations = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.actions), 1)
        self.assertEqual(len(observations), 1)

    def test_string_log_and_explicit_status_paths_survive_success(self):
        run_path = self.run / "run.json"
        config = json.loads(run_path.read_text())
        config.update(logs="outputs/logs/data/smoke/fixture.launcher.log",
                      status_path="outputs/logs/data/smoke/fixture.status")
        run_path.write_text(json.dumps(config))
        code, summary, observations = self.invoke()
        self.assertEqual(code, 0, summary)
        self.assertEqual(summary["logs"], config["logs"])
        self.assertEqual(summary["status_path"], config["status_path"])

    def test_string_log_and_explicit_status_paths_survive_failure(self):
        self.mode = "transport_error"
        run_path = self.run / "run.json"
        config = json.loads(run_path.read_text())
        config.update(logs="outputs/logs/data/smoke/fixture.launcher.log",
                      status_path="outputs/logs/data/smoke/fixture.status")
        run_path.write_text(json.dumps(config))
        code, summary, observations = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["logs"], config["logs"])
        self.assertEqual(summary["status_path"], config["status_path"])
        self.assertEqual(observations[0]["observation"]["error_type"], "TransportError")

    def test_missing_image_candidate_fails_without_fallback(self):
        self.mode = "missing_image"
        code, summary, observations = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.actions), 3)

    def test_empty_image_results_fail_without_download(self):
        self.mode = "empty_images"
        code, summary, observations = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.actions), 3)
        self.assertEqual(observations[-1]["observation"]["error_type"], "SearchResultsError")

    def test_transport_failure_keeps_observation_and_summary(self):
        self.mode = "transport_error"
        code, summary, observations = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(observations[0]["observation"]["error_type"], "TransportError")
        self.assertEqual(len(self.actions), 1)
        self.assertEqual(len((self.run / "results/requests.jsonl").read_text().splitlines()), 1)

    def test_forged_image_hash_fails(self):
        self.mode = "forged_hash"
        self.assertEqual(self.invoke()[0], 1)

    def test_forged_image_path_fails(self):
        self.mode = "forged_path"
        self.assertEqual(self.invoke()[0], 1)

    def test_inconsistent_counters_fail(self):
        self.mode = "bad_stats"
        self.assertEqual(self.invoke()[0], 1)

    def test_termination_preserves_summary_and_restores_signal_handlers(self):
        self.mode = "signal"
        previous = signal.getsignal(signal.SIGTERM)
        code, summary, observations = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(summary["error_type"], "TimeoutError")
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)


if __name__ == "__main__":
    unittest.main()
