"""Offline smoke-driver checks; formatted wrappers are not page text evidence."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "web_observation_smoke_driver", ROOT / "scripts/stage1/run_web_observation_smoke.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class WebSmokeDriver(unittest.TestCase):
    def test_empty_page_text_fails_before_any_image_download(self):
        parent = ROOT / "outputs/tmp/smoke"
        with tempfile.TemporaryDirectory(dir=parent, prefix="web-driver-") as temporary:
            root = Path(temporary)
            run = root / "outputs/experiments/smoke/web-observation/fixture"
            run.mkdir(parents=True)
            (run / "run.json").write_text(json.dumps({
                "run_tag": "fixture", "run_type": "smoke", "logs": {},
                "proxy_dns_hosts": ["docs.python.org", "www.python.org"],
                "budget": {"max_calls": 4, "max_bytes_per_call": 4194304,
                           "max_total_bytes": 12582912, "max_redirects": 3,
                           "timeout_seconds": 30, "total_seconds": 150}}))

            class EmptyPageTools:
                def __init__(self, *args, **kwargs):
                    self.calls = 0

                @property
                def stats(self):
                    return {"calls": self.calls}

                def __call__(self, action, remaining_seconds):
                    self.calls += 1
                    if self.calls > 1:
                        raise AssertionError("empty page must fail before image fetching")
                    return {"exit_code": 0, "bytes": 0,
                            "content": "Source: https://www.python.org/\nText:\nLinks:\nImages:\n",
                            "links": ["https://www.python.org/about/"],
                            "images": ["https://www.python.org/static/img/python-logo.png"]}

            with patch.object(driver, "ROOT", root), \
                    patch.object(driver, "WebTools", EmptyPageTools), \
                    patch.object(sys, "argv", ["driver", str(run)]):
                code = driver.main()
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(code, 1)
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["tool_stats"]["calls"], 1)


if __name__ == "__main__":
    unittest.main()
