#!/usr/bin/env python3
"""Bounded public-fixture check of web tools; no model or benchmark tasks."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sdbench.contracts import validate_request
from sdbench.web_tools import WebTools


def write_json(path, value):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                   "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, allow_nan=False, indent=2)
        handle.write("\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_web_observation_smoke.py RUN_DIR")
    run_dir = Path(sys.argv[1]).absolute()
    topic = ROOT / "outputs/experiments/smoke/web-observation"
    if run_dir.parent != topic or run_dir.resolve() != run_dir:
        raise ValueError("RUN_DIR must be a real web-observation smoke directory")
    run = json.loads((run_dir / "run.json").read_text())
    expected = {"max_calls": 4, "max_bytes_per_call": 4194304,
                "max_total_bytes": 12582912, "max_redirects": 3,
                "timeout_seconds": 30, "total_seconds": 150}
    if (run.get("run_type") != "smoke" or run.get("run_tag") != run_dir.name
            or run.get("budget") != expected):
        raise ValueError("run.json must record the fixed public-fixture smoke budget")
    proxy_hosts = ["docs.python.org", "www.python.org"]
    if run.get("proxy_dns_hosts") != proxy_hosts:
        raise ValueError("run.json must record the two exact public fixture proxy DNS hosts")
    if (run_dir / "summary.json").exists():
        raise FileExistsError("refusing to repeat a completed run")
    results = run_dir / "results"
    results.mkdir(mode=0o700)
    started = time.monotonic()
    deadline = started + expected["total_seconds"]
    summary = {"run_tag": run["run_tag"], "run_type": "smoke", "status": "failed",
               "exit_code": 1, "mode": "public_fixture_tool_sequence",
               "model_calls": 0, "benchmark_tasks": 0, "quality_evaluated": False,
               "checks": {}, "observations": "results/observations.jsonl",
               "logs": run["logs"]}
    tools = None

    def timeout(signum, frame):
        raise TimeoutError("public-fixture smoke total deadline reached")

    old_alarm = signal.signal(signal.SIGALRM, timeout)
    old_term = signal.signal(signal.SIGTERM, timeout)
    signal.setitimer(signal.ITIMER_REAL, expected["total_seconds"] - 2)
    try:
        tools = WebTools(results, proxy_dns_hosts=proxy_hosts,
                         **{k: v for k, v in expected.items() if k != "total_seconds"})
        with os.fdopen(os.open(results / "observations.jsonl",
                               os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                       "w", encoding="utf-8") as observations:
            def call(action):
                remaining = deadline - time.monotonic() - 2
                if remaining <= 0:
                    raise TimeoutError("no remaining tool budget")
                observation = tools(action, remaining)
                observations.write(json.dumps(
                    {"action": action, "observation": observation},
                    ensure_ascii=True, allow_nan=False) + "\n")
                observations.flush()
                print(json.dumps({"action": action["action"],
                                  "exit_code": observation.get("exit_code"),
                                  "bytes": observation.get("bytes")}), flush=True)
                if observation.get("exit_code") != 0 or observation.get("error_type"):
                    raise RuntimeError("tool failed; inspect archived observation")
                return observation

            page = call({"action": "visit_page", "url": "https://www.python.org/"})
            if (not page.get("links") or not page.get("images")
                    or not isinstance(page["content"], str)
                    or "programming language" not in page["content"].casefold()):
                raise AssertionError("page extraction must include text, links and images")
            logo = next((url for url in page["images"] if "python-logo" in url), None)
            if not logo:
                raise AssertionError("fixture page no longer exposes the expected logo")
            if logo not in page["content"]:
                raise AssertionError("discovered image URL is not visible to the Agent")
            first = call({"action": "view_image", "url": logo})
            repeated = call({"action": "view_image", "url": logo})
            for observation in (first, repeated):
                blocks = observation["content"]
                images = [x for x in blocks if x.get("type") == "image"]
                if len(images) != 1:
                    raise AssertionError("actual image observation missing")
                body = Path(images[0]["path"])
                if (body.parent.resolve() != results.resolve()
                        and results.resolve() not in body.resolve().parents):
                    raise AssertionError("image archive outside run")
                if hashlib.sha256(body.read_bytes()).hexdigest() != observation["image_sha256"]:
                    raise AssertionError("image content hash differs from archived body")
            if (first["body_path"] == repeated["body_path"]
                    or first["image_sha256"] != repeated["image_sha256"]):
                raise AssertionError("duplicate image must have separate archives and same hash")
            page2 = call({"action": "visit_page",
                          "url": "https://docs.python.org/3/library/urllib.request.html"})
            if (not isinstance(page2["content"], str)
                    or "open url" not in page2["content"].casefold()):
                raise AssertionError("documentation page lacks expected extracted body text")
            request = validate_request({
                "request_id": "public-web-fixture", "benchmark": "engineering-fixture",
                "task_id": "python-website", "turn_id": 1,
                "messages": [{"role": "user", "content": "Inspect this public image."},
                             {"role": "tool", "name": "view_image",
                              "content": first["content"]}],
                "generation": {"max_new_tokens": 32},
            })
            write_json(results / "image-observation-request.json", request)
            stats = tools.stats
            if (stats["calls"] != 4 or stats["successful_calls"] != 4
                    or stats["successful_images"] != 2
                    or stats["distinct_successful_images"] != 1):
                raise AssertionError("tool counters do not match observed operations")
            summary["checks"] = {"page_text_links_images": True,
                                 "image_bytes_sha256": True,
                                 "duplicate_image_counting": True,
                                 "image_request_contract": True,
                                 "second_page_text": True}
            if not all(summary["checks"].values()):
                raise AssertionError("public-fixture checks failed")
            summary.update(status="passed", exit_code=0)
    except KeyboardInterrupt as error:
        summary.update(exit_code=130, error_type=type(error).__name__,
                       error="operator interrupted public-fixture smoke")
    except Exception as error:
        summary.update(error_type=type(error).__name__, error=str(error))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)
        summary.update(elapsed_seconds=time.monotonic() - started,
                       finished_at=datetime.now().astimezone().isoformat(),
                       tool_stats=tools.stats if tools is not None else None)
        write_json(run_dir / "summary.json", summary)
        print(json.dumps({"status": summary["status"], "exit_code": summary["exit_code"]}),
              flush=True)
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
