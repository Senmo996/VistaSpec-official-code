#!/usr/bin/env python3
"""Four bounded public fixture tool calls, with full requests; no model calls."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlsplit
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sdbench.contracts import validate_request
from sdbench.search_tools import SearchTools
from sdbench.web_tools import WebTools


BUDGET = {"max_calls": 4, "max_bytes_per_call": 3145728,
          "max_total_bytes": 12582912, "max_redirects": 3,
          "timeout_seconds": 30, "total_seconds": 150}
PROXY_DNS_HOSTS = ["cn.bing.com", "p1.ssl.qhimg.com", "www.bing.com", "www.python.org"]
QUERY = "Python programming logo"


def private_file(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                     "w", encoding="utf-8")


def append_record(stream, value):
    stream.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n")
    stream.flush()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_search_chain_smoke.py RUN_DIR")
    run_dir = Path(sys.argv[1]).absolute()
    topic = ROOT / "outputs/experiments/smoke/web-observation"
    if run_dir.parent != topic or run_dir.resolve() != run_dir:
        raise ValueError("RUN_DIR must be a real web-observation smoke directory")
    run = json.loads((run_dir / "run.json").read_text())
    if (run.get("run_type") != "smoke" or run.get("run_tag") != run_dir.name
            or run.get("budget") != BUDGET
            or run.get("proxy_dns_hosts") != PROXY_DNS_HOSTS):
        raise ValueError("run.json must record the fixed search-chain budget and exact proxy hosts")
    if os.path.lexists(run_dir / "summary.json") or os.path.lexists(run_dir / "results"):
        raise FileExistsError("refusing to overwrite summary or results; create a new run")
    results = run_dir / "results"
    results.mkdir(mode=0o700)
    started = time.monotonic()
    deadline = started + BUDGET["total_seconds"]
    status_path = run.get("status_path")
    if "status_path" not in run and isinstance(run.get("logs"), dict):
        status_path = run["logs"].get("status")
    summary = {"run_tag": run["run_tag"], "run_type": "smoke", "status": "failed",
               "exit_code": 1, "mode": "public_fixture_tool_chain", "model_calls": 0,
               "benchmark_tasks": 0, "quality_evaluated": False, "checks": {},
               "budget": BUDGET, "proxy_dns_hosts": PROXY_DNS_HOSTS,
               "observations": "results/observations.jsonl", "requests": "results/requests.jsonl",
               "logs": run.get("logs", {}),
               "status_path": status_path,
               "retries": 0, "completed_observations": 0, "normalized_requests": 0}
    web = None
    history = [{"role": "user", "content": "Find the Python programming logo and inspect its image."}]

    def timeout(signum, frame):
        raise TimeoutError("public search-chain smoke interrupted or total deadline reached")

    old_alarm = signal.signal(signal.SIGALRM, timeout)
    old_term = signal.signal(signal.SIGTERM, timeout)
    # Reserve two seconds to archive the failure summary before the outer timeout.
    signal.setitimer(signal.ITIMER_REAL, BUDGET["total_seconds"] - 2)
    try:
        web = WebTools(results, proxy_dns_hosts=PROXY_DNS_HOSTS,
                       **{key: value for key, value in BUDGET.items() if key != "total_seconds"})
        search = SearchTools(web)
        with private_file(results / "observations.jsonl") as observations, \
                private_file(results / "requests.jsonl") as requests:
            def call(action):
                remaining = deadline - time.monotonic() - 2
                if remaining <= 0:
                    raise TimeoutError("no remaining tool budget")
                callback = search if action["action"] in ("search_web", "search_images") else web
                observation = callback(action, remaining)
                append_record(observations, {"action": action, "observation": observation})
                summary["completed_observations"] += 1
                history.extend([{"role": "assistant", "content": json.dumps(action, ensure_ascii=True)},
                                {"role": "tool", "name": action["action"], "content": observation["content"]}])
                turn = summary["completed_observations"]
                request = validate_request({
                    "request_id": f"{run['run_tag']}-search-chain-{turn}-{uuid.uuid4().hex}",
                    "benchmark": "engineering-fixture", "task_id": "public-search-chain",
                    "turn_id": turn, "messages": history,
                    "generation": {"max_new_tokens": 32}})
                append_record(requests, request)
                summary["normalized_requests"] += 1
                print(json.dumps({"action": action["action"], "exit_code": observation.get("exit_code"),
                                  "bytes": observation.get("bytes")}), flush=True)
                if observation.get("exit_code") != 0 or observation.get("error_type"):
                    if observation.get("error_type") == "TimeoutError":
                        raise TimeoutError("tool interrupted or deadline exceeded; inspect archived observation")
                    raise RuntimeError("tool failed; inspect archived observation")
                return observation

            found = call({"action": "search_web", "query": QUERY})
            homepage = None
            for candidate in found.get("results", []):
                url = candidate.get("url", "")
                parts = urlsplit(url)
                if (parts.scheme == "https" and parts.hostname == "www.python.org"
                        and parts.path in ("", "/") and not parts.query and not parts.fragment
                        and not parts.username and not parts.password and parts.port in (None, 443)):
                    homepage = url
                    break
            if not homepage or not isinstance(found.get("content"), str) or homepage not in found["content"]:
                raise AssertionError("expected Python homepage candidate missing from received search content")
            summary["checks"]["homepage_from_actual_search"] = True
            page = call({"action": "visit_page", "url": homepage})
            content = page.get("content")
            # The source/link wrapper cannot stand in for extracted page text.
            body = (content.partition("\nText:\n")[2].partition("\nLinks:\n")[0]
                    if isinstance(content, str) else "")
            if "programming language" not in body.casefold():
                raise AssertionError("Python page body lacks expected programming language text")
            summary["checks"]["visited_page_body"] = True

            found_images = call({"action": "search_images", "query": QUERY})
            candidate = next((item for item in found_images.get("results", [])
                              if urlsplit(item.get("image_url", "")).hostname == "p1.ssl.qhimg.com"), None)
            if not candidate:
                raise AssertionError("expected returned image host missing; no fallback")
            if (not candidate.get("source_url") or not isinstance(found_images.get("content"), str)
                    or any(candidate[key] not in found_images["content"]
                           for key in ("source_url", "image_url"))):
                raise AssertionError("image and source URL must both appear in received content")
            summary["selected_image"] = candidate
            summary["checks"]["image_candidate_from_actual_search"] = True
            image = call({"action": "view_image", "url": candidate["image_url"]})
            blocks = image.get("content")
            images = [block for block in blocks if block.get("type") == "image"] if isinstance(blocks, list) else []
            if len(images) != 1:
                raise AssertionError("download must produce exactly one actual image block")
            path = Path(images[0]["path"]).absolute()
            if (path.resolve() != path or results not in path.parents or not path.is_file()
                    or str(path) != image.get("decoded_path")):
                raise AssertionError("image block must refer to actual archived payload inside this run")
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if (not payload or digest != image.get("image_sha256")
                    or digest != image.get("decoded_sha256") or len(payload) != image.get("decoded_bytes")):
                raise AssertionError("image archive bytes and payload hashes differ")
            summary["checks"]["actual_image_archive_bytes_sha256"] = True
            stats = web.stats
            if (stats.get("calls") != 4 or stats.get("successful_calls") != 4
                    or stats.get("failed_calls") != 0 or stats.get("successful_images") != 1
                    or stats.get("distinct_successful_images") != 1
                    or stats.get("successful_image_hashes") != [digest]
                    or not 0 < stats.get("bytes_downloaded", 0) <= BUDGET["max_total_bytes"]):
                raise AssertionError("shared tool counters do not match four calls and one actual image")
            summary["checks"].update(shared_four_call_budget=True, full_request_history_contract=True)
            summary.update(status="passed", exit_code=0)
    except KeyboardInterrupt:
        summary.update(exit_code=130, error_type="KeyboardInterrupt", error="operator interrupted fixture")
    except Exception as error:
        summary.update(error_type=type(error).__name__, error=str(error))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)
        summary.update(elapsed_seconds=time.monotonic() - started,
                       finished_at=datetime.now().astimezone().isoformat(),
                       tool_stats=web.stats if web is not None else None)
        with private_file(run_dir / "summary.json") as stream:
            json.dump(summary, stream, ensure_ascii=True, allow_nan=False, indent=2)
            stream.write("\n")
        print(json.dumps({"status": summary["status"], "exit_code": summary["exit_code"]}), flush=True)
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
