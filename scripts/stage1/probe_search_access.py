#!/usr/bin/env python3
"""One bounded public-query transport diagnostic; no model or benchmark data."""
import datetime
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.web_tools import WebTools

URLS = [
    ("duckduckgo_html", "https://html.duckduckgo.com/html/?q=Python+programming+logo"),
    ("bing_web", "https://www.bing.com/search?q=Python+programming+logo"),
    ("bing_images", "https://www.bing.com/images/search?q=Python+programming+logo"),
]
BUDGET = {
    "max_calls": 3, "max_bytes_per_call": 3 * 1024 * 1024,
    "max_total_bytes": 9 * 1024 * 1024, "max_redirects": 3,
    "timeout_seconds": 30, "total_seconds": 110,
}
HOSTS = ["html.duckduckgo.com", "www.bing.com"]
REGIONAL_URLS = [
    ("bing_regional_web", "https://cn.bing.com/search?q=Python+programming+logo"),
    ("bing_regional_images", "https://cn.bing.com/images/search?q=Python+programming+logo"),
]


def main():
    run = Path(sys.argv[1]).absolute()
    parent = ROOT / "outputs/experiments/debug/web-network"
    if run.parent != parent or run.resolve() != run:
        raise ValueError("expected a new real debug/web-network run directory")
    config = json.loads((run / "run.json").read_text())
    if config["run_type"] != "debug" or config["run_tag"] != run.name:
        raise ValueError("run identity mismatch")
    variant = config.get("probe_variant", "initial")
    if variant == "initial":
        urls, budget, hosts = URLS, BUDGET, HOSTS
    elif variant == "observed_bing_regional":
        urls = REGIONAL_URLS
        budget = {**BUDGET, "max_calls": 2, "max_total_bytes": 6 * 1024 * 1024,
                  "total_seconds": 75}
        hosts = ["cn.bing.com"]
    else:
        raise ValueError("unknown fixed probe variant")
    if config["budget"] != budget or config["proxy_dns_hosts"] != hosts:
        raise ValueError("diagnostic budget or host list mismatch")
    results = run / "results"
    results.mkdir()
    tools = WebTools(results, proxy_dns_hosts=hosts,
                     **{k: v for k, v in budget.items() if k != "total_seconds"})
    started = time.monotonic()
    summary = {
        "run_tag": run.name, "run_type": "debug", "mode": "search_transport_probe",
        "model_calls": 0, "benchmark_tasks": 0, "quality_evaluated": False,
        "search_results_validated": False, "checks": [],
        "probe_variant": variant,
    }
    code = 1

    def deadline(_signum, _frame):
        raise TimeoutError("public search probe total deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(budget["total_seconds"] - 2)
    try:
        with (results / "observations.jsonl").open("x", encoding="utf-8") as output:
            for name, url in urls:
                observation = tools({"action": "visit_page", "url": url},
                                    budget["total_seconds"] - (time.monotonic() - started))
                output.write(json.dumps({"provider": name, "observation": observation}) + "\n")
                output.flush()
                summary["checks"].append({
                    "provider": name, "http_status": observation["http_status"],
                    "error_type": observation.get("error_type"),
                    "bytes": observation["bytes"], "metadata_path": observation["metadata_path"],
                    "transport_ok": observation["exit_code"] == 0,
                })
                print(json.dumps(summary["checks"][-1]), flush=True)
        # This is transport only. A successful HTTP response may be a challenge.
        code = 0 if all(x["transport_ok"] for x in summary["checks"]) else 1
    except Exception as error:
        summary.update(error_type=type(error).__name__, error=str(error))
    finally:
        signal.alarm(0)
        summary.update(
            exit_code=code, check="passed" if code == 0 else "failed",
            elapsed_seconds=time.monotonic() - started, stats=tools.stats,
            finished_at=datetime.datetime.now().astimezone().isoformat(),
            logs=config["logs"], status=config["status"],
        )
        with (run / "summary.json").open("x", encoding="utf-8") as output:
            json.dump(summary, output, indent=2)
            output.write("\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
