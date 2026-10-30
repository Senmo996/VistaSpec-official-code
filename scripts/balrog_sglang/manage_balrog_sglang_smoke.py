#!/usr/bin/env python3
"""Own one local SGLang server and its finite Crafter smoke; archive all exits."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.balrog_sglang import build_chat_request, request_once


def stamp():
    return datetime.now().astimezone().isoformat()


def stop_owned(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def main(run_dir):
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    if run["run_type"] != "smoke":
        raise ValueError("This manager only starts bounded smoke runs")
    started = time.monotonic()
    deadline = started + run["budget"]["wall_seconds"]
    processes = []
    lifecycle = {"started_at": stamp(), "server_command": run["server_command"], "client_command": run["client_command"]}
    exit_code = 1

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    cache = ROOT / "outputs/cache/sglang"
    cache.mkdir(exist_ok=True)
    (cache / "README.md").write_text("# SGLang cache\n\nReproducible Triton, FlashInfer, torch-extension and XDG caches. Subdirectories are tool-managed.\n")
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": run["budget"]["gpu_uuid"], "PYTHONNOUSERSITE": "1",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8",
                "SGLANG_CACHE_DIR": str(cache), "TRITON_CACHE_DIR": str(cache / "triton"),
                "XDG_CACHE_HOME": str(cache / "xdg"), "TORCH_EXTENSIONS_DIR": str(cache / "torch-extensions"),
                "FLASHINFER_WORKSPACE_BASE": str(cache / "flashinfer")})
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", int(run["config"]["base_url"].rsplit(":", 1)[1])))
        print(json.dumps({"started_at": stamp(), "run_tag": run["run_tag"], "server_command": run["server_command"], "gpu_uuid": env["CUDA_VISIBLE_DEVICES"]}), flush=True)
        with Path(run["server_log"]).open("x") as log:
            server = subprocess.Popen(run["server_command"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(server)
            lifecycle["server_pid"] = server.pid
            (run_dir / "lifecycle.json").write_text(json.dumps(lifecycle, indent=2) + "\n")
            ready = False
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"SGLang exited during startup: {server.returncode}; see server log")
                try:
                    with urllib.request.urlopen(run["config"]["base_url"] + "/health", timeout=2) as response:
                        ready = response.status == 200
                except (OSError, urllib.error.URLError):
                    pass
                if ready:
                    break
                time.sleep(2)
            if not ready:
                raise RuntimeError("Smoke wall budget exhausted waiting for server startup")
            lifecycle["server_ready_at"] = stamp()
            print("server_ready_at=" + lifecycle["server_ready_at"], flush=True)
            with urllib.request.urlopen(run["config"]["base_url"] + "/get_server_info", timeout=10) as response:
                (run_dir / "results/server-info.json").write_bytes(response.read())
            probe = build_chat_request([{"role": "user", "content": "What is 17 plus 25? Give the answer."}], run["config"]["model"], max_tokens=256)
            (run_dir / "results/text-probe-request.json").write_text(json.dumps(probe, indent=2))
            result = request_once(run["config"]["base_url"], probe, [])
            (run_dir / "results/text-probe-response.json").write_text(json.dumps(result, indent=2))
            if result["status"] != "ok" or not result["measurement_valid"]:
                raise RuntimeError("Text inference probe failed; inspect preserved response")
            print(json.dumps({"text_probe_tokens": result["completion_tokens"], "text_probe_finish": result["finish_reason"]}), flush=True)
            client = subprocess.Popen(run["client_command"], cwd=ROOT, env=env, start_new_session=True)
            processes.append(client)
            lifecycle["client_pid"] = client.pid
            (run_dir / "lifecycle.json").write_text(json.dumps(lifecycle, indent=2) + "\n")
            while client.poll() is None and time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("SGLang exited while the Agent was running")
                time.sleep(2)
            if client.poll() is None:
                raise RuntimeError("Cumulative smoke budget exhausted")
            exit_code = client.returncode
    except KeyboardInterrupt as exc:
        lifecycle["error"] = str(exc)
        exit_code = 130
    except Exception as exc:
        lifecycle["error"] = {"type": type(exc).__name__, "message": str(exc)}
        print(json.dumps(lifecycle["error"]), flush=True)
        exit_code = 1
    finally:
        for process in reversed(processes):
            stop_owned(process)
        lifecycle.update({"finished_at": stamp(), "exit_code": exit_code,
                          "process_exit_codes": {str(p.pid): p.returncode for p in processes}})
        (run_dir / "lifecycle.json").write_text(json.dumps(lifecycle, indent=2) + "\n")
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        summary.update({"run_tag": run["run_tag"], "run_type": "smoke", "exit_code": exit_code,
                        "finished_at": lifecycle["finished_at"], "lifecycle": "lifecycle.json"})
        if exit_code:
            summary.update({"state": "interrupted" if exit_code == 130 else "failed",
                            "check_passed": False, "error": lifecycle.get("error")})
        else:
            summary["state"] = "passed" if summary.get("check_passed") else "needs_investigation"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
