#!/usr/bin/env python3
"""Run a bounded serial GPU smoke matrix from an archived run.json."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sdbench.runner import compare_matrix


def now():
    return datetime.now().astimezone().isoformat()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
    # The leader can exit while a descendant ignores TERM. The group is ours
    # (Popen start_new_session=True); no work may outlive the worker's lifetime.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def interrupted(signum, _frame):
    raise InterruptedError(f"matrix interrupted by signal {signum}")


def finalize_worker(process, record, status_path):
    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)
    previous = {signum: signal.getsignal(signum) for signum in signals}
    cleanup_error = None
    pending = []
    def delay_stop(signum, _frame):
        pending.append(signum)
    try:
        # A second stop request must not interrupt the bounded cleanup/status write.
        for signum in signals:
            signal.signal(signum, delay_stop)
        try:
            if process is not None:
                stop_process(process)
        except BaseException as error:
            cleanup_error = error
            record["cleanup_error"] = f"{type(error).__name__}: {error}"
        finally:
            if pending:
                record["pending_stop_signal"] = pending[0]
            record.update(exit_code=process.returncode if process is not None else None,
                          finished_at=now())
            write_json(status_path, record)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if cleanup_error is not None:
        raise RuntimeError("worker cleanup failed; inspect worker status") from cleanup_error
    if pending:
        raise InterruptedError(f"matrix interrupted by signal {pending[0]} during worker cleanup")


def wait_gpu(uuid, minimum, timeout, log):
    deadline = time.monotonic() + timeout
    while True:
        result = subprocess.run(
            ["nvidia-smi", f"--id={uuid}", "--query-gpu=memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], check=True, text=True,
            capture_output=True, timeout=20)
        free, utilization = [int(x.strip()) for x in result.stdout.strip().split(",")]
        log.write(json.dumps({"at": now(), "gpu_uuid": uuid, "free_mib": free,
                              "utilization_percent": utilization, "required_mib": minimum,
                              "poll_seconds": 10}) + "\n")
        log.flush()
        if free >= minimum:
            return free
        if time.monotonic() >= deadline:
            raise TimeoutError(f"GPU did not have {minimum} MiB within wait budget")
        time.sleep(min(10, max(0, deadline - time.monotonic())))


def main(run_dir):
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    if run["run_type"] not in ("smoke", "debug"):
        raise ValueError("this launcher does not run formal benchmarks")
    with (run_dir / "requests.jsonl").open(encoding="utf-8") as handle:
        requests = [json.loads(line) for line in handle]
    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    summaries, records, references = [], {}, {}
    exit_code = 1
    failure = None
    started = time.monotonic()
    comparison = None
    try:
        with (ROOT / run["wait_log"]).open("x") as wait_log:
            for worker in run["workers"]:
                name = worker["name"]
                if name in records or "/" in name or not name:
                    raise ValueError("worker names must be unique simple names")
                if worker.get("reference"):
                    references[name] = worker["reference"]
                remaining = run["budget"]["total_seconds"] - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("matrix total runtime budget exhausted")
                free = wait_gpu(run["gpu_uuid"], worker["min_free_mib"],
                                min(remaining, run["budget"]["gpu_wait_seconds"]), wait_log)
                config_path = run_dir / f"{name}.config.json"
                write_json(config_path, worker["config"])
                output = results / f"{name}.jsonl"
                log_path = ROOT / worker["log"]
                status_path = ROOT / worker["status"]
                if output.exists() or status_path.exists():
                    raise FileExistsError(f"refusing to overwrite worker artifacts: {name}")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=run["gpu_uuid"],
                           PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                           HF_HOME=str(ROOT / "outputs/cache/huggingface"),
                           TMPDIR=str(ROOT / run["temporary_directory"]))
                command = [str(ROOT / worker["python"]), "-m", "sdbench.worker",
                           "--config", str(config_path), "--requests", str(run_dir / "requests.jsonl"),
                           "--output", str(output)]
                record = {"name": name, "started_at": now(), "command": command,
                          "gpu_free_mib_at_launch": free, "log": worker["log"],
                          "status_file": worker["status"], "output": str(output.relative_to(ROOT))}
                print(json.dumps(record), flush=True)
                process = None
                try:
                    with log_path.open("x") as log:
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                        remaining = run["budget"]["total_seconds"] - (time.monotonic() - started)
                        try:
                            process.wait(timeout=min(max(0, remaining), run["budget"]["worker_seconds"]))
                        except subprocess.TimeoutExpired:
                            record["error"] = "worker runtime budget exhausted"
                            record["timed_out"] = True
                except BaseException as error:
                    record["error"] = f"{type(error).__name__}: {error}"
                    raise
                finally:
                    try:
                        finalize_worker(process, record, status_path)
                    finally:
                        summaries.append(record)
                records[name] = []
                if output.exists():
                    with output.open(encoding="utf-8") as handle:
                        for line in handle:
                            records[name].append(json.loads(line))
                print(json.dumps({"name": name, "exit_code": record["exit_code"],
                                  "records": len(records[name])}), flush=True)
        comparison = compare_matrix(requests, records, references,
                                    worker_configs={worker["name"]: worker["config"] for worker in run["workers"]})
        exit_code = int(not comparison["passed"] or any(r["exit_code"] != 0 or r.get("error") for r in summaries)
                        or len(summaries) != len(run["workers"]))
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error),
                   "traceback": traceback.format_exc()}
        print(failure["traceback"], flush=True)
    finally:
        summary = {
            "run_tag": run["run_tag"], "run_type": run["run_type"],
            "status": "passed" if exit_code == 0 else "failed", "exit_code": exit_code,
            "finished_at": now(), "request_count": len(requests), "workers": summaries,
            "comparison": comparison, "failure": failure,
            "timing_scope": "shared-GPU detailed-trace functional smoke; not formal speed measurements",
            "log": run["launcher_log"], "state_file": run["status_file"],
        }
        write_json(run_dir / "summary.json", summary)
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    raise SystemExit(main(parser.parse_args().run_dir))
