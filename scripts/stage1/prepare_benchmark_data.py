#!/usr/bin/env python3
"""Prepare pinned dev data and provisional MMBC requests, without model calls."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.benchmarks import (build_mmbrowsecomp_request, build_swe_request,
                                screen_mmbrowsecomp)

SWE_REVISION = "b0dde1093fe417d83b7184254edf8199c1f0dff5"
MMBC_REVISION = "cf82a2390aa7a7ed3d96f72969d22548eff3e101"


class RunBudgetExceeded(TimeoutError):
    """The complete preparation or a bounded subprocess exceeded its budget."""


class PreparationWorkerError(RuntimeError):
    """Report an error class without exposing dataset contents from its message."""

    def __init__(self, error_type):
        self.error_type = error_type
        super().__init__(error_type)


def remaining_seconds(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RunBudgetExceeded("preparation wall-clock budget exhausted")
    return remaining


def run_command(command, *, deadline, limit, cwd=None):
    """Run in the preparation process group, bounded by the remaining budget."""
    timeout = min(limit, remaining_seconds(deadline))
    process = subprocess.Popen(
        command, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        stdout, _ = process.communicate(timeout=timeout)
        remaining_seconds(deadline)
        return subprocess.CompletedProcess(command, process.returncode, stdout)
    except subprocess.TimeoutExpired:
        raise RunBudgetExceeded("preparation subprocess budget exhausted") from None
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        if process.stdout is not None:
            process.stdout.close()


def _preparation_worker(operation, sender):
    # All git/test descendants inherit this group. The supervising parent can
    # stop even a native extension that does not dispatch Python signal handlers.
    os.setsid()
    try:
        sender.send({"ok": True, "result": operation()})
    except BaseException as error:
        sender.send({"ok": False, "error_type": type(error).__name__,
                     "timed_out": isinstance(error, TimeoutError)})
    finally:
        sender.close()


def run_with_deadline(operation, deadline):
    """Supervise CPU, imports, I/O and subprocesses; always reap the worker.

    Linux/fork is intentional for this project's local CPU preparation launcher.
    On exit kill its isolated process group, including any subprocess descendants.
    """
    remaining_seconds(deadline)
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_preparation_worker, args=(operation, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(remaining_seconds(deadline)):
            raise RunBudgetExceeded("preparation wall-clock budget exhausted")
        try:
            response = receiver.recv()
        except EOFError:
            raise PreparationWorkerError("PreparationWorkerExited") from None
        remaining_seconds(deadline)
        if not response["ok"]:
            if response["timed_out"]:
                raise RunBudgetExceeded("preparation wall-clock budget exhausted")
            raise PreparationWorkerError(response["error_type"])
        return response["result"]
    finally:
        # Keep the worker PID unreaped until its process group is gone, avoiding
        # PID reuse. The fallback also handles timeout before the child setsid().
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            if process.is_alive():
                process.kill()
        process.join()
        receiver.close()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_jsonl(path, rows, *, local_only=False):
    with path.open("x", encoding="utf-8") as stream:
        if local_only:
            os.chmod(path, 0o600)
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def download(url, path, budget, deadline):
    """Two attempts maximum, cumulative transfer and wall time bounded."""
    for attempt in range(2):
        if time.monotonic() >= deadline:
            raise TimeoutError("download time budget exhausted")
        try:
            with urllib.request.urlopen(url, timeout=min(30, deadline - time.monotonic())) as source:
                size = int(source.headers.get("Content-Length", "0"))
                if size > budget["remaining"]:
                    raise ValueError("download exceeds remaining byte budget")
                chunks = []
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("download time budget exhausted")
                    chunk = source.read(min(1024 * 1024, budget["remaining"] + 1))
                    if not chunk:
                        break
                    budget["remaining"] -= len(chunk)
                    budget["transferred"] += len(chunk)
                    budget["transfer_counter"].value = budget["transferred"]
                    if budget["remaining"] < 0:
                        raise ValueError("download byte budget exhausted")
                    chunks.append(chunk)
            with path.open("xb") as stream:
                for chunk in chunks:
                    stream.write(chunk)
            path.chmod(0o444)
            return
        except (OSError, TimeoutError):
            if attempt == 1:
                raise


def prepare(run, budget, summary, deadline):
    import pyarrow.parquet as pq
    from PIL import Image

    print(f"started_at={summary['started_at']}", flush=True)
    print(f"run_tag={run['run_tag']} device=cpu max_seconds={summary['max_seconds']} max_bytes={budget['remaining']}", flush=True)
    mmbc_root = ROOT / "third_party/MM-BrowseComp"
    revision_check = run_command(
        ["git", "-C", str(mmbc_root), "rev-parse", "HEAD"],
        deadline=deadline, limit=30)
    if revision_check.returncode:
        raise RuntimeError("MMBC revision check failed")
    actual = revision_check.stdout.strip()
    if actual != MMBC_REVISION:
        raise ValueError("MMBC checkout does not match pinned revision")
    swe_dir = ROOT / "outputs/data/swe-bench-lite" / f"{SWE_REVISION[:12]}-dev-v1"
    mmbc_dir = ROOT / "outputs/data/mmbrowsecomp" / f"{MMBC_REVISION[:12]}-candidates-v0.1"
    swe_dir.mkdir(parents=True, exist_ok=False)
    mmbc_dir.mkdir(parents=True, exist_ok=False)
    raw = swe_dir / "raw"
    raw.mkdir()
    sources = []
    for remote, name in [("README.md", "README.upstream.md"),
                         ("data/dev-00000-of-00001.parquet", "dev.parquet")]:
        url = f"https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite/resolve/{SWE_REVISION}/{remote}"
        dest = raw / name
        download(url, dest, budget, deadline)
        sources.append({"url": url, "path": str(dest.relative_to(ROOT)),
                        "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    rows = pq.read_table(raw / "dev.parquet").to_pylist()
    ids = [row["instance_id"] for row in rows]
    if len(ids) != 23 or len(set(ids)) != 23:
        raise ValueError("pinned SWE dev must contain 23 unique tasks")
    swe_requests = [build_swe_request(row, split="dev", dev_task_ids=ids) for row in rows]
    write_jsonl(swe_dir / "requests.jsonl", swe_requests)
    write_json(swe_dir / "manifest.json", {
        "dataset": "SWE-bench/SWE-bench_Lite", "revision": SWE_REVISION,
        "split": "dev", "task_count": 23, "task_ids": ids, "sources": sources,
        "test_downloaded": False, "requests_sha256": sha256(swe_dir / "requests.jsonl"),
        "infrastructure": [{key: row[key] for key in
                           ("instance_id", "repo", "base_commit", "environment_setup_commit", "version")}
                          for row in rows],
        "raw_gold_fields": "evaluation-side only; never passed to requests",
    })
    source_file = mmbc_root / "data/MMBrowseComp_400.jsonl"
    mmbc_rows = [json.loads(line) for line in source_file.read_text().splitlines()]
    screening = screen_mmbrowsecomp(mmbc_rows)
    if len(mmbc_rows) != 400 or len(screening["candidates"]) != 97:
        raise ValueError("pinned MMBC candidate counts changed")
    ids = {row["task_id"] for row in screening["candidates"]}
    requests = [build_mmbrowsecomp_request(row, repository_root=mmbc_root)
                for row in mmbc_rows if str(row["id"]) in ids]
    # Local private files only: upstream forbids public decrypted question dumps.
    write_jsonl(mmbc_dir / "requests.local.jsonl", requests, local_only=True)
    write_jsonl(mmbc_dir / "screening.jsonl", screening["records"])
    write_jsonl(mmbc_dir / "candidates.jsonl", screening["candidates"])
    write_json(mmbc_dir / "statistics.json", screening["statistics"])
    images = {}
    for request in requests:
        for block in request["messages"][0]["content"]:
            if block["type"] == "image":
                path = Path(block["path"])
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    dimensions = list(image.size)
                images[str(path.relative_to(ROOT))] = {
                    "sha256": sha256(path), "bytes": path.stat().st_size,
                    "dimensions": dimensions}
    write_json(mmbc_dir / "manifest.json", {
        "repository": "https://github.com/MMBrowseComp/MM-BrowseComp",
        "revision": MMBC_REVISION,
        "source_file": str(source_file.relative_to(ROOT)),
        "source_sha256": sha256(source_file),
        "decrypt_source_sha256": sha256(mmbc_root / "src/decrypt.py"),
        "rule_version": "v0.1", "candidate_count": 97, "candidate_ids": sorted(ids, key=int),
        "mapping_status": "unconfirmed",
        "mapping_evidence": {
            "README": "Numeric modality mapping is not explicitly documented.",
            "official_evaluator": "src/eval.py does not interpret checklist_property.",
            "paper_v1": "Table 4 defines text/image/video but not numeric encodings.",
            "paper_v1_url": "https://arxiv.org/html/2508.13186v1#A7",
            "decision": "Keep 0=text/1=image/2=video provisional; no formal subset claim.",
        },
        "split": "unassigned", "agent_use": "split/review required before Agent tuning",
        "external_image_review": "pending", "source_availability": "not_checked",
        "requests": "requests.local.jsonl", "requests_sha256": sha256(mmbc_dir / "requests.local.jsonl"),
        "requests_are_initial_observations_only": True, "images": images,
        "question_plaintext_distribution": "local_only_do_not_publish",
    })
    (raw / "README.md").write_text(
        "# SWE-bench Lite 官方 dev 原件\n\n固定 revision 的官方数据卡与 dev Parquet，文件设为只读。\n"
        "Parquet 包含评分字段，不能直接作为 Agent 输入。无子目录；新增源文件需更新上级 manifest。\n")
    (swe_dir / "README.md").write_text(
        "# SWE-bench Lite dev v1\n\n23 条官方 dev，用于工程调试；未下载 test。\n\n"
        "- [raw/](raw/README.md)：固定版本只读原件，含评分字段。\n"
        "- [manifest.json](manifest.json)：版本、SHA-256、dev ID 与仓库基础提交。\n"
        "- [requests.jsonl](requests.jsonl)：仅问题描述的统一初始请求。\n\n"
        "新增派生版本另建版本目录。构建请求不代表代码环境或任务评估已运行。\n")
    (mmbc_dir / "README.md").write_text(
        "# MM-BrowseComp 自动候选 v0.1\n\n97 条候选；数字模态映射尚未获明确官方确认，"
        "外部图像需求、两次独立取图、来源可用性均未人工复核。不是正式子集，未划分 dev/formal。\n\n"
        "当前无子目录，按产物用途组织：\n\n"
        "- [manifest.json](manifest.json)：原件版本/哈希、本地附图哈希与未完成项。\n"
        "- [candidates.jsonl](candidates.jsonl)：候选 ID、计数与复核状态。\n"
        "- [screening.jsonl](screening.jsonl)：400 题逐项筛选结果。\n"
        "- [statistics.json](statistics.json)：类别、level、排除原因汇总。\n"
        "- `requests.local.jsonl`：97 个仅含原题与附图的初始请求；本地私有，不得公开明文。\n\n"
        "所有候选为 unassigned，Agent 调试前须完成复核与开发/正式划分；"
        "当前请求仅做离线格式检查。新增规则另建版本目录，保留本次清单。\n")
    verification = run_command(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
         "-p", "test_benchmarks.py", "-v"], cwd=ROOT, deadline=deadline, limit=60)
    print(verification.stdout, end="", flush=True)
    if verification.returncode:
        raise RuntimeError("benchmark CPU tests failed")
    summary.update(
        conclusion="passed_engineering_checks_with_provisional_subset",
        exit_code=0, swe_dev_count=23, mmbc_source_count=400, mmbc_candidate_count=97,
        mmbc_unique_original_images=len(images), tests_passed=True,
        result_paths=[str(swe_dir.relative_to(ROOT)), str(mmbc_dir.relative_to(ROOT))],
        pending=["official numeric modality mapping confirmation",
                 "external image dependency/source review", "MMBC dev/formal split",
                 "SWE execution environment and real Agent trajectories"],
    )
    return summary


def main():
    started_clock = time.monotonic()
    if len(sys.argv) != 2:
        raise SystemExit("usage: prepare_benchmark_data.py RUN_DIR")
    run_dir = Path(sys.argv[1]).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    if run["run_type"] != "smoke":
        raise ValueError("this engineering preparation only accepts run_type=smoke")
    if (run_dir / "summary.json").exists():
        raise FileExistsError("run already has summary; use a new RUN_TAG")
    max_seconds = run["budget"]["max_seconds"]
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
            or max_seconds <= 0):
        raise ValueError("max_seconds must be a positive finite number")
    max_seconds = min(max_seconds, 600)
    deadline = started_clock + max_seconds
    started = datetime.now().astimezone()
    transfer_counter = multiprocessing.get_context("fork").RawValue("Q", 0)
    budget = {"remaining": min(run["budget"]["max_new_bytes"], 1024 ** 3),
              "transferred": 0, "transfer_counter": transfer_counter}
    summary = {
        "run_tag": run["run_tag"], "run_type": "smoke",
        "started_at": started.isoformat(), "log": run["log"], "status": run["status"],
        "device": "cpu", "model_calls": 0, "quality_evaluation": False,
        "max_seconds": max_seconds, "timed_out": False,
    }
    try:
        summary.update(run_with_deadline(
            lambda: prepare(run, budget, summary, deadline), deadline))
    except Exception as error:
        error_type = getattr(error, "error_type", type(error).__name__)
        summary.update(conclusion="failed", exit_code=1, error_type=error_type,
                       timed_out=isinstance(error, TimeoutError))
        print(f"preparation_failed={error_type}", flush=True)
    summary.update(finished_at=datetime.now().astimezone().isoformat(),
                   elapsed_seconds=time.monotonic() - started_clock,
                   downloaded_bytes=transfer_counter.value)
    # Only the supervising parent writes the final summary. Timeout preserves
    # whatever the worker already wrote, including partial data files.
    write_json(run_dir / "summary.json", summary)
    print(json.dumps({key: summary.get(key) for key in
                      ("conclusion", "exit_code", "swe_dev_count", "mmbc_candidate_count",
                       "downloaded_bytes", "timed_out")}), flush=True)
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
