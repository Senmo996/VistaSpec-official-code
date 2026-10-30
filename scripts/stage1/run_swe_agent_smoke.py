#!/usr/bin/env python3
"""Prepare or run one bounded, offline, real SWE development Agent smoke."""
from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime
import difflib
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import shutil
import signal
import stat
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sdbench.agent import AGENT_CONTEXT_TOKENS, EMPTY_THOUGHT_PREFIX, MAX_AGENT_OUTPUT_TOKENS, run_agent
from sdbench.client import StreamWorkerClient
from sdbench.contracts import validate_request
from sdbench.gemma_agent import tool_schemas
from sdbench.swe_tools import Sandbox
from scripts.decode.run_decode_matrix import wait_gpu


TASK_ID = "marshmallow-code__marshmallow-1359"
BASE_COMMIT = "b40a0f4e33823e6d0f341f7e8684e359a99060d1"
REQUESTS = Path("outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/requests.jsonl")
SOURCE = Path("outputs/data/swe-bench-repositories/marshmallow-b40a0f4e3382-v2/source")
PYTHON = Path("envs/gemma/bin/python")
SWE_ENV = Path("envs/swe-marshmallow-py310")
PLAN = Path("docs/research/unified-sd-implementation-plan.md")
GPU_UUID = "GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7"
BUDGET = {
    "total_seconds": 600, "driver_seconds": 570, "gpu_wait_seconds": 60,
    "task_seconds": 300, "max_turns": 4, "max_new_tokens": MAX_AGENT_OUTPUT_TOKENS,
    "tool_seconds": 30, "tool_output_bytes": 8192, "worker_shutdown_seconds": 3,
    "finalization_seconds": 18, "summary_seconds": 5,
    "diff_seconds": 8, "diff_reap_seconds": 1,
    "diff_max_total_bytes": 16 * 1024 * 1024, "diff_max_entries": 4096,
    "retries": 0, "new_download_bytes": 0, "paid_api_calls": 0,
}
RENDERING_POLICY = {
    "name": "remove_one_final_resolved_eos_v1",
    "source": "response.output_token_ids",
    "eos_source": "response.metadata.comparison.resolved_generation.eos_token_ids",
    "operation": "Remove exactly one final token iff it is a resolved EOS token; decode the rest.",
    "skip_special_tokens": False,
    "raw_worker_output": "Unchanged; output IDs, text, cycles and timing remain original.",
    "history": "Full visible assistant text and actual tool observations; no text/thinking stripping.",
}
ACTION_PARSING_POLICY = {
    "name": "single_action_after_gemma_thought_v4",
    "operation": "Parse one final JSON action or one fully delimited native call with one string argument; accept canonical action names or the explicit action: prefix, quoted/unquoted argument keys, and JSON or Gemma-delimited string values.",
    "empty_channel_compatibility": "With both opt-ins, permit at most two complete consecutive thought channels, at most one nonempty; the other must be exactly empty.",
    "reject": "Unclosed/nested/nonempty repeated channels, multiple native calls, unknown actions, extra arguments or trailing prose.",
    "history_and_raw_output": "Unchanged; all generated tokens and timing remain in the original worker evidence.",
    "model_history": "Native Gemma chat template strips earlier thought text from assistant content.",
}
NATIVE_ACTION_PARSING_POLICY = {
    "name": "gemma_native_structured_tools_v1",
    "operation": "Parse one native function call after reasoning; represent it as reasoning and tool_calls with a matching tool_call_id observation.",
    "history": "Preserve reasoning and raw_content; keep actual text/image tool observations in their original order.",
    "prefix": "Complete an open thought channel only when worker metadata confirms its actual prefill.",
    "raw_worker_output": "Unchanged output tokens, text, cycles and timing.",
}
TOOL_INSTRUCTIONS = """You are a coding agent working on the user's issue in /workspace.
Inspect and edit the repository as needed and use the available Python tests to check your work.
Use the native thinking channel to reason about the next step.
Your final response, after thinking, must be exactly one JSON object in one of these two forms:
{"action":"bash","command":"a shell command"}
{"action":"finish","answer":"a concise account of your changes and checks"}
In the final response, use no markdown fences, explanation outside the JSON, or extra fields.
Prefer simple single-line shell commands. Serialize the final response as valid JSON.
Inside a JSON string, encode each newline as the two characters backslash and n (\\n);
do not put literal line breaks inside the quoted command. Escape embedded double
quotes with a preceding backslash. Complex multiline commands require the same
correct JSON encoding. This generic example is valid JSON for a two-line command:
""" + json.dumps({"action": "bash", "command": 'echo "first"\necho "second"'}) + """
The bash command runs as /bin/bash -c in /workspace. Python and pytest are installed.
The repository is writable; network access and host files are unavailable.
Each command has at most 30 seconds. Observations contain actual combined stdout/stderr,
exit_code, timed_out, truncated, and an archival log reference. Output previews are at
most 8192 bytes. The log reference is archival and is not a sandbox filesystem path.
You have at most four model turns and """ + str(MAX_AGENT_OUTPUT_TOKENS) + """ generated tokens per turn.
Choose commands based on the issue and previous observations. Finish when ready."""
NATIVE_TOOL_INSTRUCTIONS = """You are a coding agent working on the user's issue in /workspace.
Inspect and edit the repository as needed and use the available Python tests to check your work.
Use the native thinking channel to reason about the next step, then emit exactly one
native function call using the available tool declarations. Use bash to run a command
or finish to give a concise account of your changes and checks.
""" + "The bash command" + TOOL_INSTRUCTIONS.split("The bash command", 1)[1]


def now():
    return datetime.now().astimezone().isoformat()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class AssistantTextClient:
    """A rendering view only; never alter the worker's archived protocol record."""

    def __init__(self, client, tokenizer):
        self.client, self.tokenizer = client, tokenizer

    @property
    def request_timeout(self):
        return self.client.request_timeout

    @request_timeout.setter
    def request_timeout(self, value):
        self.client.request_timeout = value

    def send(self, request):
        record = deepcopy(self.client.send(request))
        response = record["response"]
        try:
            eos = response["metadata"]["comparison"]["resolved_generation"]["eos_token_ids"]
        except (KeyError, TypeError) as error:
            raise ValueError("worker response lacks resolved EOS IDs") from error
        if not isinstance(eos, list) or any(type(token) is not int for token in eos):
            raise ValueError("worker response resolved EOS IDs must be an integer list")
        tokens = list(response["output_token_ids"])
        if tokens and tokens[-1] in eos:
            tokens.pop()
        response["output_text"] = self.tokenizer.decode(tokens, skip_special_tokens=False)
        return record


class ToolExecutor:
    def __init__(self, sandbox, *, root=ROOT):
        self.sandbox, self.root = sandbox, Path(root)
        self.actual_tool_calls = 0
        self.observations = []

    def __call__(self, action, remaining):
        if (not isinstance(action, dict) or set(action) != {"action", "command"}
                or action["action"] != "bash"
                or not isinstance(action["command"], str)
                or not action["command"].strip() or "\0" in action["command"]):
            raise ValueError('tool accepts exactly {"action":"bash","command":"nonempty string"}')
        if remaining <= 0:
            raise TimeoutError("task deadline reached before tool execution")
        result = self.sandbox.run(
            ["/bin/bash", "-c", action["command"]], cwd=".",
            timeout_seconds=min(BUDGET["tool_seconds"], remaining),
            max_output_bytes=BUDGET["tool_output_bytes"])
        self.actual_tool_calls += 1
        result = deepcopy(result)
        result["log_path"] = str(Path(result["log_path"]).relative_to(self.root))
        content = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.observations.append(content)
        return {**result, "content": content}


def validate_source(source, manifest_path, *, expected_manifest_sha256=None):
    source, manifest_path = Path(source), Path(manifest_path)
    if source.resolve() != source.absolute() or not source.is_dir():
        raise ValueError("source must be a real directory")
    digest = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError("source manifest SHA-256 changed since preparation")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("instance_id") != TASK_ID or manifest.get("base_commit") != BASE_COMMIT:
        raise ValueError("source task/base commit differs from the fixed development task")
    listed = {}
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("unsafe source manifest path")
        if relative.as_posix() in listed:
            raise ValueError("duplicate source manifest path")
        listed[relative.as_posix()] = entry
    found = {}
    for item in [source, *source.rglob("*")]:
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError(f"source contains a link or special file: {item}")
        if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError(f"source is not read-only: {item}")
        if item.is_file():
            found[item.relative_to(source).as_posix()] = item
    if not listed or set(listed) != set(found):
        raise ValueError("source file set differs from manifest")
    for relative, item in found.items():
        expected = listed[relative]
        if item.stat().st_size != expected["bytes"] or sha256_file(item) != expected["sha256"]:
            raise ValueError(f"source content hash mismatch: {relative}")
    return {"manifest_sha256": digest, "base_commit": BASE_COMMIT,
            "instance_id": TASK_ID, "file_count": len(found),
            "files_sha256": hashlib.sha256(json.dumps(
                manifest["files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def copy_verified_source(source, manifest, workspace, *, expected_manifest_sha256=None):
    workspace = Path(workspace)
    if os.path.lexists(workspace):
        raise FileExistsError(f"refusing to reuse workspace: {workspace}")
    evidence = validate_source(
        source, manifest, expected_manifest_sha256=expected_manifest_sha256)
    workspace.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, workspace)
    for item in [workspace, *workspace.rglob("*")]:
        item.chmod(item.stat().st_mode | stat.S_IWUSR)
    return evidence


def load_initial_request(path):
    matches = [record for line in Path(path).read_text().splitlines()
               if (record := json.loads(line)).get("task_id") == TASK_ID]
    if len(matches) != 1:
        raise ValueError("expected exactly one fixed task in the dev request source")
    record = matches[0]
    messages = record["messages"]
    if (len(messages) != 1 or set(messages[0]) != {"role", "content"}
            or messages[0]["role"] != "user" or not isinstance(messages[0]["content"], str)):
        raise ValueError("initial task must contain only the user's problem statement")
    return validate_request({
        key: deepcopy(record[key]) for key in
        ("request_id", "benchmark", "task_id", "turn_id", "messages")
    } | {"generation": {**deepcopy(record.get("generation", {})),
                        "max_new_tokens": BUDGET["max_new_tokens"]}})


def prepare(*, root=ROOT, config_path=None, native_tools=False):
    if type(native_tools) is not bool:
        raise ValueError("native_tools must be boolean")
    root = Path(root).absolute()
    source = root / SOURCE
    manifest = source.parent / "manifest.json"
    evidence = validate_source(source, manifest)
    initial = load_initial_request(root / REQUESTS)
    if config_path is None:
        # Keep the original default family; changing precision requires --config.
        candidates = sorted((root / "outputs/experiments/smoke/decode-consistency").glob(
            "*gemma-decode-matrix/gemma-ar.config.json"))
        candidates = [path for path in candidates if (path.parent / "summary.json").is_file()
                      and json.loads((path.parent / "summary.json").read_text()).get("status") == "passed"]
        if not candidates:
            raise FileNotFoundError("no passed default Gemma AR matrix; select an archived --config explicitly")
        original_config = candidates[-1]
    else:
        original_config = root / Path(config_path)
    original_config = original_config.resolve()
    try:
        config_source = str(original_config.relative_to(root))
    except ValueError as error:
        raise ValueError("--config must name a file inside the project") from error
    config_bytes = original_config.read_bytes()
    config = json.loads(config_bytes)
    if not isinstance(config, dict) or config.get("backend") != "gemma" or config.get("method") != "ar":
        raise ValueError("expected Gemma AR configuration")
    if not (root / config["target_path"]).is_dir():
        raise FileNotFoundError("local target is unavailable; this driver never downloads")
    for path in (PYTHON, SWE_ENV / "bin/python", Path("scripts/launch_job.sh"), PLAN):
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    config["max_context_tokens"] = AGENT_CONTEXT_TOKENS
    config["enable_thinking"] = True
    if native_tools:
        config["native_tool_protocol"] = True
    else:
        config.pop("native_tool_protocol", None)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    tag = f"{timestamp}-swe-agent-gemma-ar-{suffix}"
    launch_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    run_dir = root / "outputs/experiments/smoke/swe-agent" / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    temporary = Path("outputs/tmp/smoke") / tag
    logs = Path("outputs/logs/other/smoke")
    (root / logs).mkdir(parents=True, exist_ok=True)
    prefix = logs / f"{tag}.{launch_id}"
    relative_run = run_dir.relative_to(root)
    command = ["timeout", "--signal=TERM", "--kill-after=10s", "590s",
               str(root / PYTHON), "-B", "scripts/stage1/run_swe_agent_smoke.py",
               "--run", str(relative_run)]
    code_paths = [
        "scripts/stage1/run_swe_agent_smoke.py", "scripts/decode/run_decode_matrix.py",
        "scripts/launch_job.sh", "sdbench/agent.py", "sdbench/gemma_agent.py", "sdbench/client.py",
        "sdbench/swe_tools.py", "sdbench/contracts.py", "sdbench/runtime.py",
        "sdbench/stream_worker.py", "sdbench/backends/gemma.py",
        "sdbench/backends/gemma_decode.py",
    ]
    run = {
        "run_tag": tag, "run_type": "smoke", "mode": "real_agent",
        "purpose": "Verify actual model → isolated bash → observation → model interaction on one dev task.",
        "created_at": now(), "launch_id": launch_id,
        "plan": str(PLAN), "task_id": TASK_ID, "base_commit": BASE_COMMIT,
        "dataset_requests": str(REQUESTS), "dataset_requests_sha256": sha256_file(root / REQUESTS),
        "source": str(SOURCE), "source_manifest": str(manifest.relative_to(root)),
        "source_evidence": evidence, "workspace": str(temporary / "repo"),
        "temporary_directory": str(temporary), "python": str(PYTHON), "swe_python_env": str(SWE_ENV),
        "gpu_uuid": GPU_UUID, "minimum_free_mib": 65000 if config.get("dtype") == "float32" else 35000, "budget": deepcopy(BUDGET),
        "config": "gemma-ar.config.json", "config_snapshot": config,
        "config_source": config_source,
        "config_source_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config_selection": "explicit" if config_path is not None else "latest_passed_default_matrix",
        "command": command, "native_tools": native_tools,
        "tool_instructions": NATIVE_TOOL_INSTRUCTIONS if native_tools else TOOL_INSTRUCTIONS,
        "assistant_rendering_policy": deepcopy(RENDERING_POLICY),
        "action_parsing_policy": deepcopy(NATIVE_ACTION_PARSING_POLICY if native_tools else ACTION_PARSING_POLICY),
        "warmup": {"max_new_tokens": 0, "problem_statement_included": False,
                   "timing": "Model load and warmup finish before the Agent task clock."},
        "code_sha256": {path: sha256_file(root / path) for path in code_paths
                        if (root / path).is_file()},
        "launcher_log": str(prefix) + ".launcher.log",
        "wait_log": str(prefix) + ".wait.log",
        "status_file": str(prefix) + ".status",
        "worker_log": str(prefix) + ".worker.log",
        "worker_status": str(prefix) + ".worker.status.json",
        "results": "results", "frozen_replay": {"performed": False,
            "requests": "results/requests.jsonl",
            "meaning": "These requests were produced by this real trajectory; replay is a separate experiment."},
        "acceptance": {
            "model_calls_ok": True, "actual_tool_calls_minimum": 1,
            "actual_observation_followups_minimum": 1, "parse_errors": 0,
            "termination": ["finished", "turn_limit"],
            "quality_evaluated": False, "official_swe_scoring": False,
        },
    }
    write_json(run_dir / "run.json", run)
    write_json(run_dir / run["config"], config)
    write_json(run_dir / "initial-request.json", initial)
    launch = ["bash", "scripts/launch_job.sh", tag, run["status_file"], *command]
    (run_dir / "launch.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd "
        + shlex.quote(str(root)) + "\nexec " + shlex.join(launch)
        + " > " + shlex.quote(run["launcher_log"]) + " 2>&1\n")
    (run_dir / "README.md").write_text(
        "# SWE Agent smoke\n\n"
        "One real, bounded development trajectory; no official SWE score.\n\n"
        "- [run.json](run.json): fixed inputs, hashes, budgets, commands and log locations.\n"
        "- [initial-request.json](initial-request.json): problem statement only.\n"
        "- [gemma-ar.config.json](gemma-ar.config.json): frozen local Gemma AR configuration.\n"
        "- [launch.sh](launch.sh): exclusive logging through the shared status launcher.\n\n"
        "Execution creates results/ for raw worker output, actual requests/events and an independent "
        "workspace diff, then summary.json. New runs always use another directory.\n")
    return run_dir


def _tree_files(root, limits):
    """Scan incrementally and reject oversized entries before allocating content."""
    found = {}
    directories = [root]
    while directories:
        with os.scandir(directories.pop()) as entries:
            for entry in entries:
                limits["entries"] += 1
                if limits["entries"] > limits["max_entries"]:
                    raise ValueError("workspace diff entry limit exceeded")
                path = Path(entry.path)
                info = entry.stat(follow_symlinks=False)
                mode = info.st_mode
                if stat.S_ISDIR(mode):
                    directories.append(path)
                    continue
                remaining = limits["max_bytes"] - limits["bytes"]
                if info.st_size > remaining:
                    raise ValueError("workspace diff total byte limit exceeded")
                if stat.S_ISLNK(mode):
                    data, kind = os.readlink(path).encode(), "symlink"
                elif stat.S_ISREG(mode):
                    # O_NOFOLLOW also prevents a last-moment symlink replacement.
                    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    with os.fdopen(descriptor, "rb") as handle:
                        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                            raise ValueError("workspace diff entry changed type")
                        data, kind = handle.read(remaining + 1), "file"
                else:
                    raise ValueError("workspace diff cannot archive a special file")
                limits["bytes"] += len(data)
                if limits["bytes"] > limits["max_bytes"]:
                    raise ValueError("workspace diff total byte limit exceeded")
                found[path.relative_to(root).as_posix()] = (kind, data)
    return found


def capture_workspace_diff(source, workspace, destination, *,
                           max_total_bytes=16 * 1024 * 1024, max_entries=4096):
    """Bounded-size content diff; production callers also enforce a child deadline."""
    if type(max_total_bytes) is not int or max_total_bytes <= 0 \
            or type(max_entries) is not int or max_entries <= 0:
        raise ValueError("workspace diff limits must be positive integers")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    limits = {"bytes": 0, "entries": 0, "max_bytes": max_total_bytes, "max_entries": max_entries}
    before = _tree_files(Path(source), limits)
    after = _tree_files(Path(workspace), limits)
    changes = []
    with (destination / "workspace.patch").open("x", encoding="utf-8") as handle:
        for name in sorted(set(before) | set(after)):
            old, new = before.get(name), after.get(name)
            if old == new:
                continue
            def describe(item):
                return None if item is None else {
                    "kind": item[0], "bytes": len(item[1]),
                    "sha256": hashlib.sha256(item[1]).hexdigest(),
                    "content_base64": base64.b64encode(item[1]).decode("ascii")}
            changes.append({"path": name, "before": describe(old), "after": describe(new)})
            try:
                old_text = old[1].decode("utf-8") if old else ""
                new_text = new[1].decode("utf-8") if new else ""
                if "\0" in old_text + new_text:
                    raise UnicodeError("binary content")
                for line in difflib.unified_diff(
                    old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
                    fromfile="a/" + name if old else "/dev/null",
                    tofile="b/" + name if new else "/dev/null"):
                    handle.write(line)
                    if not line.endswith("\n"):
                        handle.write("\n\\ No newline at end of file\n")
            except UnicodeError:
                handle.write(f"Binary content changed: {name}\n")
    result = {"base_commit": BASE_COMMIT, "changes": changes,
              "quality_evaluated": False, "official_swe_scoring": False,
              "scope": "Independent final workspace content diff against the read-only base; symlinks not followed."}
    write_json(destination / "workspace-changes.json", result)
    return {"patch": "results/workspace.patch", "changes": "results/workspace-changes.json",
            "changed_paths": len(changes), "quality_evaluated": False}


def _diff_child(source, workspace, destination, limits, connection):
    os.setsid()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, signal.SIG_DFL)
    try:
        result = capture_workspace_diff(source, workspace, destination, **limits)
        connection.send({"status": "completed", "complete": True, **result})
    except BaseException as error:
        connection.send({"status": "failed", "complete": False,
                         "error_type": type(error).__name__, "error": str(error)})
    finally:
        connection.close()


def _kill_diff(process):
    if process.pid is None or process.exitcode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        if process.is_alive():
            process.kill()


def capture_workspace_diff_bounded(source, workspace, destination, *, deadline,
                                   stop_requested=lambda: False, owned_processes=None):
    """Isolate expensive reads/difflib in a killable process and retain partial files."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"status": "timed_out", "complete": False,
              "error": "workspace diff deadline exhausted",
              "quality_evaluated": False, "official_swe_scoring": False}
    limits = {"max_total_bytes": BUDGET["diff_max_total_bytes"],
              "max_entries": BUDGET["diff_max_entries"]}
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_diff_child, args=(source, workspace, destination, limits, sender), daemon=True)
    if owned_processes is None:
        owned_processes = []
    try:
        if time.monotonic() < deadline and not stop_requested():
            process.start()
            owned_processes.append(process)
            sender.close()
            while True:
                if stop_requested():
                    report.update(status="cancelled", error="stop requested during workspace diff")
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if receiver.poll(min(remaining, 0.01)):
                    try:
                        report = {**report, **receiver.recv()}
                        if report["complete"]:
                            report.pop("error", None)
                    except EOFError:
                        report.update(status="failed", error="workspace diff child exited without result")
                    break
                if not process.is_alive():
                    report.update(status="failed", error="workspace diff child exited without result")
                    break
        elif stop_requested():
            report.update(status="cancelled", error="stop requested before workspace diff")
    except BaseException:
        # The caller's finalization deadline must still unwind through child cleanup.
        raise
    finally:
        if process.pid is not None:
            if report["complete"]:
                process.join(timeout=max(0, min(BUDGET["diff_reap_seconds"],
                                                deadline - time.monotonic())))
            if process.is_alive():
                _kill_diff(process)
            process.join(timeout=BUDGET["diff_reap_seconds"])
            report["process_exit_code"] = process.exitcode
            if report["complete"] and process.exitcode != 0:
                report.update(status="failed", complete=False, error="workspace diff child exited abnormally")
            if process.is_alive():
                report.update(status="failed", complete=False, error="workspace diff child did not reap")
            elif process in owned_processes:
                owned_processes.remove(process)
        else:
            report["process_exit_code"] = None
        receiver.close()
        sender.close()
        report.update(elapsed_seconds=time.monotonic() - started, limits=limits,
                      partial_artifacts=[name for name in ("workspace.patch", "workspace-changes.json")
                                         if (destination / name).exists()])
        write_json(destination / "workspace-diff-status.json", report)
    return report


def engineering_acceptance(agent, *, actual_tool_calls, actual_followups,
                           worker_exit_code, warmup_ok):
    checks = {
        "warmup_ok": bool(warmup_ok),
        "worker_exit_ok": worker_exit_code == 0,
        "model_calls_ok": agent.get("model_attempts", 0) > 0 and
            agent.get("model_attempts") == agent.get("model_turns"),
        "actual_tool_call": actual_tool_calls >= 1,
        "actual_observation_followup": actual_followups >= 1,
        "no_parse_errors": agent.get("parse_errors") == 0,
        "termination_ok": agent.get("termination") in {"finished", "turn_limit"},
    }
    return {"passed": all(checks.values()), "checks": checks,
            "quality_evaluated": False, "official_swe_scoring": False}


def _jsonl(path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            break  # Preserve and tolerate the final partial record after interruption.
    return records


def _interrupted(signum, _frame):
    # BaseException prevents the ordinary model/tool error handlers in run_agent
    # from swallowing an operator stop and continuing the trajectory.
    raise KeyboardInterrupt(f"SWE Agent driver interrupted by signal {signum}")


class FinalizationDeadline(BaseException):
    """An absolute cleanup deadline which ordinary error handlers cannot swallow."""


def run_prepared(run_dir, *, root=ROOT, client_factory=StreamWorkerClient,
                 tokenizer_loader=None, sandbox_factory=Sandbox, gpu_wait=wait_gpu):
    root = Path(root).absolute()
    run_dir = Path(os.path.abspath(root / run_dir))
    run = json.loads((run_dir / "run.json").read_text())
    expected_dir = root / "outputs/experiments/smoke/swe-agent" / run["run_tag"]
    if run_dir != expected_dir or run_dir.resolve() != run_dir:
        raise ValueError("run directory must be the exact prepared real per-run directory")
    if run["run_type"] != "smoke" or run["mode"] != "real_agent":
        raise ValueError("this driver only executes real Agent smoke runs")
    minimum_free_mib = 65000 if run["config_snapshot"].get("dtype") == "float32" else 35000
    if run["budget"] != BUDGET or run["gpu_uuid"] != GPU_UUID or run["minimum_free_mib"] != minimum_free_mib:
        raise ValueError("prepared resource budget differs from the authorized fixed budget")
    results = run_dir / "results"
    results.mkdir(exist_ok=False)
    (results / "README.md").write_text(
        "# Actual SWE Agent evidence\n\n"
        "worker.jsonl preserves unchanged model responses and cycle traces. "
        "requests.jsonl and events.jsonl retain the real trajectory, including actual tool observations. "
        "workspace.patch and workspace-changes.json describe the final workspace against the base; "
        "workspace-diff-status.json records child completion or partial/failed capture. "
        "They are not official SWE scoring. There are no subdirectories.\n")
    workspace = root / run["workspace"]
    source = root / run["source"]
    client = executor = None
    warmup_ok = False
    agent, failure, diff, worker = {}, None, None, {"exit_code": None}
    worker_status_written = False
    exit_code = 1
    started = time.monotonic()
    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    pending = []
    for sig in signals:
        signal.signal(sig, _interrupted)
    signal.setitimer(signal.ITIMER_REAL, BUDGET["driver_seconds"])
    try:
        native_tools = run.get("native_tools", False)
        if type(native_tools) is not bool:
            raise ValueError("prepared native_tools must be boolean")
        if (run.get("tool_instructions") != (NATIVE_TOOL_INSTRUCTIONS if native_tools else TOOL_INSTRUCTIONS)
                or run.get("action_parsing_policy") != (NATIVE_ACTION_PARSING_POLICY if native_tools else ACTION_PARSING_POLICY)
                or run.get("assistant_rendering_policy") != RENDERING_POLICY):
            raise ValueError("prepared tool prompt or policy changed")
        for path, digest in run["code_sha256"].items():
            if sha256_file(root / path) != digest:
                raise ValueError(f"code changed since preparation: {path}")
        if (run["source"] != str(SOURCE) or run["source_manifest"] != str(SOURCE.parent / "manifest.json")
                or run["workspace"] != str(Path("outputs/tmp/smoke") / run["run_tag"] / "repo")
                or run["python"] != str(PYTHON) or run["swe_python_env"] != str(SWE_ENV)):
            raise ValueError("prepared execution paths differ from fixed inputs")
        config = json.loads((run_dir / run["config"]).read_text())
        if (config != run["config_snapshot"] or config.get("max_context_tokens") != AGENT_CONTEXT_TOKENS
                or config.get("enable_thinking") is not True
                or config.get("native_tool_protocol", False) is not native_tools):
            raise ValueError("prepared worker config changed")
        initial = json.loads((run_dir / "initial-request.json").read_text())
        if sha256_file(root / REQUESTS) != run["dataset_requests_sha256"] \
                or initial != load_initial_request(root / REQUESTS):
            raise ValueError("prepared initial problem statement changed")
        source_evidence = copy_verified_source(
            source, root / run["source_manifest"], workspace,
            expected_manifest_sha256=run["source_evidence"]["manifest_sha256"])
        write_json(results / "source-verification.json", source_evidence)
        (workspace.parent / "README.md").write_text(
            "# Per-run SWE workspace\n\n[repo/](repo/) is a writable copy of the fixed "
            "read-only Marshmallow base. Controller temporary files belong here; "
            "durable trajectory evidence and the final diff are in the matching experiment directory.\n")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HOME=str(root / "outputs/cache/huggingface"),
                          TMPDIR=str(workspace.parent))
        if tokenizer_loader is None:
            from transformers import AutoTokenizer
            tokenizer_loader = lambda path: AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokenizer = tokenizer_loader(str(root / config["target_path"]))
        executor = ToolExecutor(
            sandbox_factory(workspace, root / SWE_ENV, root / "outputs/logs/other/smoke"),
            root=root)
        with (root / run["wait_log"]).open("x") as wait_log:
            # Bound the existing polling helper, including its nvidia-smi subprocess.
            elapsed = time.monotonic() - started
            signal.setitimer(signal.ITIMER_REAL, min(BUDGET["gpu_wait_seconds"],
                                                     BUDGET["driver_seconds"] - elapsed))
            try:
                free = gpu_wait(GPU_UUID, run["minimum_free_mib"], BUDGET["gpu_wait_seconds"], wait_log)
            finally:
                signal.setitimer(signal.ITIMER_REAL,
                                max(0.001, BUDGET["driver_seconds"] - (time.monotonic() - started)))
        client = client_factory(
            python=PYTHON, config=run_dir / run["config"], gpu_uuid=GPU_UUID,
            log_path=run["worker_log"], output_path=results / "worker.jsonl",
            cwd=root, request_timeout=max(0.001, BUDGET["driver_seconds"] - (time.monotonic() - started)),
            shutdown_timeout=BUDGET["worker_shutdown_seconds"])
        worker.update(command=client.command, started_at=now(), gpu_free_mib_at_launch=free,
                      log=run["worker_log"], output=str((results / "worker.jsonl").relative_to(root)),
                      worker_session=client.worker_session)
        print(json.dumps(worker), flush=True)
        client.__enter__()
        schema_provider = (lambda: tool_schemas(("bash", "finish"))) if native_tools else None
        warmup = validate_request({
            "request_id": f"swe-agent-warmup:{run['run_tag']}",
            "benchmark": "swe-agent-warmup", "task_id": "load-only", "turn_id": 0,
            "messages": [{"role": "user", "content": "Ready."}],
            "generation": {"max_new_tokens": 0},
            **({"tools": schema_provider()} if schema_provider else {}),
        })
        write_json(run_dir / "warmup-request.json", warmup)
        client.send(warmup)
        warmup_ok = True
        worker["warmup_finished_at"] = now()
        remaining = min(BUDGET["task_seconds"],
                        BUDGET["driver_seconds"] - (time.monotonic() - started))
        if remaining <= 0:
            raise TimeoutError("driver budget exhausted before Agent task")
        client.request_timeout = remaining
        agent = run_agent(
            AssistantTextClient(client, tokenizer), initial, executor, run["tool_instructions"],
            directory=results, max_turns=BUDGET["max_turns"], max_seconds=remaining,
            allow_thinking=True, allow_native_tools=True,
            native_tool_protocol=native_tools, tool_schema_provider=schema_provider)
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error),
                   "traceback": traceback.format_exc()}
        print(failure["traceback"], flush=True)
    finally:
        # Defer operator signals only. SIGALRM continues to enforce direct --run's
        # absolute deadline, independently of the outer launcher's timeout.
        total_deadline = started + BUDGET["total_seconds"]
        finalization_deadline = min(time.monotonic() + BUDGET["finalization_seconds"],
                                    total_deadline - BUDGET["summary_seconds"])
        owned_diff = []
        requests, events, followups = [], [], 0
        finalization_timed_out = False
        for sig in signals[:-1]:
            signal.signal(sig, lambda signum, _frame: pending.append(signum))

        def hard_stop(_signum, _frame):
            for process in owned_diff:
                _kill_diff(process)
            process = getattr(client, "process", None)
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            # A provisional failed summary already exists. Even pathological
            # filesystem stalls must not leave direct --run alive beyond 600s.
            os._exit(124)

        def arm_hard_deadline():
            signal.signal(signal.SIGALRM, hard_stop)
            signal.setitimer(signal.ITIMER_REAL, max(0.001, total_deadline - time.monotonic()))

        def finalization_expired(_signum, _frame):
            arm_hard_deadline()
            raise FinalizationDeadline("cleanup deadline reached; reserving time to save summary")

        arm_hard_deadline()
        try:
            # Write failure evidence before any potentially expensive cleanup.
            # Only this run's own provisional summary is atomically replaced.
            summary = {
                "run_tag": run["run_tag"], "run_type": "smoke", "mode": "real_agent",
                "status": "failed", "exit_code": 124, "finished_at": None,
                "elapsed_seconds": time.monotonic() - started,
                "task_id": TASK_ID, "agent": agent, "worker": worker,
                "failure": failure or {"type": "FinalizationIncomplete",
                    "message": "Finalization began but has not completed; inspect worker/status evidence."},
                "workspace_diff": {"status": "pending", "complete": False},
                "finalization": {"status": "incomplete", "started_at": now()},
                "frozen_replay": run["frozen_replay"], "quality_evaluated": False,
                "official_swe_scoring": False, "log": run["launcher_log"],
                "state_file": run["status_file"],
                "timing_scope": "Real Agent task after load-only warmup; shared-GPU smoke, not formal speed or SWE quality.",
            }
            write_json(run_dir / "summary.json", summary)
            signal.signal(signal.SIGALRM, finalization_expired)
            signal.setitimer(signal.ITIMER_REAL,
                            max(0.001, finalization_deadline - time.monotonic()))
            try:
                if client is not None:
                    try:
                        # StreamWorkerClient has at most three bounded waits.
                        client.shutdown_timeout = min(
                            BUDGET["worker_shutdown_seconds"],
                            max(0.001, (finalization_deadline - time.monotonic()) / 3))
                        worker["exit_code"] = client.close(
                            graceful=failure is None and agent.get("termination") in {"finished", "turn_limit"})
                    except Exception as error:
                        worker["cleanup_error"] = f"{type(error).__name__}: {error}"
                        worker["exit_code"] = client.returncode
                worker["finished_at"] = now()
                write_json(root / run["worker_status"], worker)
                worker_status_written = True
                if workspace.is_dir():
                    diff = capture_workspace_diff_bounded(
                        source, workspace, results,
                        deadline=min(time.monotonic() + BUDGET["diff_seconds"],
                                     finalization_deadline - BUDGET["diff_reap_seconds"]),
                        stop_requested=lambda: bool(pending), owned_processes=owned_diff)
                requests = _jsonl(results / "requests.jsonl")
                events = _jsonl(results / "events.jsonl")
            except FinalizationDeadline as error:
                finalization_timed_out = True
                failure = failure or {"type": type(error).__name__, "message": str(error)}
                diff = diff or {"status": "timed_out", "complete": False,
                                "error": "finalization deadline reached"}
            except BaseException as error:
                failure = failure or {"type": type(error).__name__, "message": str(error),
                                      "traceback": traceback.format_exc()}
                diff = diff or {"status": "failed", "complete": False, "error": str(error)}
            finally:
                arm_hard_deadline()
            process = getattr(client, "process", None)
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=max(0.001, min(BUDGET["diff_reap_seconds"],
                                                       total_deadline - time.monotonic())))
                except Exception as error:
                    worker["cleanup_error"] = f"{type(error).__name__}: {error}"
            # close() can reap successfully in its finally and then propagate
            # FinalizationDeadline before its return value is assigned. Always
            # sample the actual final state, including already-exited processes.
            if client is not None:
                worker["exit_code"] = process.poll() if process is not None else client.returncode
            worker["finished_at"] = now()
            if worker_status_written:
                write_json(results / "worker-status-final.json", worker)
                os.replace(results / "worker-status-final.json", root / run["worker_status"])
            else:
                write_json(root / run["worker_status"], worker)
            model_ids = {item["request_id"] for item in events if item["kind"] == "model"}
            observations = executor.observations if executor is not None else []
            followups = sum(any(
                message.get("role") == "tool" and message.get("content") in observations
                for message in request["messages"])
                for request in requests if request["request_id"] in model_ids)
            actual_calls = executor.actual_tool_calls if executor is not None else 0
            if not agent:
                agent = {
                    "mode": "real_agent", "termination": "interrupted" if failure and
                        failure["type"] in {"InterruptedError", "KeyboardInterrupt"} else "driver_error",
                    "model_attempts": len(requests), "model_turns": len(model_ids),
                    "tool_calls": sum(item["kind"] == "tool" for item in events),
                    "parse_errors": sum(item["kind"] == "parse_error" for item in events),
                    "quality_evaluated": False,
                }
            acceptance = engineering_acceptance(
                agent, actual_tool_calls=actual_calls, actual_followups=followups,
                worker_exit_code=worker["exit_code"], warmup_ok=warmup_ok)
            acceptance["checks"]["workspace_diff_complete"] = bool(diff and diff.get("complete"))
            acceptance["passed"] = all(acceptance["checks"].values())
            if diff and not diff.get("complete") and failure is None:
                failure = {"type": "WorkspaceDiffError", "message": diff.get("error", diff["status"])}
            exit_code = int(not acceptance["passed"] or failure is not None
                            or bool(pending) or "cleanup_error" in worker)
            summary.update({
                "status": "passed" if exit_code == 0 else "failed", "exit_code": exit_code,
                "finished_at": now(), "elapsed_seconds": time.monotonic() - started,
                "task_id": TASK_ID, "agent": agent, "worker": worker,
                "actual_tool_calls": actual_calls, "actual_observation_followup_turns": followups,
                "engineering_acceptance": acceptance, "failure": failure,
                "pending_stop_signals": pending, "workspace_diff": diff,
                "finalization": {"status": "completed", "timed_out": finalization_timed_out},
            })
            write_json(results / "summary-final.json", summary)
            os.replace(results / "summary-final.json", run_dir / "summary.json")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", type=Path, metavar="RUN_DIR")
    parser.add_argument("--config", type=Path, metavar="PROJECT_CONFIG_PATH",
                        help="with --prepare, explicitly select an archived project Gemma AR configuration")
    parser.add_argument("--native-tools", action="store_true",
                        help="with --prepare, use Gemma native function calls and structured tool history")
    args = parser.parse_args()
    if args.config is not None and not args.prepare:
        parser.error("--config is only supported with --prepare")
    if args.native_tools and not args.prepare:
        parser.error("--native-tools is only supported with --prepare")
    if args.prepare:
        directory = prepare(config_path=args.config, native_tools=args.native_tools)
        run = json.loads((directory / "run.json").read_text())
        session = f"swe-agent-{run['run_tag']}-{run['launch_id']}"
        print(json.dumps({
            "run_tag": run["run_tag"], "run_dir": str(directory.relative_to(ROOT)),
            "tmux_session": session, "launcher_log": run["launcher_log"],
            "status_file": run["status_file"],
            "launch_command": shlex.join([
                "tmux", "new-session", "-d", "-s", session, "-c", str(ROOT),
                "bash", str((directory / "launch.sh").relative_to(ROOT))]),
        }, indent=2))
        return 0
    return run_prepared(args.run)


if __name__ == "__main__":
    raise SystemExit(main())
