"""Frozen stage-one task matrix and resumable, bounded persistent-worker execution.

Preparation reads only public task inputs. Scoring data is never opened here.
The runner does not judge answer correctness or compare unequal work as speedup.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import time

from .client import StreamWorkerClient, WorkerTimeoutError, WorkerProtocolError
from .contracts import validate_request
from .metrics import summarize_cycles


METHODS = ("ar", "eagle3", "dflash")
GPU_UUID = "GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7"
BENCHMARKS = {"swe-bench-verified": (200, 1, "instance_id"), "interlv-level2": (200, 16, "id")}
BUDGET = {"request_seconds_by_benchmark": {"swe-bench-verified": None, "interlv-level2": None},
          "warmup_request_seconds": 120, "load_seconds": 600, "task_seconds": None,
          "max_turns": None, "timeout_retries": 0, "max_new_tokens": 2048,
          "max_context_tokens": 65536, "gpu_wait_seconds": 600, "shutdown_seconds": 10}
EXECUTION_POLICY = {"stop_on_length": True, "on_task_error": "continue_next_task",
                    "primary_metrics": "all_attempts"}


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    data = json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    if exclusive:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(data)
        return
    temporary = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    try:
        write_json(temporary, value, exclusive=True)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _directory(path, description):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    readme = path / "README.md"
    if not readme.exists():
        readme.write_text(description.rstrip() + "\n", encoding="utf-8")
    return path


def _code_hashes(root):
    files = list((root / "sdbench").rglob("*.py"))
    files += [root / "scripts" / name for name in (
        "stage1/run_stage1_formal.py", "decode/run_decode_matrix.py", "stage1/run_swe_agent_smoke.py",
        "stage1/prepare_swe_oci.py", "stage1/run_interlv_agent_smoke.py")
        if (root / "scripts" / name).is_file()]
    for repository in ("DeepSpec", "Qwen3-VL-Embedding"):
        files.extend((root / "third_party" / repository).rglob("*.py"))
    manifest = root / "third_party/manifest.json"
    if manifest.is_file():
        files.append(manifest)
    return {str(path.relative_to(root)): sha256_file(path) for path in sorted(files)}


def _model_files(directory):
    return sorted(path for path in directory.rglob('*') if path.is_file()
                  and not any(part.startswith('.') or part == '__pycache__'
                              for part in path.relative_to(directory).parts)
                  and path.name != 'README.md')


def _freeze_models(root, document, run_type):
    """Hash actual runtime files; upstream revisions alone do not freeze local assets."""
    directories = set()
    for worker in document['workers']:
        config = worker['config']
        directories.add(str(root / config['target_path']))
        if config.get('draft_path'):
            directories.add(str(root / config['draft_path']))
        elif run_type == 'formal' and config['method'] != 'ar':
            raise ValueError('formal speculative workers require an actual draft_path')
    retriever = document.get('tool_resources', {}).get('interlv', {}).get(
        'model_path', 'models/Qwen3-VL-Embedding-2B')
    if run_type == 'formal' or (root / retriever).is_dir():
        directories.add(str(root / retriever))
    manifest_path = root / 'models/manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if run_type == 'formal' and (manifest is None or manifest.get('status') != 'verified'):
        raise ValueError('formal runs require a verified model manifest')
    hashes, inventory = {}, {}
    if manifest is not None:
        hashes[str(manifest_path)] = sha256_file(manifest_path)
    for value in sorted(directories):
        directory = Path(value)
        if not directory.is_dir() or not (directory/'config.json').is_file():
            raise ValueError('model directory/config is missing: ' + value)
        files = _model_files(directory)
        inventory[value] = [str(path.relative_to(directory)) for path in files]
        for path in files:
            hashes[str(path)] = sha256_file(path)
        if run_type == 'formal':
            records = [item for item in manifest['models'] if root/item['local_path'] == directory]
            if len(records) != 1 or records[0].get('status') != 'verified':
                raise ValueError('model directory missing from verified manifest: ' + value)
            declared = {item['path']: item for item in records[0]['files']}
            weights = [path for path in files if path.suffix in ('.safetensors','.bin')]
            if not weights:
                raise ValueError('model has no local weights: ' + value)
            for path in weights:
                expected = declared.get(str(path.relative_to(directory)), {})
                if expected.get('sha256') != hashes[str(path)] or expected.get('size') != path.stat().st_size:
                    raise ValueError('model weight differs from verified manifest: ' + str(path))
    return hashes, inventory


def _generation_overrides(document):
    if "generation_overrides" not in document:
        return {}
    raw = document["generation_overrides"]
    if not isinstance(raw, dict) or set(raw) - {"temperature", "repetition_penalty"}:
        raise ValueError("generation_overrides only supports temperature and repetition_penalty")
    normalized = validate_request({
        "request_id": "policy", "benchmark": "synthetic", "task_id": "policy", "turn_id": 0,
        "messages": [{"role": "user", "content": "policy validation"}],
        "generation": {"max_new_tokens": 0, **raw},
    })["generation"]
    return {key: normalized[key] for key in ("temperature", "repetition_penalty")}


def _validate_workers(document, root, run_type):
    generation_overrides = _generation_overrides(document)
    workers = document.get("workers", [])
    if len(workers) != 3 or [w.get("config", {}).get("method") for w in workers] != list(METHODS):
        raise ValueError("workers must contain exactly ar, eagle3, dflash in this order")
    common = ("backend", "model_id", "target_path", "target_revision", "dtype", "vision_dtype",
              "attention", "sdpa_backend", "device", "max_context_tokens", "enable_thinking",
              "native_tool_protocol", "cache_implementation", "timing_detail")
    for worker in workers:
        config = worker["config"]
        if any(config.get(key) != workers[0]["config"].get(key) for key in common):
            raise ValueError("workers must share target, precision, attention, context and device")
        if config.get("max_context_tokens") != 65536:
            raise ValueError("workers require max_context_tokens=65536")
        if config.get("enable_thinking") is not True or config.get("native_tool_protocol") is not True:
            raise ValueError("workers require thinking and native tool protocol explicitly enabled")
        if config.get("ar_implementation") == "native_generate":
            raise ValueError("native_generate is a gate reference, not a formal method")
        if not worker.get("python") or type(worker.get("min_free_mib")) is not int:
            raise ValueError("each worker requires python and integer min_free_mib")
    evidence = {}
    if run_type == "formal":
        validation = document.get("validation", {})
        if validation.get("status") != "passed" or not validation.get("evidence"):
            raise ValueError("formal workers require passed validation with evidence")
        if validation.get("workers_sha256") != canonical_sha256(workers):
            raise ValueError("validated workers hash changed")
        if generation_overrides and validation.get("generation_overrides_sha256") != canonical_sha256(generation_overrides):
            raise ValueError("validated generation overrides hash missing or changed")
        for item in validation["evidence"]:
            path = root / item["path"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError("validation evidence changed")
            evidence[str(path.absolute())] = item["sha256"]
    return evidence


def prepare_run(*, root, workers_file, datasets, run_tag, run_type="formal", total_seconds=72 * 3600):
    """Create an immutable run; no worker, tokenizer, GPU or tool is started."""
    root, workers_file = Path(root).absolute(), Path(workers_file).absolute()
    if run_type not in ("formal", "smoke"):
        raise ValueError("runner accepts formal or smoke, never relabelled results")
    if not re.fullmatch(r"\d{8}-\d{6}-[a-z0-9][a-z0-9-]*", run_tag):
        raise ValueError("invalid run_tag")
    if type(total_seconds) not in (int, float) or not math.isfinite(total_seconds) or total_seconds <= 0:
        raise ValueError("total_seconds must be finite and positive")
    if set(datasets) != set(BENCHMARKS):
        raise ValueError("both public benchmark datasets must be supplied")
    document = json.loads(workers_file.read_text())
    if document.get("execution_policy", EXECUTION_POLICY) != EXECUTION_POLICY:
        raise ValueError("workers execution_policy differs from the current controller policy")
    if document.get("budget", BUDGET) != BUDGET:
        raise ValueError("workers budget differs from the current controller budget")
    benchmark_order = document.get("benchmark_order", list(BENCHMARKS))
    if (not isinstance(benchmark_order, list) or len(benchmark_order) != len(BENCHMARKS)
            or any(not isinstance(name, str) for name in benchmark_order)
            or set(benchmark_order) != set(BENCHMARKS)):
        raise ValueError("benchmark_order must list both benchmarks exactly once")
    max_turns = 30 if run_type == "smoke" else BUDGET["max_turns"]
    if "smoke_max_turns" in document:
        if run_type != "smoke":
            raise ValueError("smoke_max_turns is only allowed for smoke runs")
        max_turns = document["smoke_max_turns"]
        if type(max_turns) is not int or not 1 <= max_turns <= 30:
            raise ValueError("smoke_max_turns must be an integer from 1 to 30")
    source_hashes = {str(workers_file): sha256_file(workers_file)}
    source_hashes.update(_validate_workers(document, root, run_type))
    generation_overrides = _generation_overrides(document)
    controller_python = document.get('controller_python')
    if not isinstance(controller_python, str) or not controller_python.strip():
        raise ValueError('controller_python must be explicitly configured')
    if run_type == 'formal' and not os.access(root / controller_python, os.X_OK):
        raise ValueError('controller_python is not executable')
    model_hashes, model_inventory = _freeze_models(root, document, run_type)
    source_hashes.update(model_hashes)
    sources, requests, metadata, blocks, items = {}, {}, {}, [], []
    for benchmark in benchmark_order:
        expected, block_size, id_key = BENCHMARKS[benchmark]
        dataset = Path(datasets[benchmark]).absolute()
        manifest = json.loads((dataset / "manifest.json").read_text())
        ids = [str(task_id) for task_id in manifest["task_ids"]]
        if (len(ids) != len(set(ids)) or len(ids) != manifest["task_count"]
                or run_type == "formal" and len(ids) != expected):
            raise ValueError("dataset manifest has unexpected task count or duplicate IDs")
        loaded = {}
        for name in ("requests.jsonl", "tasks.jsonl"):
            path = dataset / name
            digest = sha256_file(path)
            if digest != manifest["files"][name]["sha256"]:
                raise ValueError("public input hash differs from manifest")
            source_hashes[str(path)] = digest
            loaded[name] = [json.loads(line) for line in path.read_text().splitlines()]
        source_hashes[str(dataset / "manifest.json")] = sha256_file(dataset / "manifest.json")
        reqs = {r["task_id"]: r for r in loaded["requests.jsonl"]}
        tasks = {str(t[id_key]): t for t in loaded["tasks.jsonl"]}
        if (len(reqs) != len(loaded["requests.jsonl"]) or len(tasks) != len(loaded["tasks.jsonl"])
                or set(reqs) != set(ids) or set(tasks) != set(ids)):
            raise ValueError("requests, task metadata and manifest IDs must correspond exactly")
        for task_id in ids:
            request = deepcopy(reqs[task_id])
            if request["benchmark"] != benchmark:
                raise ValueError("request benchmark differs from dataset")
            request["generation"]["max_new_tokens"] = BUDGET["max_new_tokens"]
            request["generation"].update(generation_overrides)
            validate_request(request)
            requests[benchmark + ":" + task_id] = request
            metadata[benchmark + ":" + task_id] = tasks[task_id]
        sources[benchmark] = {"directory": str(dataset), "manifest": manifest, "task_count": len(ids)}
        for offset in range(0, len(ids), block_size):
            number = len(blocks)
            methods = list(METHODS[number % 3:] + METHODS[:number % 3])
            block = {"block_id": number, "benchmark": benchmark,
                     "task_ids": ids[offset:offset + block_size], "methods": methods}
            blocks.append(block)
            for method in methods:
                for task_id in block["task_ids"]:
                    items.append({"key": f"{benchmark}:{task_id}:{method}", "benchmark": benchmark,
                                  "task_id": task_id, "method": method, "block_id": number})
    code_hashes = _code_hashes(root)
    run_dir = root / "outputs/experiments" / run_type / "stage1-live-agent" / run_tag
    _directory(run_dir.parent, "# Stage-one live-agent runs\n\nEach timestamped subdirectory is a separately frozen run. Consult its README.md, run.json, plan.json, summary.json and launch.sh. Never relabel smoke outputs as formal results.")
    run_dir.mkdir(parents=True, exist_ok=False)
    _directory(run_dir, "# Frozen stage-one run\n\n[run.json](run.json) records budgets and inputs; "
               "[plan.json](plan.json) is the complete ordered matrix; [summary.json](summary.json) is live progress.\n"
               "[inputs/](inputs/README.md) contains frozen public inputs and configuration; "
               "[results/](results/README.md) contains immutable attempts and worker evidence; "
               "[launches/](launches/README.md) retains every launch. Use launch.sh to start a named tmux session.")
    for name, description in (("inputs", "Frozen public task requests, metadata, worker configs and hashes; no scoring data."),
                              ("results", "Attempt directories and worker sessions; every attempt has its own summary."),
                              ("launches", "One JSON record per unique controller launch, including budget and exit status.")):
        _directory(run_dir / name, description)
    frozen = {"plan.json": {"items": items, "blocks": blocks}, "inputs/requests.json": requests,
              "inputs/tasks.json": metadata, "inputs/workers.json": document}
    for method, worker in zip(METHODS, document["workers"]):
        frozen[f"inputs/{method}.json"] = worker["config"]
    for name, value in frozen.items():
        write_json(run_dir / name, value, exclusive=True)
    run = {"schema_version": 1, "run_tag": run_tag, "run_type": run_type, "created_at": now(),
           "run_directory": str(run_dir.relative_to(root)),
           "purpose": ("Live native-tool Gemma trajectories on the full held-out benchmark matrix"
                       if run_type == 'formal' else "Bounded development-input integration check of the live-agent controller"),
           "question": "Measure trajectories, decoding acceptance, costs and operational outcomes for AR/EAGLE3/DFlash",
           "acceptance": "Every planned task-method reaches a preserved terminal outcome; this is not answer accuracy",
           "metrics": "All-attempt decoding measurements regardless of task success; ratio-of-sums acceptance; explicit missing coverage",
           "execution_policy": deepcopy(EXECUTION_POLICY),
           "gpu_uuid": GPU_UUID, "benchmark_order": benchmark_order,
           "budget": {**BUDGET, "max_turns": max_turns,
                                          "total_seconds": total_seconds}, "seed": None,
           "generation": f"greedy; native tools and thinking; max_new_tokens={BUDGET['max_new_tokens']}; explicit generation_overrides applied to each request",
           "generation_overrides": generation_overrides,
           "sources": sources, "source_hashes": source_hashes, "code_hashes": code_hashes,
           "model_inventory": model_inventory, "controller_python": controller_python,
           "workers": document["workers"], "tool_resources": document.get("tool_resources", {}),
           "warmup_requests": document.get("warmup_requests", []),
           "logs_directory": f"outputs/logs/eval/{run_type}", "launches": "launches/",
           "actual_command": [str(root / controller_python), "-B", "-u",
                              str(root / "scripts/stage1/run_stage1_formal.py"), "run", "--run-dir", str(run_dir)],
           "quality_evaluated": False}
    write_json(run_dir / "run.json", run, exclusive=True)
    launcher = "#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\n"
    launcher += "cd " + shlex.quote(str(root)) + "\n"
    launcher += "RUN_DIR=" + shlex.quote(str(run_dir)) + "\n"
    launcher += "LOG_DIR=" + shlex.quote(run["logs_directory"]) + "\n"
    launcher += "RUN_TAG=" + shlex.quote(run_tag) + "\n"
    launcher += 'if [[ "${1:-}" == "--inside" ]]; then\n'
    launcher += '  LAUNCH_ID="$2"\n  STATUS="$LOG_DIR/$RUN_TAG.$LAUNCH_ID.status"\n'
    launcher += '  [[ ! -e "$STATUS" && ! -L "$STATUS" ]] || exit 1\n'
    launcher += '  printf "started_at=%s\\nrun_tag=%s\\nlaunch_id=%s\\ngpu_uuid=%s\\nrun_dir=%s\\n" "$(date -Is)" "$RUN_TAG" "$LAUNCH_ID" '
    launcher += shlex.quote(GPU_UUID) + ' "$RUN_DIR"\n'
    launcher += "  printf '%s\\n' " + shlex.quote("command=" + shlex.join(run["actual_command"])) + "\n"
    launcher += "  set +e\n  timeout --signal=TERM --kill-after=30s " + str(math.ceil(total_seconds) + 30) + "s "
    launcher += shlex.join(run["actual_command"]) + ' --launch-id "$LAUNCH_ID"\n'
    launcher += '  code=$?\n  set -e\n  if [[ ! -e "$STATUS" && ! -L "$STATUS" ]]; then\n'
    launcher += '    printf "exit_code=%s\\nfinished_at=%s\\nphase=before_controller_status\\n" "$code" "$(date -Is)" > "$STATUS"\n'
    launcher += '  fi\n  exit "$code"\nfi\n'
    launcher += 'LAUNCH_ID="$(date +%Y%m%d-%H%M%S)-${RANDOM}"\n'
    launcher += 'mkdir -p "$LOG_DIR"\nLOG="$LOG_DIR/$RUN_TAG.$LAUNCH_ID.launcher.log"\n'
    launcher += 'SESSION="stage1-$RUN_TAG-$LAUNCH_ID"\n'
    launcher += 'tmux new-session -d -s "$SESSION" -c "$PWD" bash -C -c '
    inner = 'exec "$@" > "$0" 2>&1'
    launcher += shlex.quote(inner) + ' "$LOG" bash "$RUN_DIR/launch.sh" --inside "$LAUNCH_ID"\n'
    launcher += 'printf "tmux_session=%s\\nrun_tag=%s\\nlaunch_id=%s\\nlauncher_log=%s\\nstatus_file=%s\\nrun_dir=%s\\n" "$SESSION" "$RUN_TAG" "$LAUNCH_ID" "$LOG" "$LOG_DIR/$RUN_TAG.$LAUNCH_ID.status" "$RUN_DIR"\n'
    (run_dir / "launch.sh").write_text(launcher)
    (run_dir / "launch.sh").chmod(0o700)
    write_json(run_dir / "seal.json", {name: sha256_file(run_dir / name)
               for name in (*frozen, "run.json", "launch.sh")}, exclusive=True)
    write_json(run_dir / "summary.json", summarize_run(run, frozen["plan.json"], {}), exclusive=True)
    return run_dir


@contextmanager
def claim_run(run_dir):
    """Advisory kernel lock survives stale files, but excludes concurrent controllers."""
    with (Path(run_dir) / ".controller.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("run is already active") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def aggregate_metrics(records):
    records = list(records)
    fields = ("accepted_committed", "proposed_path_token_count", "verification_cycle_count",
              "committed_token_count", "proposal_count", "accepted_verified", "cycle_count",
              "tree_proposal_count")
    totals = {name: sum(record.get(name, 0) for record in records) for name in fields}
    accepted, proposed, cycles = (totals[name] for name in fields[:3])
    totals.update(acceptance_rate=accepted / proposed if proposed else None,
                  verified_acceptance_rate=totals["accepted_verified"] / proposed if proposed else None,
                  mean_accepted_length=accepted / cycles if cycles else None,
                  mean_committed_length=(totals["committed_token_count"] / totals["cycle_count"]
                                         if totals["cycle_count"] else None))
    # Retain every measured timing even when some responses lack that timer.
    totals["timing_observations"] = {name: sum(
        record.get("timing_observations", {}).get(name, 0) for record in records)
        for name in ("draft_seconds", "verify_seconds", "total_seconds")}
    for name in totals["timing_observations"]:
        values = [record.get(name) for record in records]
        totals[name] = math.fsum(values) if values and all(v is not None for v in values) else None
        totals["known_" + name] = math.fsum(
            record.get("known_" + name, record.get(name)) or 0 for record in records)
    for field in ("tree_node_utilization", "verified_tree_node_utilization"):
        denominator = totals["tree_proposal_count"]
        eligible = [r for r in records if r.get("tree_proposal_count", 0)]
        totals[field] = (math.fsum(r[field] * r["tree_proposal_count"] for r in eligible) / denominator
                         if denominator and all(r.get(field) is not None for r in eligible) else None)
    return totals


def _sum_known(records, field):
    values = [record.get(field) for record in records]
    return math.fsum(values) if all(value is not None for value in values) else None


def summarize_measurements(records):
    """Aggregate persisted responses, pairing tokens and time from identical rows."""
    records = list(records)
    valid = [r for r in records if r.get("measurement_valid")]
    result = {"request_count": len(records), "measured_response_count": len(valid),
              "missing_or_invalid_response_count": len(records) - len(valid),
              "known_generated_tokens": sum(r["generated_tokens"] for r in valid),
              "timings": {}, "throughput": {},
              "scope": "All persisted valid response measurements, including errors and length stops; no task-success filter"}
    names = {"prefill_seconds", "decode_seconds", "model_seconds", "preprocess_seconds",
             "total_seconds", "worker_seconds", "cleanup_seconds"}
    names.update(name for r in valid for name in r.get("timings", {}))
    for name in sorted(names):
        pairs = [(r["generated_tokens"], r.get("timings", {}).get(name)) for r in valid]
        pairs = [(tokens, value) for tokens, value in pairs
                 if type(value) in (int, float) and math.isfinite(value) and value >= 0]
        seconds = math.fsum(value for _, value in pairs)
        result["timings"][name] = {"known_seconds": seconds, "measured_responses": len(pairs),
                                    "missing_responses": len(records) - len(pairs)}
        if name in ("decode_seconds", "worker_seconds"):
            tokens = sum(tokens for tokens, _ in pairs)
            result["throughput"][name] = {"tokens": tokens, "seconds": seconds,
                                           "tokens_per_second": tokens / seconds if seconds > 0 else None,
                                           "measured_responses": len(pairs)}
    return result


def _outcome(agent):
    if agent.get("termination") in ("finished", "turn_limit"):
        return "completed"
    if agent.get("termination") == "asset_dependency_excluded":
        return "excluded"
    if agent.get("termination") == "output_token_limit":
        return "limited"
    if agent.get("termination") == "deadline" or (agent.get("termination") == "model_error"
            and agent.get("error_type") in ("WorkerTimeoutError", "TimeoutError")):
        return "timeout"
    return "other"


def _can_continue_task_error(agent):
    """Task-local failures may advance; corruption and broken infrastructure may not."""
    if agent.get("termination") == "tool_execution_failed":
        return True
    if agent.get("termination") != "model_error" or agent.get("worker_validation_error"):
        return False
    if agent.get("error_type") != "WorkerResponseError":
        return False
    failure = agent.get("worker_error") or {}
    if not isinstance(failure, dict) or failure.get("stage") != "generate":
        return False
    message = str(failure.get("message", "")).lower()
    return not any(value in message for value in ("nan", "infinity", "no finite candidate"))


def _item_state(attempts, retries):
    for record in attempts:
        if record["outcome"] in ("completed", "excluded", "limited", "other"):
            return record["outcome"], record if record["outcome"] == "completed" else None
    if len(attempts) >= retries + 1:
        return "timeout", None
    return "pending", None


def summarize_run(run, plan, attempts, *, state="prepared", error=None, _groups=True):
    counts = Counter(planned=len(plan["items"]), started=0, completed=0, limited=0, timeout=0, excluded=0, other=0, pending=0)
    selected, all_attempts, selection = [], [], {}
    for item in plan["items"]:
        records = attempts.get(item["key"], [])
        counts["started"] += bool(records)
        outcome, chosen = _item_state(records, run["budget"]["timeout_retries"])
        counts[outcome] += 1
        all_attempts.extend(records)
        if chosen:
            selected.append(chosen)
            selection[item["key"]] = chosen["directory"]
    def cost(records):
        return {"attempt_count": len(records),
                **{field: _sum_known(records, field) for field in (
                    "attempt_wall_seconds", "task_wall_seconds", "model_worker_seconds",
                    "model_request_wall_seconds", "tool_wall_seconds", "generated_tokens")},
                "known_generated_tokens": sum(r.get("known_generated_tokens", r.get("generated_tokens")) or 0 for r in records),
                "unknown_token_attempts": sum(r.get("generated_tokens") is None for r in records),
                "known_model_worker_seconds": math.fsum(r.get('known_model_worker_seconds', r.get('model_worker_seconds')) or 0 for r in records),
                "unknown_worker_time_attempts": sum(r.get('model_worker_seconds') is None for r in records),
                "decoding": aggregate_metrics(r.get("decoding", {}) for r in records),
                "response_measurements": summarize_measurements(
                    measurement for r in records for measurement in r.get("response_measurements", []))}
    result = {"run_tag": run["run_tag"], "run_type": run["run_type"], "updated_at": now(), "state": state,
            "counts": dict(counts), "attempt_counts": dict(Counter(r["outcome"] for r in all_attempts)),
            "selected_attempts": cost(selected), "all_attempts": cost(all_attempts), "selection": selection,
            "primary_metrics": "all_attempts",
            "raw_results": "results/", "quality_evaluated": False, "error": error,
            "interpretation": "All observed decoding measurements are retained regardless of task outcome. Completion is operational, not correctness. Live trajectories can have different output lengths; no equal-work speedup claim.",
            "timing_scope": "Selected task wall excludes load/warmup; attempt wall includes tool setup/finalization. All attempts retain failed/unknown costs. Launch wall includes initialization and waits."}
    if _groups:
        result["by_benchmark_method"] = {}
        for benchmark in BENCHMARKS:
            for method in METHODS:
                subset = {"items": [item for item in plan["items"]
                                    if item["benchmark"] == benchmark and item["method"] == method]}
                group = summarize_run(run, subset, attempts, state=state, _groups=False)
                result["by_benchmark_method"][benchmark + ":" + method] = {
                    key: group[key] for key in ("counts", "attempt_counts", "selected_attempts", "all_attempts")}
    return result


def _archive_artifacts(summary, attempt_dir, workspace_parent):
    """Copy tool exports before cleanup; temporary paths are never final artifacts."""
    summary = deepcopy(summary)
    if not isinstance(summary, dict):
        raise ValueError("tool finalize must return a dictionary")
    artifacts = summary.get("artifacts", [])
    if not artifacts:
        return summary
    destination = _directory(attempt_dir / "artifacts", "Durable tool exports, copied from the attempt workspace; filenames and SHA256 are recorded in the parent summary.json.")
    archived = []
    for artifact in artifacts:
        source, name = Path(artifact["path"]), artifact["name"]
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or name in ("README.md", ".", "..")):
            raise ValueError("unsafe or reserved tool artifact name")
        if not source.resolve().is_relative_to(workspace_parent.resolve()) or not source.is_file():
            raise ValueError("tool artifact must be a file inside its attempt workspace")
        target = destination / name
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with source.open("rb") as reader, os.fdopen(descriptor, "wb") as writer:
            for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                writer.write(chunk)
        archived.append({"path": str(target), "name": name, "sha256": sha256_file(target),
                         "bytes": target.stat().st_size})
    summary["artifacts"] = archived
    return summary


class AssistantTextClient:
    """Render native tokens for parsing, preserving archived raw worker records."""
    def __init__(self, client, tokenizer, *, metrics_path=None):
        self.client, self.tokenizer = client, tokenizer
        self.metrics, self.request_times, self.worker_times = [], [], []
        self.tokens, self.unknown_tokens = 0, False
        self.response_measurements = []
        self.metrics_path = Path(metrics_path) if metrics_path is not None else None
        if self.metrics_path is not None:
            with self.metrics_path.open("x", encoding="utf-8"):
                pass

    def _observe(self, request, record, error, seconds):
        response = record.get("response", {}) if isinstance(record, dict) else {}
        if not isinstance(response, dict):
            response = {}
        measurement = {"request_id": request["request_id"],
                       "received_request_id": response.get("request_id"),
                       "status": response.get("status"), "stop_reason": response.get("stop_reason"),
                       "request_wall_seconds": seconds,
                       "error_type": type(error).__name__ if error is not None else None,
                       "error": str(error) if error is not None else None,
                       "timings": deepcopy(response.get("timings", {})),
                       "metrics": deepcopy(response.get("metrics", {})),
                       "measurement_valid": False, "generated_tokens": None}
        try:
            if (record is None or isinstance(error, WorkerProtocolError)
                    or getattr(error, "validation_error", None)
                    or response.get("request_id") != request["request_id"]):
                raise ValueError("response is absent or its protocol/identity is not validated")
            tokens = response.get("output_token_ids")
            if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError("missing or invalid committed tokens")
            cycles = record["cycles"]
            metrics = summarize_cycles(cycles)
            if metrics["committed_token_count"] != len(tokens):
                raise ValueError("committed tokens and trace differ")
            for name in ("draft_seconds", "verify_seconds", "total_seconds"):
                metrics["known_" + name] = math.fsum(c[name] for c in cycles if c.get(name) is not None)
            self.metrics.append(metrics)
            self.tokens += len(tokens)
            self.worker_times.append(response.get("timings", {}).get("worker_seconds"))
            measurement.update(measurement_valid=True, generated_tokens=len(tokens), trace_metrics=metrics)
        except (KeyError, TypeError, ValueError) as invalid:
            self.unknown_tokens = True
            measurement["measurement_error"] = str(invalid)
        self.response_measurements.append(measurement)
        if self.metrics_path is not None:
            with self.metrics_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(measurement, ensure_ascii=True, allow_nan=False) + "\n")

    @property
    def request_timeout(self):
        return self.client.request_timeout

    @request_timeout.setter
    def request_timeout(self, value):
        self.client.request_timeout = value

    def send(self, request):
        started = time.monotonic()
        record, failure = None, None
        try:
            record = self.client.send(request)
        except BaseException as error:
            record = getattr(error, "record", None)
            failure = error
            raise
        finally:
            elapsed = time.monotonic() - started
            self.request_times.append(elapsed)
            self._observe(request, record, failure, elapsed)
        rendered = deepcopy(record)
        response = rendered["response"]
        eos = response["metadata"]["comparison"]["resolved_generation"]["eos_token_ids"]
        if not isinstance(eos, list) or any(type(token) is not int for token in eos):
            raise ValueError("worker resolved EOS IDs must be an integer list")
        tokens = list(response["output_token_ids"])
        if tokens and tokens[-1] in eos:
            tokens.pop()
        response["output_text"] = self.tokenizer.decode(tokens, skip_special_tokens=False)
        return rendered


class BudgetExpired(BaseException):
    pass


class RunInterrupted(BaseException):
    pass


@contextmanager
def _signals(seconds):
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {signum: signal.getsignal(signum) for signum in signals}
    def interrupt(signum, _frame):
        if signum == signal.SIGALRM:
            raise BudgetExpired("cumulative run wall budget exhausted")
        raise RunInterrupted(f"interrupted by signal {signum}")
    try:
        for signum in signals:
            signal.signal(signum, interrupt)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _verify(run_dir, root):
    for name, digest in json.loads((run_dir / "seal.json").read_text()).items():
        if sha256_file(run_dir / name) != digest:
            raise ValueError("frozen run input changed: " + name)
    run = json.loads((run_dir / "run.json").read_text())
    for directory, expected in run['model_inventory'].items():
        if [str(path.relative_to(directory)) for path in _model_files(Path(directory))] != expected:
            raise ValueError('model file inventory changed: ' + directory)
    for path, digest in run["source_hashes"].items():
        if sha256_file(path) != digest:
            raise ValueError("source input changed: " + path)
    if _code_hashes(root) != run["code_hashes"]:
        raise ValueError("execution code changed since preparation")
    return run


def _scan_attempts(run_dir):
    attempts = {}
    for directory in sorted((run_dir / "results").glob("attempt-*")):
        meta = json.loads((directory / "attempt.json").read_text())
        path = directory / "summary.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = {**meta, "outcome": "other", "error": "attempt interrupted without final summary",
                      "directory": str(directory.relative_to(run_dir)), "generated_tokens": None,
                      "attempt_wall_seconds": None}
            write_json(path, result, exclusive=True)
        attempts.setdefault(meta["key"], []).append(result)
    for records in attempts.values():
        records.sort(key=lambda record: record["attempt_number"])
    return attempts


def run_prepared(*, root, run_dir, client_factory=StreamWorkerClient, resources_factory=None,
                 tokenizer_loader=None, agent_runner=None, gpu_waiter=None, launch_id=None):
    """Execute or resume the frozen plan. Returns 0 traversed, 75 budget, 1 diagnosis."""
    root, run_dir = Path(root).absolute(), Path(run_dir).absolute()
    with claim_run(run_dir):
        run = _verify(run_dir, root)
        plan = json.loads((run_dir / "plan.json").read_text())
        requests = json.loads((run_dir / "inputs/requests.json").read_text())
        tasks = json.loads((run_dir / "inputs/tasks.json").read_text())
        attempts = _scan_attempts(run_dir)
        launch_id = launch_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
        if not re.fullmatch(r"[a-zA-Z0-9-]+", launch_id):
            raise ValueError("unsafe launch_id")
        launch_path = run_dir / "launches" / (launch_id + ".json")
        spent = 0
        for path in (run_dir / "launches").glob("*.json"):
            old = json.loads(path.read_text())
            # A missing final status conservatively charges downtime too.
            spent += old.get("wall_seconds", max(0, time.time() - old["started_epoch"]))
        remaining = run["budget"]["total_seconds"] - spent
        logs = _directory(root / run["logs_directory"], "Stage-one worker, controller, wait and tool logs grouped by RUN_TAG.LAUNCH_ID.")
        prefix = run["run_tag"] + "." + launch_id
        status_path = logs / (prefix + ".status")
        wait_path = logs / (prefix + ".wait.log")
        if status_path.exists() or wait_path.exists() or launch_path.exists():
            raise FileExistsError("launch artifacts already exist")
        started = time.monotonic()
        retries = run["budget"]["timeout_retries"]
        policy = run.get("execution_policy", {})
        launch = {"launch_id": launch_id, "run_tag": run["run_tag"], "run_type": run["run_type"],
                  "started_at": now(), "started_epoch": time.time(), "budget_remaining_seconds": remaining,
                  "status": str(status_path), "wait_log": str(wait_path), "workers": []}
        write_json(launch_path, launch, exclusive=True)
        code, error, resources, client = 1, None, None, None
        def checkpoint(state):
            summary = summarize_run(run, plan, attempts, state=state, error=error)
            launches = [json.loads(path.read_text()) for path in (run_dir / "launches").glob("*.json")]
            workers = [worker for record in launches for worker in record.get("workers", [])]
            summary["initialization"] = {"worker_sessions": len(workers),
                "load_seconds_measured": sum(w.get("load_seconds", 0) for w in workers),
                "warmup_seconds_measured": sum(w.get("warmup_seconds", 0) for w in workers),
                "load_measurements": sum("load_seconds" in w for w in workers),
                "warmup_measurements": sum("warmup_seconds" in w for w in workers),
                "launch_wall_seconds_measured": sum(record.get("wall_seconds", 0) for record in launches),
                "unfinalized_launches": sum("wall_seconds" not in record for record in launches),
                "excluded_from_selected_trajectory_metrics": True}
            write_json(run_dir / "summary.json", summary)
        def close_worker(*, failed=False):
            nonlocal client
            if client is None:
                return
            current, client = client, None
            worker = launch["workers"][-1]
            try:
                worker["exit_code"] = current.close(graceful=not failed)
            except BaseException as exc:
                worker["cleanup_error"] = {"type": type(exc).__name__, "message": str(exc)}
                raise
            finally:
                worker["finished_at"] = now()
                write_json(launch_path, launch)
            if worker["exit_code"] not in (0, None) and not failed:
                raise RuntimeError("worker exited unsuccessfully; inspect preserved worker status")
        try:
            if remaining <= 0:
                raise BudgetExpired("cumulative run budget is exhausted")
            if any(r["outcome"] == "other" and not r.get("continue_next_task", False)
                   for records in attempts.values() for r in records):
                raise RuntimeError("previous non-timeout failure requires diagnosis; no automatic retry")
            if not any(_item_state(attempts.get(i["key"], []), retries)[0] == "pending" for i in plan["items"]):
                code = 0
            else:
                if resources_factory is None:
                    from .formal_tools import ToolResources
                    resources_factory = ToolResources
                if tokenizer_loader is None:
                    from transformers import AutoTokenizer
                    tokenizer_loader = lambda path: AutoTokenizer.from_pretrained(path, local_files_only=True)
                if agent_runner is None:
                    from .agent import run_agent
                    agent_runner = run_agent
                if gpu_waiter is None:
                    from scripts.decode.run_decode_matrix import wait_gpu
                    gpu_waiter = wait_gpu
                with _signals(remaining), wait_path.open("x") as wait_log:
                    resources = resources_factory(root, run)
                    tokenizer = tokenizer_loader(str(root / run["workers"][0]["config"]["target_path"]))
                    for block in plan["blocks"]:
                        for method in block["methods"]:
                            worker_config = next(w for w in run["workers"] if w["config"]["method"] == method)
                            for task_id in block["task_ids"]:
                                key = f"{block['benchmark']}:{task_id}:{method}"
                                records = attempts.setdefault(key, [])
                                while _item_state(records, retries)[0] == "pending":
                                    if client is None:
                                        gpu_waiter(run["gpu_uuid"], worker_config["min_free_mib"],
                                                   min(600, remaining - (time.monotonic() - started)), wait_log)
                                        worker_index = len(launch["workers"])
                                        worker_name = f"worker-{launch_id}-{worker_index:04d}"
                                        output_path = run_dir / "results" / (worker_name + ".jsonl")
                                        worker_log = logs / (prefix + "." + worker_name + ".log")
                                        client = client_factory(python=root / worker_config["python"],
                                            config=run_dir / "inputs" / (method + ".json"), gpu_uuid=run["gpu_uuid"],
                                            log_path=worker_log, output_path=output_path, cwd=root,
                                            request_timeout=run["budget"]["load_seconds"], shutdown_timeout=10)
                                        worker = {"method": method, "block_id": block["block_id"],
                                                  "worker_session": client.worker_session, "started_at": now(),
                                                  "command": client.command, "output": str(output_path), "log": str(worker_log)}
                                        launch["workers"].append(worker)
                                        write_json(launch_path, launch)
                                        client.__enter__()
                                        from .gemma_agent import tool_schemas
                                        warmup = {"benchmark": "synthetic-warmup", "task_id": "fixed", "turn_id": 0,
                                                  "messages": [{"role": "user", "content": "Count the numbers from one to ten."}],
                                                  "generation": {"max_new_tokens": 0, "eos_token_ids": [],
                                                                 **run.get("generation_overrides", {})},
                                                  "request_id": worker_name + ":load", "tools": tool_schemas(("finish",))}
                                        tick = time.monotonic()
                                        warmed = client.send(warmup)
                                        if warmed["response"]["output_token_ids"]:
                                            raise ValueError("load-only request unexpectedly generated tokens")
                                        worker["load_seconds"] = time.monotonic() - tick
                                        client.request_timeout = run["budget"]["warmup_request_seconds"]
                                        warmup["request_id"] = worker_name + ":warmup-text"
                                        warmup["generation"]["max_new_tokens"] = 8
                                        tick = time.monotonic()
                                        warmed = client.send(warmup)
                                        if len(warmed["response"]["output_token_ids"]) < 8:
                                            raise ValueError("synthetic text warmup must decode at least eight tokens")
                                        for index, fixed in enumerate(run["warmup_requests"]):
                                            fixed = deepcopy(fixed)
                                            fixed["generation"].update(run.get("generation_overrides", {}))
                                            fixed["request_id"] = worker_name + f":warmup-extra-{index}"
                                            fixed.setdefault("tools", tool_schemas(("finish",)))
                                            client.send(fixed)
                                        worker["warmup_seconds"] = time.monotonic() - tick
                                        write_json(launch_path, launch)
                                    number = len(records) + 1
                                    unique = f"{run['run_tag']}-{launch_id}-{block['block_id']:03d}-{method}-{hashlib.sha256(key.encode()).hexdigest()[:12]}-a{number}"
                                    attempt_dir = run_dir / "results" / ("attempt-" + unique)
                                    attempt_dir.mkdir()
                                    _directory(attempt_dir, "One immutable attempt: attempt.json identifies the matrix cell; requests/events preserve the trajectory; summary.json retains outcome, timing and tool exports.")
                                    workspace_parent = root / "outputs/tmp" / run["run_type"] / unique
                                    _directory(workspace_parent, "Attempt-local tool workspace; durable exports belong to the matching experiment attempt directory. repo/ is created by ToolResources.")
                                    request_prefix = f"{run['run_tag']}:{block['benchmark']}:{task_id}:{method}:attempt-{number}"
                                    meta = {"key": key, "attempt_number": number, "launch_id": launch_id,
                                            "run_tag": run["run_tag"], "run_type": run["run_type"], "started_at": now(),
                                            "request_prefix": request_prefix, "worker_session": client.worker_session,
                                            "worker_output": launch["workers"][-1]["output"],
                                            "directory": str(attempt_dir.relative_to(run_dir)), "workspace": str(workspace_parent / "repo")}
                                    write_json(attempt_dir / "attempt.json", meta, exclusive=True)
                                    tick, handle, agent, tool_summary = time.monotonic(), None, {}, None
                                    view = AssistantTextClient(client, tokenizer,
                                        metrics_path=attempt_dir / "model-metrics.jsonl")
                                    attempt_error = None
                                    try:
                                        handle = resources.start_attempt(block["benchmark"], tasks[f"{block['benchmark']}:{task_id}"],
                                                                         workspace_parent / "repo", logs / unique)
                                        request_seconds = run["budget"]["request_seconds_by_benchmark"][block["benchmark"]]
                                        client.request_timeout = (run["budget"]["task_seconds"]
                                                                  if request_seconds is None else request_seconds)
                                        agent = agent_runner(view, deepcopy(requests[f"{block['benchmark']}:{task_id}"]),
                                            handle.executor, handle.instructions, directory=attempt_dir,
                                            max_turns=run["budget"]["max_turns"], max_seconds=run["budget"]["task_seconds"],
                                            allow_thinking=True, allow_native_tools=True,
                                            native_tool_protocol=True, tool_schema_provider=handle.schema_provider,
                                            request_prefix=request_prefix,
                                            stop_on_length=policy.get("stop_on_length", False))
                                    except BaseException as exc:
                                        attempt_error = exc
                                        agent = dict(getattr(exc, "agent_summary", {}))
                                        agent.update(termination="interrupted" if isinstance(exc, (BudgetExpired, RunInterrupted)) else "infrastructure_error",
                                                     error_type=type(exc).__name__, error=str(exc))
                                    finally:
                                        try:
                                            if handle is not None:
                                                tool_summary = _archive_artifacts(handle.finalize(), attempt_dir, workspace_parent)
                                                if hasattr(handle, 'mark_archived'):
                                                    handle.mark_archived()
                                        except BaseException as exc:
                                            attempt_error = attempt_error or exc
                                            agent.update(termination="tool_finalize_error", error_type=type(exc).__name__, error=str(exc))
                                        finally:
                                            if handle is not None:
                                                try:
                                                    handle.close()
                                                except BaseException as exc:
                                                    attempt_error = attempt_error or exc
                                                    agent.update(termination="tool_close_error", error_type=type(exc).__name__, error=str(exc))
                                        outcome = _outcome(agent)
                                        continue_next = (attempt_error is None
                                            and policy.get("on_task_error") == "continue_next_task"
                                            and _can_continue_task_error(agent))
                                        measured_worker = (math.fsum(view.worker_times) if view.worker_times
                                            and not view.unknown_tokens
                                            and all(t is not None for t in view.worker_times) else None)
                                        result = {**meta, "outcome": outcome, "agent": agent, "tools": tool_summary,
                                                  "continue_next_task": continue_next,
                                                  "finished_at": now(), "attempt_wall_seconds": time.monotonic() - tick,
                                                  "task_wall_seconds": agent.get("task_wall_seconds"),
                                                  "tool_wall_seconds": agent.get("tool_wall_seconds"),
                                                  "model_worker_seconds": measured_worker,
                                                  "known_model_worker_seconds": max(
                                                      agent.get('model_worker_seconds') or 0,
                                                      math.fsum(value for value in view.worker_times if value is not None)),
                                                  "model_request_wall_seconds": math.fsum(view.request_times),
                                                  "generated_tokens": view.tokens if not view.unknown_tokens else None,
                                                  "known_generated_tokens": max(view.tokens, agent.get("generated_tokens", 0) or 0),
                                                  "decoding": aggregate_metrics(view.metrics),
                                                  "response_measurements": view.response_measurements,
                                                  "measurement_summary": summarize_measurements(view.response_measurements),
                                                  "model_metrics": "model-metrics.jsonl"}
                                        write_json(attempt_dir / "summary.json", result, exclusive=True)
                                        records.append(result)
                                        checkpoint("running")
                                    if attempt_error is not None:
                                        raise attempt_error
                                    if outcome == "other" and not continue_next:
                                        raise RuntimeError("non-timeout trajectory failure requires diagnosis: " + key)
                                    if outcome == "timeout" or (continue_next and agent.get("termination") == "model_error"):
                                        close_worker(failed=True)
                            close_worker()
                    code = 0
        except BudgetExpired as exc:
            code, error = 75, {"type": type(exc).__name__, "message": str(exc)}
        except RunInterrupted as exc:
            code, error = 130, {"type": type(exc).__name__, "message": str(exc)}
        except BaseException as exc:
            code, error = 1, {"type": type(exc).__name__, "message": str(exc)}
        finally:
            for cleanup in (lambda: close_worker(failed=code != 0),
                            lambda: resources.close() if resources is not None else None):
                try:
                    cleanup()
                except BaseException as exc:
                    code, error = 1, {"type": type(exc).__name__, "message": str(exc), "stage": "cleanup", "prior_error": error}
            launch.update(finished_at=now(), wall_seconds=time.monotonic() - started, exit_code=code, error=error)
            write_json(launch_path, launch)
            write_json(status_path, launch, exclusive=True)
            checkpoint("traversed" if code == 0 else "budget_exhausted" if code == 75 else "diagnosis_required")
        return code
