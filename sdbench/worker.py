"""One-model JSONL worker with explicit failure records and no AR fallback."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
import traceback

from .contracts import ContractError, request_fingerprint, validate_request, validate_response
from .metrics import summarize_cycles


def build_backend(config):
    name = config["backend"]
    if name == "gemma":
        from .backends.gemma import GemmaBackend
        return GemmaBackend(config)
    if name in {"qwen-vispec", "qwen-hivis", "qwen-native"}:
        from .backends.qwen import QwenBackend
        return QwenBackend(config)
    if name == "qwen-hivis-long":
        from .backends.hivis import HivisBackend
        return HivisBackend(config)
    if name == "qwen-agent-draft":
        from .backends.agent_draft import AgentDraftBackend
        return AgentDraftBackend(config)
    if name == "qwen-agent-rectifier":
        from .backends.agent_rectifier import AgentRectifierBackend
        return AgentRectifierBackend(config)
    if name == "qwen-agent-select":
        from .backends.agent_select import AgentSelectBackend
        return AgentSelectBackend(config)
    if name == "qwen-agent-rectifier-crop":
        from .backends.agent_crop import AgentRectifierCropBackend
        return AgentRectifierCropBackend(config)
    if name == "qwen-agent-msd-crop":
        from .backends.agent_crop import AgentMsdCropBackend
        return AgentMsdCropBackend(config)
    if name == "qwen-agent-return":
        from .backends.agent_return import AgentReturnBackend
        return AgentReturnBackend(config)
    if name == "qwen-agent-msd-return":
        from .backends.agent_return import AgentMsdReturnBackend
        return AgentMsdReturnBackend(config)
    if name == "qwen-agent-msd":
        from .backends.agent_msd import AgentMsdBackend
        return AgentMsdBackend(config)
    if name == "qwen-agent-eagle3":
        from .backends.agent_baselines import AgentEagle3Backend
        return AgentEagle3Backend(config)
    if name == "qwen-agent-pld":
        from .backends.agent_baselines import AgentPldBackend
        return AgentPldBackend(config)
    if name == "qwen3vl-eagle3":
        from .backends.qwen3vl_eagle3 import Qwen3VLEagle3Backend
        return Qwen3VLEagle3Backend(config)
    if name == "qwen3vl-eagle3-return":
        from .backends.qwen3vl_return import Qwen3VLReturnBackend
        return Qwen3VLReturnBackend(config)
    if name in {"qwen-msd", "qwen-msd-native"}:
        from .backends.msd import MsdBackend
        return MsdBackend(config)
    raise ValueError(f"unsupported backend: {name}")


def _failure_json(value, seen=None):
    """Represent invalid backend values explicitly while preserving valid tokens."""
    if value is None or type(value) in (str, bool):
        return value
    if type(value) is int:
        return value if value.bit_length() < 14000 else {
            "invalid_json_type": "int", "bit_length": value.bit_length()}
    if type(value) is float:
        return value if math.isfinite(value) else {"invalid_json_type": "float", "value": str(value)}
    if not isinstance(value, (list, dict)):
        return {"invalid_json_type": type(value).__name__}
    seen = set() if seen is None else seen
    if id(value) in seen:
        return {"invalid_json_type": "circular_reference"}
    seen.add(id(value))
    if isinstance(value, list):
        result = [_failure_json(item, seen) for item in value]
    elif all(isinstance(key, str) for key in value):
        result = {key: _failure_json(item, seen) for key, item in value.items()}
    else:
        result = {"invalid_json_type": "mapping_keys",
                  "items": [[_failure_json(key, seen), _failure_json(item, seen)]
                            for key, item in value.items()]}
    seen.remove(id(value))
    return result


def _failure(config, request, error, stage, response=None, cycles=None):
    record = dict(response) if isinstance(response, dict) else {}
    record.setdefault("request_id", request.get("request_id", "<invalid>"))
    record.setdefault("backend", config["backend"])
    record.setdefault("method", config["method"])
    record.setdefault("model", config["model_id"])
    record.setdefault("output_token_ids", [])
    record.setdefault("output_text", "")
    record.setdefault("timings", {})
    record.setdefault("metrics", {})
    record.update(status="error", stop_reason="error", request=deepcopy(request), error={
        "stage": stage, "type": type(error).__name__, "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    })
    return _failure_json({"response": record, "cycles": cycles if cycles is not None else []})


def execute_requests(requests, config, factory=build_backend):
    """Yield response/trace bundles; load once and retain failed outputs as evidence."""
    for field in ("backend", "method", "model_id"):
        if not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f"config.{field} must be a nonempty string")
    backend = None
    load_error = None
    for raw in requests:
        try:
            request = validate_request(raw)
        except ContractError as error:
            yield _failure(config, raw if isinstance(raw, dict) else {}, error, "request")
            continue
        if backend is None and load_error is None:
            try:
                backend = factory(config)
            except Exception as error:
                load_error = error
        if load_error is not None:
            yield _failure(config, request, load_error, "load")
            continue
        response, cycles = None, None
        stage = "generate"
        started = time.perf_counter()
        try:
            response, cycles = backend.generate(request)
            stage = "validate"
            for key, expected in (("backend", config["backend"]), ("method", config["method"]),
                                  ("model", config["model_id"])):
                if response.get(key) != expected:
                    raise ContractError(f"backend response {key} differs from worker config")
            response = deepcopy(response)
            response["request"] = request
            response["request_fingerprint"] = request_fingerprint(request)
            # Validate supplied metrics before filling any absent common metrics.
            response = validate_response(response, request=request, cycles=cycles)
            response["metrics"] = {**response["metrics"], **summarize_cycles(cycles)}
            response["timings"]["worker_seconds"] = time.perf_counter() - started
            record = {"response": response, "cycles": cycles}
        except Exception as error:
            response = getattr(error, "partial_response", response)
            cycles = getattr(error, "cycles", cycles)
            record = _failure(config, request, error, stage, response=response, cycles=cycles)
            timings = record["response"].get("timings")
            if isinstance(timings, dict):
                timings["worker_seconds"] = time.perf_counter() - started
        # Leave the exception scope and drop raw failure evidence before the
        # hook collects unreachable traceback/frame cycles holding device tensors.
        response, cycles = None, None
        release_idle_resources = getattr(backend, "release_idle_resources", None)
        if release_idle_resources is not None:
            cleanup_started = time.perf_counter()
            try:
                release_idle_resources()
            except Exception as error:
                cleanup_failure = _failure(config, request, error, "cleanup",
                                           response=record["response"], cycles=record["cycles"])
                if record["response"]["status"] == "error":
                    record["response"]["cleanup_error"] = cleanup_failure["response"]["error"]
                else:
                    record = cleanup_failure
            cleanup_seconds = time.perf_counter() - cleanup_started
            timings = record["response"].get("timings")
            if not isinstance(timings, dict):
                record["response"]["invalid_timings"] = timings
                timings = record["response"]["timings"] = {}
            timings["cleanup_seconds"] = cleanup_seconds
            timings["worker_seconds"] = time.perf_counter() - started
        yield record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--output", required=True, help="New JSONL path; existing files are refused")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    requests = [json.loads(line) for line in Path(args.requests).read_text(encoding="utf-8").split("\n")
                if line.strip()]
    if not requests:
        raise ValueError("requests file is empty")
    identifiers = [r["request_id"] for r in requests if isinstance(r, dict)
                   and isinstance(r.get("request_id"), str) and r["request_id"]]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate request_id in requests file")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with output.open("x", encoding="utf-8") as handle:
        for record in execute_requests(requests, config):
            handle.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
            handle.flush()
            response = record["response"]
            failures += response["status"] != "ok"
            token_ids = response["output_token_ids"]
            print(json.dumps({"request_id": response["request_id"], "status": response["status"],
                              "tokens": len(token_ids) if isinstance(token_ids, list) else None}), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)
