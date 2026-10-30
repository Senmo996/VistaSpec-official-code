"""Validated JSON dictionaries shared by model workers and CPU tooling.

Validation returns a deep copy with explicit defaults; it never edits model output.
Token IDs include EOS when emitted. Backend/model/method belong to worker config.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Mapping

from .repetition import normalize_rule, repetition_stop_index


class ContractError(ValueError):
    """An interchange object violates the shared protocol."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _object(value: Any, name: str) -> dict:
    _check(isinstance(value, Mapping), f"{name} must be an object")
    result = copy.deepcopy(dict(value))
    _json_value(result, name)
    return result


def _json_value(value: Any, name: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        _check(math.isfinite(value), f"{name} must not contain NaN or infinity")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _json_value(item, f"{name}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _check(isinstance(key, str), f"{name} keys must be strings")
            _json_value(item, f"{name}.{key}")
        return
    raise ContractError(f"{name} must contain only JSON values")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/number or missing/null coercions."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    _check(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def _string(value: Any, name: str, *, nonempty: bool = True) -> str:
    _check(isinstance(value, str) and (bool(value.strip()) or not nonempty),
           f"{name} must be {'a nonempty' if nonempty else 'a'} string")
    return value


def _tokens(value: Any, name: str) -> list[int]:
    _check(isinstance(value, list), f"{name} must be a token ID list")
    for index, token in enumerate(value):
        _integer(token, f"{name}[{index}]")
    return value


def _seconds(value: Any, name: str) -> float | int | None:
    if value is None:
        return None
    message = f"{name} must be finite nonnegative seconds or null"
    _check(type(value) in (float, int) and value >= 0, message)
    try:
        _check(math.isfinite(value), message)
    except OverflowError as error:
        raise ContractError(message) from error
    return value


def _generation(value: Any) -> dict:
    result = _object(value, "generation")
    allowed = {"max_new_tokens", "temperature", "eos_token_ids", "suppress_tokens",
               "repetition_penalty", "repetition_stop"}
    _check(not set(result) - allowed,
           f"unsupported generation options: {sorted(set(result) - allowed)}")
    _integer(result.get("max_new_tokens"), "generation.max_new_tokens")
    temperature = result.setdefault("temperature", 0.0)
    _check(type(temperature) in (float, int) and temperature == 0,
           "generation.temperature must be 0.0")
    result["temperature"] = 0.0
    penalty = result.setdefault("repetition_penalty", 1.0)
    _check(type(penalty) in (float, int) and penalty >= 1,
           "generation.repetition_penalty must be finite and at least 1.0")
    _seconds(penalty, "generation.repetition_penalty")
    result["repetition_penalty"] = float(penalty)
    # Absent or null means disabled; dropping null keeps old request fingerprints unchanged.
    if result.get("repetition_stop") is None:
        result.pop("repetition_stop", None)
    else:
        try:
            result["repetition_stop"] = normalize_rule(result["repetition_stop"])
        except ValueError as error:
            raise ContractError(str(error)) from error
    # null means the backend/model default; [] explicitly disables EOS stopping.
    eos = result.setdefault("eos_token_ids", None)
    if eos is not None:
        result["eos_token_ids"] = sorted(set(_tokens(eos, "generation.eos_token_ids")))
    result["suppress_tokens"] = sorted(set(_tokens(
        result.setdefault("suppress_tokens", []), "generation.suppress_tokens")))
    return result


def validate_request(request: Mapping[str, Any]) -> dict:
    """Validate a greedy generation request and return its normalized JSON copy."""
    result = _object(request, "request")
    _check(not {"backend", "model", "method"} & set(result),
           "backend, model, and method belong to worker config, not request")
    for name in ("request_id", "benchmark", "task_id"):
        _string(result.get(name), name)
    turn = result.get("turn_id")
    if isinstance(turn, str):
        _string(turn, "turn_id")
    else:
        _integer(turn, "turn_id")
    messages = result.get("messages")
    _check(isinstance(messages, list) and bool(messages), "messages must be a nonempty list")
    for index, message in enumerate(messages):
        message = _object(message, f"messages[{index}]")
        _string(message.get("role"), f"messages[{index}].role")
        _check(message.get("role") in {"system", "user", "assistant", "tool"},
               f"messages[{index}].role is unsupported")
        content = message.get("content")
        if isinstance(content, str):
            continue
        _check(isinstance(content, list) and bool(content),
               f"messages[{index}].content must be text or nonempty blocks")
        for block in content:
            block = _object(block, "content block")
            kind = block.get("type")
            if kind == "text":
                _string(block.get("text"), "content.text", nonempty=False)
            elif kind == "image":
                _string(block.get("path", block.get("image")), "content.image.path")
            elif kind == "image_url":
                image = block.get("image_url")
                _string(image.get("url") if isinstance(image, dict) else image, "content.image_url")
            else:
                raise ContractError(f"unsupported content block type: {kind!r}")
    result["generation"] = _generation(result.get("generation"))
    return result


def request_fingerprint(request: Mapping[str, Any]) -> str:
    """SHA-256 of normalized request JSON (paths are not opened or content-hashed)."""
    encoded = json.dumps(validate_request(request), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_cycle(cycle: Mapping[str, Any]) -> dict:
    """Validate verified and committed prefixes, allowing root/EOS/budget clipping.

    accepted_token_ids is the entire verified accepted prefix on the selected path.
    A root is already target-selected. Correction/bonus may be verified but clipped.
    Tree proposal_count counts all verified non-root nodes, not just the chosen path.
    """
    result = _object(cycle, "cycle")
    _integer(result.get("cycle_index"), "cycle_index")
    proposed = _tokens(result.get("proposed_token_ids"), "proposed_token_ids")
    accepted = _tokens(result.get("accepted_token_ids"), "accepted_token_ids")
    committed = _tokens(result.get("committed_token_ids"), "committed_token_ids")
    count = _integer(result.get("proposal_count"), "proposal_count")
    kind = result.setdefault("proposal_kind", "linear")
    _string(kind, "proposal_kind")
    _check(kind in {"linear", "block", "tree"}, "proposal_kind must be linear, block, or tree")
    _check(count >= len(proposed) if kind == "tree" else count == len(proposed),
           "proposal_count must count all tree nodes or equal the linear/block path length")
    _check(len(accepted) <= len(proposed) and accepted == proposed[:len(accepted)],
           "accepted_token_ids must be a continuous prefix of proposed_token_ids")
    root = result.setdefault("root_token_id", None)
    correction = result.setdefault("correction_token_id", None)
    bonus = result.setdefault("bonus_token_id", None)
    for name in ("root_token_id", "correction_token_id", "bonus_token_id"):
        if result[name] is not None:
            _integer(result[name], name)
    _check(correction is None or bonus is None, "correction and bonus are mutually exclusive")
    if bonus is not None:
        _check(bool(proposed) and len(accepted) == len(proposed),
               "bonus requires a nonempty fully accepted proposal path")
    if correction is not None and proposed:
        _check(len(accepted) < len(proposed), "correction requires a rejected proposal")
        _check(correction != proposed[len(accepted)],
               "greedy correction cannot equal the first rejected proposal")
    candidate = ([] if root is None else [root]) + accepted
    extra = correction if correction is not None else bonus
    if extra is not None:
        candidate.append(extra)
    _check(len(committed) <= len(candidate) and committed == candidate[:len(committed)],
           "committed_token_ids must prefix root + accepted + correction/bonus")
    committed_accepted = min(len(accepted), max(0, len(committed) - int(root is not None)))
    for name, expected in (("accepted_verified", len(accepted)),
                           ("accepted_committed", committed_accepted)):
        actual = result.setdefault(name, expected)
        _integer(actual, name)
        _check(actual == expected, f"{name} disagrees with token arrays")
    for name in ("draft_seconds", "verify_seconds", "total_seconds"):
        _seconds(result.setdefault(name, None), name)
    if "tree_token_ids" in result:
        _tokens(result["tree_token_ids"], "tree_token_ids")
    if "retrieve_indices" in result:
        rows = result["retrieve_indices"]
        _check(isinstance(rows, list), "retrieve_indices must be a list of index rows")
        for row in rows:
            _check(isinstance(row, list), "retrieve_indices must contain index rows")
            for index in row:
                _integer(index, "retrieve_indices entry", minimum=-1)
    return result


def validate_response(response: Mapping[str, Any], request: Mapping[str, Any] | None = None,
                      cycles: list[Mapping[str, Any]] | None = None) -> dict:
    """Validate success/failure, output boundaries, and optional trace-derived metrics."""
    result = _object(response, "response")
    for name in ("request_id", "backend", "model", "method"):
        _string(result.get(name), name)
    tokens = _tokens(result.get("output_token_ids"), "output_token_ids")
    _string(result.get("output_text"), "output_text", nonempty=False)
    _string(result.get("status"), "status")
    _string(result.get("stop_reason"), "stop_reason")
    _check(result.get("status") in {"ok", "error"}, "status must be ok or error")
    _check(result.get("stop_reason") in {"eos", "length", "repetition", "error"},
           "stop_reason must be eos, length, repetition, or error")
    error = result.get("error")
    if result["status"] == "error":
        _check(result["stop_reason"] == "error", "error status requires error stop_reason")
        _string(error.get("message") if isinstance(error, dict) else error, "error")
    else:
        _check(result["stop_reason"] != "error" and error in (None, ""),
               "successful responses must not contain an error")
    timings = _object(result.get("timings"), "timings")
    for name, value in timings.items():
        _seconds(value, f"timings.{name}")
    result["timings"] = timings
    result["metrics"] = _object(result.get("metrics"), "metrics")
    for name in ("cycle_count", "verification_cycle_count", "proposal_count",
                 "proposed_path_token_count", "accepted_verified", "accepted_committed",
                 "committed_token_count", "tree_proposal_count"):
        if name in result["metrics"]:
            _integer(result["metrics"][name], f"metrics.{name}")
    if "timing_observations" in result["metrics"]:
        observations = _object(result["metrics"]["timing_observations"], "metrics.timing_observations")
        for name, count in observations.items():
            _integer(count, f"metrics.timing_observations.{name}")
    generation = None
    if request is None:
        request = result.get("request")
    if request is not None:
        normalized = validate_request(request)
        if "request" in result:
            _check(_json_equal(validate_request(result["request"]), normalized),
                   "embedded request differs from explicit request")
        _check(result["request_id"] == normalized["request_id"], "response request_id differs")
        generation = normalized["generation"]
        if "generation" in result:
            _check(_json_equal(_generation(result["generation"]), generation), "response generation differs")
        if "request_fingerprint" in result:
            _check(result["request_fingerprint"] == request_fingerprint(normalized),
                   "response request_fingerprint differs")
        _check(len(tokens) <= generation["max_new_tokens"], "output exceeds max_new_tokens")
        if result["status"] == "ok":
            _check(not set(tokens) & set(generation["suppress_tokens"]),
                   "successful output contains a suppressed token")
            eos_ids = generation["eos_token_ids"]
            eos_positions = [] if eos_ids is None else [
                index for index, token in enumerate(tokens) if token in eos_ids]
            _check(not eos_positions or eos_positions == [len(tokens) - 1],
                   "output contains tokens after EOS")
            rule = generation.get("repetition_stop")
            if result["stop_reason"] == "eos":
                _check(bool(tokens) and (eos_ids is None or bool(eos_positions)),
                       "eos stop_reason requires a terminal EOS token")
                _check(rule is None or repetition_stop_index(tokens[:-1], rule) is None,
                       "output continued past a repetition stop")
            elif result["stop_reason"] == "repetition":
                _check(rule is not None, "repetition stop_reason requires generation.repetition_stop")
                _check(not eos_positions, "EOS termination cannot be labeled repetition")
                _check(bool(tokens) and repetition_stop_index(tokens, rule) == len(tokens) - 1,
                       "repetition stop must end at the first token where the rule fires")
            else:
                _check(not eos_positions, "EOS termination cannot be labeled length")
                _check(len(tokens) == generation["max_new_tokens"],
                       "length stop_reason requires exactly max_new_tokens")
                _check(rule is None or repetition_stop_index(tokens, rule) is None,
                       "output continued past a repetition stop")
    if cycles is not None:
        from .metrics import summarize_cycles
        validated = [validate_cycle(cycle) for cycle in cycles]
        _check([token for cycle in validated for token in cycle["committed_token_ids"]] == tokens,
               "trace committed tokens differ from output_token_ids")
        summary = summarize_cycles(validated)
        committed_so_far = 0
        for index, cycle in enumerate(validated):
            committed_count = len(cycle["committed_token_ids"])
            committed_so_far += committed_count
            required_count = len(cycle["accepted_token_ids"]) + int(cycle["root_token_id"] is not None)
            final_cycle = index == len(validated) - 1
            interrupted = final_cycle and result["status"] == "error"
            budget_end = (final_cycle and generation is not None
                          and committed_so_far == generation["max_new_tokens"])
            # With model-default EOS, only the declared final EOS cycle is known.
            # Earlier cycles cannot borrow that claim to drop an accepted prefix.
            eos_end = (final_cycle and result["status"] == "ok"
                       and result["stop_reason"] in ("eos", "repetition") and committed_count > 0)
            _check(committed_count >= required_count or interrupted or budget_end or eos_end,
                   f"cycle {index} drops root/accepted tokens before termination")
        if result["status"] == "ok":
            next_committed_token = None
            for cycle in reversed(validated):
                committed = cycle["committed_token_ids"]
                prefix_count = (len(cycle["accepted_token_ids"])
                                + int(cycle["root_token_id"] is not None))
                tail = (cycle["correction_token_id"] if cycle["correction_token_id"] is not None
                        else cycle["bonus_token_id"])
                if tail is not None and len(committed) <= prefix_count and next_committed_token is not None:
                    _check(tail == next_committed_token,
                           f"cycle {cycle['cycle_index']} deferred tail differs from next committed token")
                if committed:
                    next_committed_token = committed[0]
        for name, value in result["metrics"].items():
            if name in summary:
                _check(_json_equal(value, summary[name]), f"metric {name} differs from trace")
    return result
