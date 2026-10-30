"""Shared input provenance, stopping and response construction for real backends."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

from .contracts import validate_response
from .metrics import summarize_cycles


class BackendFailure(RuntimeError):
    """A failed decode carrying already committed output and unmodified trace."""
    def __init__(self, error, partial_response, cycles):
        super().__init__(str(error))
        self.partial_response = partial_response
        self.cycles = cycles


def require_complete_weights(loading_info, label):
    """Reject Transformers' warning-only random initialization or ignored weights."""
    fields = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    if not isinstance(loading_info, dict) or any(key not in loading_info for key in fields):
        raise ValueError(f"{label}: incomplete checkpoint loading report")
    problems = {key: value for key, value in loading_info.items() if value}
    if problems:
        raise ValueError(f"{label}: incomplete checkpoint weights: {problems!r}")


def stop_prefix(tokens, remaining, eos_token_ids, repetition=None):
    """Commit tokens until EOS, the optional exact-loop rule, or the budget (in that priority)."""
    if remaining < 0:
        raise ValueError("remaining token budget cannot be negative")
    result = []
    for token in tokens[:remaining]:
        result.append(int(token))
        if int(token) in eos_token_ids:
            return result, "eos"
        if repetition is not None and repetition.push(token):
            return result, "repetition"
    return result, "length" if len(result) == remaining else None


def resolve_generation(generation, model_generation_config):
    result = deepcopy(generation)
    if result.get("eos_token_ids") is None:
        eos = getattr(model_generation_config, "eos_token_id", None)
        result["eos_token_ids"] = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
    result["eos_token_ids"] = sorted(set(result["eos_token_ids"]))
    result["suppress_tokens"] = sorted(set(result.get("suppress_tokens", [])) |
                                       set(getattr(model_generation_config, "suppress_tokens", None) or []))
    return result


def json_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def prepare_messages(messages):
    """Load frozen local images and hash their bytes, preserving all history and roles.

    Live URL retrieval belongs to the Agent tool layer, which must freeze observations
    before inference. Model workers never silently fetch changing network resources.
    """
    prepared = deepcopy(messages)
    provenance = []
    for message_index, message in enumerate(prepared):
        if isinstance(message["content"], str):
            message["content"] = [{"type": "text", "text": message["content"]}]
        for block_index, block in enumerate(message["content"]):
            if block["type"] == "text":
                continue
            value = block.get("path", block.get("image"))
            if block["type"] == "image_url":
                value = block["image_url"]
                value = value["url"] if isinstance(value, dict) else value
            parsed = urlparse(value)
            if parsed.scheme not in {"", "file"} or parsed.netloc:
                raise ValueError("image input must be a frozen local path; download it in the Agent tool first")
            path = Path(unquote(parsed.path)).resolve()
            data = path.read_bytes()
            from PIL import Image
            from io import BytesIO
            with Image.open(BytesIO(data)) as opened:
                image = opened.convert("RGB")
            provenance.append({
                "message_index": message_index, "block_index": block_index,
                "path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                "width": image.width, "height": image.height,
            })
            message["content"][block_index] = {"type": "image", "image": image}
    return prepared, provenance


def make_response(config, request, tokens, text, stop_reason, cycles, timings, metadata):
    response = {
        "request_id": request["request_id"], "backend": config["backend"],
        "method": config["method"], "model": config["model_id"],
        "output_token_ids": list(tokens), "output_text": text,
        "stop_reason": stop_reason, "status": "ok",
        "timings": timings, "metrics": summarize_cycles(cycles), "metadata": metadata,
    }
    return validate_response(response, request=request, cycles=cycles)
