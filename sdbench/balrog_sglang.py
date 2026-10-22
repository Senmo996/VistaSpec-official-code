"""Local SGLang chat transport and lossless BALROG response accounting.

Request-level server statistics are kept separate from sdbench's cycle traces.
Unknown values stay null, and incomplete actions never erase decoding metrics.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


ACTION_INSTRUCTION = (
    "Think about the current observation and choose one valid action. "
    "End your final answer with exactly one action in the form "
    "<|ACTION|>YOUR_CHOSEN_ACTION<|END|>."
)


def build_chat_request(messages, model, *, seed=42, max_tokens=2048):
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 0 < max_tokens <= 2048:
        raise ValueError("max_tokens must be an integer in [1, 2048]")
    return {
        "model": model, "messages": copy.deepcopy(messages),
        "temperature": 0.0, "repetition_penalty": 1.08,
        "max_completion_tokens": max_tokens, "seed": seed,
        "stream": False, "n": 1,
        "chat_template_kwargs": {"enable_thinking": True},
        "return_meta_info": True,
    }


def image_block(path):
    data = Path(path).read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Expected the archived PNG observation")
    return {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}}


def parse_action(content, allowed_actions):
    if not isinstance(content, str):
        return None
    matches = re.findall(r"<\|ACTION\|>(.*?)<\|END\|>", content, flags=re.DOTALL)
    if len(matches) != 1:
        return None
    action = matches[0].strip()
    return action if action in allowed_actions else None


def _count(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid nonnegative integer {name}: {value!r}")
    return value


def normalize_response(raw, wall_seconds, allowed_actions):
    if not math.isfinite(wall_seconds) or wall_seconds < 0:
        raise ValueError("Invalid request duration")
    choice = (raw.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = raw.get("usage") or {}
    meta = choice.get("meta_info") or {}
    tokens = _count(usage.get("completion_tokens", meta.get("completion_tokens")), "completion_tokens")
    proposed = _count(meta.get("spec_num_proposed_drafts"), "spec_num_proposed_drafts")
    accepted = _count(meta.get("spec_num_correct_drafts"), "spec_num_correct_drafts")
    verify = _count(meta.get("spec_verify_ct"), "spec_verify_ct")
    if proposed is not None and accepted is not None and accepted > proposed:
        raise ValueError("Accepted draft count exceeds proposed count")
    content, reasoning = message.get("content"), message.get("reasoning_content")
    return {
        "status": "error" if raw.get("error") or not raw.get("choices") else "ok",
        "content": content, "reasoning": reasoning,
        "action": parse_action(content, allowed_actions),
        "finish_reason": choice.get("finish_reason", "error"),
        "prompt_tokens": _count(usage.get("prompt_tokens", meta.get("prompt_tokens")), "prompt_tokens"),
        "completion_tokens": tokens,
        "measurement_valid": tokens is not None,
        "request_wall_seconds": wall_seconds,
        "request_tokens_per_second": tokens / wall_seconds if tokens is not None and wall_seconds > 0 else None,
        "retry": False,
        "speculative": {
            "accepted_drafts": accepted, "proposed_drafts": proposed,
            "verify_count": verify,
            "acceptance_rate_from_counts": accepted / proposed if accepted is not None and proposed else None,
            "native_acceptance_rate": meta.get("spec_accept_rate"),
            "native_acceptance_length": meta.get("spec_accept_length"),
            "scope": "SGLang request statistics; native acceptance length may include bonus; not sdbench cycle trace",
        },
        "raw_response": copy.deepcopy(raw),
    }


def request_once(base_url, payload, allowed_actions):
    """One local HTTP request, no timeout/retry loop; caller owns run budget."""
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("SGLang must be a local HTTP server")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=None) as response:
            raw = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            raw = {"error": {"message": text}}
        raw["http_status"] = exc.code
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        raw = {"error": {"type": type(exc).__name__, "message": str(exc)}}
    elapsed = time.perf_counter() - started
    try:
        return normalize_response(raw, elapsed, allowed_actions)
    except (ValueError, TypeError, AttributeError, IndexError) as exc:
        return {
            "status": "error", "finish_reason": "invalid_metrics",
            "raw_response": raw, "error": str(exc), "action": None,
            "completion_tokens": None, "measurement_valid": False,
            "request_wall_seconds": elapsed, "retry": False,
        }


def play_episode(env, infer, output_dir, model, instructions, *, seed=42, max_steps=8):
    """Bounded engineering smoke, using BALROG's unchanged Crafter wrapper.

    Repeated game actions must execute: repeated movement changes state. This
    intentionally has no InterLV query-reuse policy. All history is retained.
    """
    if isinstance(max_steps, bool) or not 1 <= max_steps <= 8:
        raise ValueError("Engineering smoke permits 1 through 8 model requests")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images = output_dir / "images"
    images.mkdir(exist_ok=False)
    (images / "README.md").write_text("# Crafter observations\n\nPNG images in observation order; the final image is retained even without a subsequent request.\n")
    messages = [{"role": "system", "content": instructions + "\n\n" + ACTION_INSTRUCTION}]
    allowed = list(env.language_action_space)
    rows = []
    state_changes = 0
    env_steps = 0
    termination = "smoke_step_budget"
    started = time.perf_counter()
    observation = env.reset()
    previous_image_digest = None
    feedback = ""

    def archive_observation(obs, index):
        path = images / f"observation-{index:03d}.png"
        obs["image"].save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return path, digest

    def summary():
        tokens = [row.get("completion_tokens") for row in rows]
        return {
            "seed": seed, "model_requests": len(rows), "environment_steps": env_steps,
            "state_changes_observed": state_changes, "termination": termination,
            "completion_tokens": sum(t for t in tokens if t is not None),
            "unknown_token_responses": sum(t is None for t in tokens),
            "measured_responses": sum(bool(row.get("measurement_valid")) for row in rows),
            "request_wall_seconds": sum(row.get("request_wall_seconds", 0) for row in rows),
            "episode_wall_seconds": time.perf_counter() - started,
            "environment_stats": env.get_stats(),
            "scope": "All observed responses including invalid actions and length stops; smoke only",
        }

    with (output_dir / "requests.jsonl").open("x") as requests_file, \
         (output_dir / "responses.jsonl").open("x") as responses_file, \
         (output_dir / "events.jsonl").open("x") as events_file:
        for turn in range(max_steps):
            image_path, digest = archive_observation(observation, turn)
            if previous_image_digest is not None and digest != previous_image_digest:
                state_changes += 1
            previous_image_digest = digest
            text_parts = list(observation.get("text", {}).values())
            if feedback:
                text_parts.append(feedback)
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Current observation:\n" + "\n\n".join(text_parts)},
                image_block(image_path)]})
            payload = build_chat_request(messages, model, seed=seed)
            request_record = {"turn": turn, "image_path": str(image_path), "image_sha256": digest, "payload": payload}
            requests_file.write(json.dumps(request_record, allow_nan=False) + "\n")
            requests_file.flush()
            record = infer(payload, allowed)
            record["turn"] = turn
            rows.append(record)
            responses_file.write(json.dumps(record, allow_nan=False) + "\n")
            responses_file.flush()
            (output_dir / f"assistant-{turn:03d}.txt").write_text(
                "REASONING\n" + (record.get("reasoning") or "") +
                "\n\nCONTENT\n" + (record.get("content") or ""))
            print(json.dumps({"turn": turn, "tokens": record.get("completion_tokens"),
                              "finish_reason": record.get("finish_reason"), "action": record.get("action")}), flush=True)
            if record.get("finish_reason") == "length":
                termination = "output_token_limit"
            elif record.get("status") == "error":
                termination = "model_or_transport_error"
            else:
                messages.append({"role": "assistant", "content": record.get("content") or "",
                                 "reasoning_content": record.get("reasoning") or ""})
                if record.get("action") is None:
                    feedback = "Your previous answer had no single valid action. " + ACTION_INSTRUCTION
                else:
                    action = record["action"]
                    step_start = time.perf_counter()
                    observation, reward, done, info = env.step(action)
                    env_steps += 1
                    event = {"turn": turn, "action": action, "reward": float(reward), "done": bool(done),
                             "environment_seconds": time.perf_counter() - step_start,
                             "player_pos": [int(v) for v in info.get("player_pos", [])]}
                    events_file.write(json.dumps(event, allow_nan=False) + "\n")
                    events_file.flush()
                    feedback = ""
                    if done:
                        termination = "environment_done"
            (output_dir / "episode-summary.json").write_text(json.dumps(summary(), indent=2, allow_nan=False) + "\n")
            if termination != "smoke_step_budget":
                break
        if env_steps:
            _, final_digest = archive_observation(observation, len(rows))
            if final_digest != previous_image_digest:
                state_changes += 1
        result = summary()
        (output_dir / "episode-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
