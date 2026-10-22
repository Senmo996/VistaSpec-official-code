"""Bounded real Agent interaction; frozen requests are separate replay evidence."""
from copy import deepcopy
from itertools import count
import json
import math
from pathlib import Path
import re
import time

from .contracts import validate_request
from .client import WorkerResponseError


EMPTY_THOUGHT_PREFIX = "<|channel>thought\n<channel|>"
THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_CLOSE = "<channel|>"
MAX_AGENT_OUTPUT_TOKENS = 32768
AGENT_CONTEXT_TOKENS = 65536
NATIVE_TOOL_ARGUMENTS = {"bash": "command", "finish": "answer", "local_text_search": "query",
                         "local_text_to_image_search": "query", "local_image_search": "image"}


def _parse_native_tool(text):
    """Decode one bounded Gemma call without evaluating or rewriting its string."""
    if text.endswith("<|tool_response>"):
        text = text[:-len("<|tool_response>")].rstrip()
    if (text.count("<|tool_call>") != 1 or text.count("<tool_call|>") != 1
            or "<|tool_response>" in text):
        raise ValueError("return exactly one complete native tool call")
    call = re.fullmatch(r"<\|tool_call>call:(?:action:)?([a-z_]+)(\{.*\})<tool_call\|>",
                        text, flags=re.DOTALL)
    if call is None or call[1] not in NATIVE_TOOL_ARGUMENTS:
        raise ValueError("unsupported or malformed native tool call")
    name, arguments = call.groups()
    key = NATIVE_TOOL_ARGUMENTS[name]
    delimiter = '<|"|>'
    if delimiter in arguments:
        if arguments.count(delimiter) != 2:
            raise ValueError("native string argument has ambiguous delimiters")
        argument = re.fullmatch(r'\{\s*(?:"([a-z_]+)"|([a-z_]+))\s*:\s*<\|"\|>(.*?)<\|"\|>\s*\}',
                                arguments, flags=re.DOTALL)
        if argument is None or (argument[1] or argument[2]) != key:
            raise ValueError(f"native {name} requires exactly one {key} string")
        value = argument[3]
    else:
        # Gemma also renders ordinary JSON strings with an unquoted key.
        # Quote only that identifier; json.loads still validates the complete
        # object and decodes the string, including any escapes, exactly once.
        unquoted = re.fullmatch(r"\{\s*([a-z_]+)\s*:(.*)\}", arguments, flags=re.DOTALL)
        if unquoted is not None:
            arguments = "{" + json.dumps(unquoted[1]) + ":" + unquoted[2] + "}"
        # Preserve JSON pairs so duplicate keys cannot silently overwrite one
        # another; the enclosing call grammar already requires an object.
        pairs = json.loads(arguments, object_pairs_hook=list)
        if len(pairs) != 1 or pairs[0][0] != key or not isinstance(pairs[0][1], str):
            raise ValueError(f"native {name} requires exactly one {key} string")
        value = pairs[0][1]
    return {"action": name, key: value}


def parse_action(text, *, allow_thinking=False, allow_native_tools=False):
    """Parse one action; wrapper handling never changes the stored assistant text."""
    if type(allow_thinking) is not bool:
        raise ValueError("allow_thinking must be a boolean")
    if type(allow_native_tools) is not bool:
        raise ValueError("allow_native_tools must be a boolean")
    text = text.strip()
    if allow_thinking:
        thought_count = nonempty_thoughts = 0
        while text.startswith(THOUGHT_OPEN):
            thought_count += 1
            if thought_count > (2 if allow_native_tools else 1):
                raise ValueError("too many thinking channels before the final action")
            thought, separator, final = text[len(THOUGHT_OPEN):].partition(THOUGHT_CLOSE)
            if not separator:
                raise ValueError("thinking channel must close before the final action")
            if "<|channel>" in thought:
                raise ValueError("nested thinking channels are not allowed")
            nonempty_thoughts += bool(thought)
            if nonempty_thoughts > 1:
                raise ValueError("only one nonempty thinking channel is allowed")
            text = final.strip()
        if "<|channel>" in text or THOUGHT_CLOSE in text:
            raise ValueError("thinking channels must be complete and consecutive before the final action")
    elif text.startswith(EMPTY_THOUGHT_PREFIX):
        # Accept only this exact empty channel. Never search past nonempty
        # thinking or unrelated prose to extract an embedded JSON object.
        text = text[len(EMPTY_THOUGHT_PREFIX):]
    if allow_native_tools and text.startswith("<|tool_call>"):
        value = _parse_native_tool(text)
    else:
        if text.startswith("```json\n") and text.endswith("\n```"):
            text = text[8:-4]
        value = json.loads(text)
    # json.loads accepts nonstandard NaN/Infinity and overflowed exponents.
    # Validate before any tool side effect or event serialization.
    json.dumps(value, allow_nan=False)
    if not isinstance(value, dict) or not isinstance(value.get("action"), str):
        raise ValueError("return one JSON object with an action string")
    if value["action"] == "finish":
        if not isinstance(value.get("answer"), str) or not value["answer"].strip():
            raise ValueError("finish requires a nonempty answer")
    return value


def run_agent(client, initial_request, execute_tool, tool_instructions, *,
              directory, max_turns, max_seconds, allow_thinking=False, allow_native_tools=False,
              native_tool_protocol=False, tool_schema_provider=None, request_prefix=None,
              stop_on_length=False):
    """Drive actual tools and retain the exact requests for later frozen replay.

    The caller loads/warms the worker first, archives run.json, and owns its
    process status. execute_tool(action, timeout) must enforce the supplied
    wall-time limit (None means no trajectory deadline) and return a JSON dict
    with text/image ``content``.
    Worker outputs remain in the client's original JSONL, addressed by request ID.
    """
    if request_prefix is not None and (not isinstance(request_prefix, str)
            or not request_prefix.strip() or any(ord(c) < 32 for c in request_prefix)):
        raise ValueError('request_prefix must be a nonempty single-line string')
    if type(allow_thinking) is not bool:
        raise ValueError("allow_thinking must be a boolean")
    if type(allow_native_tools) is not bool:
        raise ValueError("allow_native_tools must be a boolean")
    if type(native_tool_protocol) is not bool:
        raise ValueError("native_tool_protocol must be a boolean")
    if native_tool_protocol:
        if not allow_thinking:
            raise ValueError("native_tool_protocol requires allow_thinking")
        if not allow_native_tools:
            raise ValueError("native_tool_protocol requires allow_native_tools")
        if not callable(tool_schema_provider):
            raise ValueError("native_tool_protocol requires a callable tool_schema_provider")
        from .gemma_agent import assistant_message, validate_tool_schemas
    if max_turns is not None and (type(max_turns) is not int or not 1 <= max_turns <= 30):
        raise ValueError("engineering Agent budget requires 1..30 turns or None")
    if max_seconds is not None and (type(max_seconds) not in (int, float)
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 3600):
        raise ValueError("engineering Agent budget requires at most 3600 seconds or None")
    if type(stop_on_length) is not bool:
        raise ValueError("stop_on_length must be a boolean")
    initial = validate_request(initial_request)
    identity = request_prefix if request_prefix is not None else f"{initial['benchmark']}:{initial['task_id']}"
    if initial["generation"]["max_new_tokens"] > MAX_AGENT_OUTPUT_TOKENS:
        raise ValueError(f"engineering Agent output budget is at most {MAX_AGENT_OUTPUT_TOKENS} tokens per turn")
    if not isinstance(tool_instructions, str) or not tool_instructions.strip():
        raise ValueError("tool instructions must be nonempty")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    history = [{"role": "system", "content": tool_instructions}] + deepcopy(initial["messages"])
    summary = {"mode": "real_agent", "termination": "turn_limit", "allow_thinking": allow_thinking,
               "allow_native_tools": allow_native_tools,
               "model_attempts": 0, "model_turns": 0, "tool_calls": 0,
               "tool_errors": 0, "parse_errors": 0, "observation_followup_turns": 0,
               "generated_tokens": 0, "answer": None}
    if native_tool_protocol:
        summary["native_tool_protocol"] = True
    original_timeout = client.request_timeout
    worker_times, tool_times = [], []
    have_tool_observation = False
    started = time.monotonic()
    deadline = None if max_seconds is None else started + max_seconds
    # Exclusive creation protects existing trajectory evidence.
    with (directory / "requests.jsonl").open("x", encoding="utf-8") as request_file, \
            (directory / "events.jsonl").open("x", encoding="utf-8") as event_file:
        def write(handle, record):
            handle.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
            handle.flush()
        try:
            for turn in count():
                if max_turns is not None and turn >= max_turns:
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    summary["termination"] = "deadline"
                    break
                native_fields = ({"tools": validate_tool_schemas(tool_schema_provider())}
                                 if native_tool_protocol else {})
                request = validate_request({
                    **initial, "request_id": f"{identity}:agent:{turn}",
                    "turn_id": turn, "messages": history, **native_fields,
                })
                write(request_file, request)
                summary["model_attempts"] += 1
                limits = [value for value in (original_timeout, remaining) if value is not None]
                client.request_timeout = min(limits) if limits else None
                try:
                    bundle = client.send(request)
                except Exception as error:
                    termination = ("deadline" if deadline is not None
                                   and time.monotonic() >= deadline else "model_error")
                    summary.update(termination=termination, error_type=type(error).__name__,
                                   error=str(error))
                    evidence = getattr(error, "record", None)
                    if isinstance(evidence, dict) and isinstance(evidence.get("response"), dict):
                        failed_response = evidence["response"]
                        summary["worker_error"] = failed_response.get("error")
                        if isinstance(error, WorkerResponseError) and not getattr(error, "validation_error", None):
                            summary["generated_tokens"] += len(failed_response.get("output_token_ids", []))
                            worker_times.append(failed_response.get("timings", {}).get("worker_seconds"))
                    if getattr(error, "validation_error", None):
                        summary["worker_validation_error"] = error.validation_error
                    write(event_file, {"kind": "model_error", "request_id": request["request_id"],
                                       "error_type": type(error).__name__, "error": str(error),
                                       "evidence": "Original worker output JSONL, if received"})
                    break
                response = bundle["response"]
                write(event_file, {"kind": "model", "request_id": request["request_id"],
                                   "worker_output_request_id": request["request_id"],
                                   "worker_session": bundle.get("worker_session")})
                summary["model_turns"] += 1
                summary["generated_tokens"] += len(response["output_token_ids"])
                worker_times.append(response["timings"].get("worker_seconds"))
                if have_tool_observation:
                    summary["observation_followup_turns"] += 1
                    have_tool_observation = False
                history.append({"role": "assistant", "content": response["output_text"]})
                if stop_on_length and response.get("stop_reason") == "length":
                    summary["termination"] = "output_token_limit"
                    write(event_file, {"kind": "output_token_limit", "request_id": request["request_id"],
                                       "generated_tokens": len(response["output_token_ids"]),
                                       "max_new_tokens": request["generation"]["max_new_tokens"]})
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    summary["termination"] = "deadline"
                    break
                try:
                    if native_tool_protocol:
                        prefix = response.get("metadata", {}).get("comparison", {}).get(
                            "assistant_generation_prefix")
                        if prefix not in ("", THOUGHT_OPEN):
                            raise ValueError("native response requires a verified assistant_generation_prefix")
                        structured, action = assistant_message(response["output_text"],
                            request["request_id"] + ":call", thought_open=prefix == THOUGHT_OPEN)
                        if action["action"] not in {tool["function"]["name"] for tool in request["tools"]}:
                            raise ValueError("native action is not in the currently available tools")
                        history[-1] = structured
                    else:
                        action = parse_action(response["output_text"], allow_thinking=allow_thinking,
                                              allow_native_tools=allow_native_tools)
                except (ValueError, TypeError, RecursionError) as error:
                    summary["parse_errors"] += 1
                    feedback = f"Invalid action: {error}. Return exactly one JSON action object."
                    if native_tool_protocol:
                        feedback = (f"Invalid action: {error}. Return exactly one complete native tool call"
                                    " using an available tool and its required string argument."
                                    " Close any thinking channel before the call.")
                    elif allow_thinking:
                        feedback += (" Native thinking is allowed only in one complete thought channel;"
                                     " close it before the final JSON action.")
                    history.append({"role": "user" if native_tool_protocol else "tool",
                                    "name": "protocol", "content": feedback})
                    write(event_file, {"kind": "parse_error", "request_id": request["request_id"],
                                       "observation": feedback})
                    continue
                if action["action"] == "finish":
                    summary.update(termination="finished", answer=action["answer"])
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    summary["termination"] = "deadline"
                    break
                tool_started = time.monotonic()
                summary["tool_calls"] += 1
                try:
                    observation = execute_tool(action, remaining)
                    if not isinstance(observation, dict) or "content" not in observation:
                        raise ValueError("tool must return a JSON object with content")
                    json.dumps(observation, allow_nan=False)
                    validate_request({**request, "messages": [
                        {"role": "tool", "content": observation["content"]}]})
                except Exception as error:
                    observation = {"content": f"Tool error: {type(error).__name__}: {error}",
                                   "error_type": type(error).__name__, "exit_code": None}
                except BaseException:
                    tool_times.append(time.monotonic() - tool_started)
                    raise
                elapsed = time.monotonic() - tool_started
                tool_times.append(elapsed)
                summary["tool_errors"] += bool(observation.get("error_type")
                                              or observation.get("exit_code", 0) not in (0, None))
                write(event_file, {"kind": "tool", "request_id": request["request_id"],
                                   "action": action, "observation": observation,
                                   "tool_wall_seconds": elapsed})
                if observation.get('terminal_reason') in ('asset_dependency_excluded', 'tool_execution_failed'):
                    summary['termination'] = observation['terminal_reason']
                    break
                observation_message = {"role": "tool", "name": action["action"],
                                       "content": observation["content"]}
                if native_tool_protocol:
                    observation_message["tool_call_id"] = history[-1]["tool_calls"][0]["id"]
                history.append(observation_message)
                have_tool_observation = True
                if deadline is not None and time.monotonic() >= deadline:
                    summary["termination"] = "deadline"
                    break
        except BaseException as error:
            # The controller also retains view-level measurements on interruption;
            # preserve Agent/tool counters and elapsed time across this boundary.
            error.agent_summary = summary
            raise
        finally:
            client.request_timeout = original_timeout
            summary.update(
                task_wall_seconds=time.monotonic() - started,
                model_worker_seconds=math.fsum(worker_times) if worker_times and all(
                    value is not None for value in worker_times) else None,
                tool_wall_seconds=math.fsum(tool_times),
                requests="requests.jsonl", events="events.jsonl",
                timing_scope="Task wall time after worker warmup; tool wall and worker compute separately",
                quality_evaluated=False,
            )
    return summary
