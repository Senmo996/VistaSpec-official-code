"""Visible-explanation BALROG episodes for the Qwen/MSD transfer experiment.

No model/framework imports: run the controller in the existing game environment
and supply an isolated inference worker. Requests are frozen before generation.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from .balrog_games import open_game
from .client import WorkerResponseError
from .contracts import validate_request
from .multimodal_stage2 import OUTPUT_INSTRUCTION, make_observation, parse_plain_action, parse_visible_answer, final_line_reminder


GAMES = ("babyai-goto", "babyai-pickup", "babyai-open", "baba-goto", "baba-make-win")


def observation_signature(observation):
    image = observation["image"].convert("RGB")
    value = {"pixels": hashlib.sha256(image.tobytes()).hexdigest(), "size": image.size,
             "text": observation.get("text", {}), "mission": observation.get("mission")}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run_episode(*, sample, infer, output_dir, run_tag, run_type, method,
                max_turns, max_new_tokens, opener=open_game, progress=lambda **kw: None,
                repeat_final_lines=False, task_prompt_only=False, final_action_line=False):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    (out / "README.md").write_text(
        "# Episode\n\nFrozen [requests](requests.jsonl), [events](events.jsonl), "
        "[summary](summary.json), and [observations](images/README.md). "
        "Full output tokens and cycles live in the run's worker JSONL, keyed by request_id.\n")
    (out / "images/README.md").write_text("# Observations\n\nPNG observations in model-turn order, plus the terminal state when reached.\n")
    requests, records, events = [], [], []
    env, metadata, messages = None, {}, []
    success, termination, steps, invalid, feedback = False, "running", 0, 0, ""
    started = time.perf_counter()
    goal = None

    def save_summary():
        summary = dict(run_tag=run_tag, run_type=run_type, task_id=sample["task_id"],
            game=sample["game"], seed=sample["seed"], method=method, public_goal=goal,
            success=success, termination=termination, model_turns=len(requests),
            environment_steps=steps, invalid_outputs=invalid, events=len(events),
            wall_seconds=time.perf_counter() - started, metadata=metadata)
        tmp = out / "summary.pending.json"
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        tmp.replace(out / "summary.json")
        return summary

    try:
        env, obs, metadata = opener(sample["game"], seed=sample["seed"])
        goal = obs.get("mission") or "Reach the winning state using the visible rules and the environment instructions."
        instructions = metadata["instructions"]
        if not task_prompt_only:
            instructions += "\n\n" + OUTPUT_INSTRUCTION
        messages = [{"role": "system", "content": instructions}]
        with (out / "requests.jsonl").open("x") as request_file, (out / "events.jsonl").open("x") as event_file:
            for turn in range(max_turns):
                image = out / "images" / f"{turn:03d}.png"
                obs["image"].convert("RGB").save(image)
                text = "\n".join(str(v) for v in obs.get("text", {}).values() if v)
                if feedback:
                    text += "\nPrevious response format error: " + feedback + ". No action was executed."
                    if not task_prompt_only:
                        text += " " + OUTPUT_INSTRUCTION
                messages.append(make_observation(goal=goal, text=text, image_path=str(image.absolute()),
                                                 allowed_actions=metadata["actions"], task_prompt_only=task_prompt_only,
                                                 final_action_line=final_action_line))
                if repeat_final_lines and not task_prompt_only:
                    messages[-1]["content"][0]["text"] += final_line_reminder(metadata["actions"])
                request = validate_request(dict(request_id=f"{sample['task_id']}/turn-{turn:03d}",
                    benchmark="balrog-stage2", task_id=sample["task_id"], turn_id=turn,
                    messages=deepcopy(messages), generation={"max_new_tokens": max_new_tokens,
                    "temperature": 0.0, "repetition_penalty": 1.0}))
                requests.append(request)
                request_file.write(json.dumps(request, ensure_ascii=False) + "\n")
                request_file.flush()
                save_summary()
                progress(task=sample["task_id"], turn=turn, stage="generating")
                before = time.perf_counter()
                event = dict(request_id=request["request_id"], turn=turn,
                             observation_signature=observation_signature(obs), action=None)
                try:
                    record = infer(request)
                except WorkerResponseError as exc:
                    if "exceeds max_context_tokens" not in str(exc):
                        raise
                    termination = "context_limit"
                    event.update(error=str(exc), termination=termination)
                    events.append(event)
                    event_file.write(json.dumps(event) + "\n")
                    event_file.flush()
                    break
                records.append(record)
                response = record["response"]
                event.update(request_wall_seconds=time.perf_counter() - before,
                    stop_reason=response["stop_reason"], output_tokens=len(response["output_token_ids"]),
                    output_text=response["output_text"], input=response.get("metadata", {}).get("input"))
                messages.append({"role": "assistant", "content": response["output_text"]})
                feedback = ""
                if response["stop_reason"] != "eos":
                    termination = "token_limit" if response["stop_reason"] == "length" else "generation_stop"
                else:
                    try:
                        if task_prompt_only:
                            action = parse_plain_action(response["output_text"], metadata["actions"],
                                                        final_action_line=final_action_line)
                        else:
                            answer = parse_visible_answer(response["output_text"], metadata["actions"])
                            action = answer.final
                            event["explanation"] = answer.explanation
                    except ValueError as exc:
                        invalid += 1
                        feedback = str(exc)
                        event["parse_error"] = feedback
                    else:
                        event["action"] = action
                        obs, reward, done, truncated, info = env.step(action)
                        steps += 1
                        event.update(reward=float(reward), done=bool(done), truncated=bool(truncated),
                            next_observation_signature=observation_signature(obs))
                        if done or truncated:
                            success = bool(done and not truncated and reward > 0)
                            termination = "environment_success" if success else ("environment_limit" if truncated else "environment_failure")
                            obs["image"].convert("RGB").save(out / "images/terminal.png")
                event["termination"] = termination
                events.append(event)
                event_file.write(json.dumps(event, ensure_ascii=False) + "\n")
                event_file.flush()
                save_summary()
                progress(task=sample["task_id"], turn=turn, stage="generated", action=event["action"],
                         tokens=event["output_tokens"], termination=termination)
                if termination != "running":
                    break
            else:
                termination = "turn_limit"
    except BaseException:
        termination = "infrastructure_error"
        raise
    finally:
        if env is not None:
            env.close()
        summary = save_summary()
    return {"summary": summary, "requests": requests, "records": records, "events": events}
