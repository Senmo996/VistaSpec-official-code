#!/usr/bin/env python3
"""Archived BALROG development replay plus adaptive paired-GPU capacity checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, launch, seal
from scripts.multimodal_transfer.check_msd_backend import file_identity, reuse_resource_identity, PIN
from sdbench.client import StreamWorkerClient, WorkerResponseError
from sdbench.contracts import validate_request
from sdbench.compare import compare_outputs
from sdbench.multimodal_stage2 import replay_conditions, parse_visible_answer
from sdbench.stage2_balrog import GAMES, run_episode

METHODS = ("ar", "hivis", "hivis_vskip")


def compare(left, right):
    a, b = left["response"], right["response"]
    return compare_outputs(a, b, reference_metadata=a["metadata"]["comparison"],
                           candidate_metadata=b["metadata"]["comparison"])


def build_capacity(out):
    # Only this preparation subcommand imports Transformers, in the Qwen env.
    from transformers import AutoProcessor
    from sdbench.runtime import prepare_messages
    processor = AutoProcessor.from_pretrained(str(ROOT / "models/Qwen2.5-VL-7B-Instruct"),
        local_files_only=True, use_fast=False, min_pixels=3136, max_pixels=262144)
    image = str(out / "inputs/balrog-development.png")
    base = [
        {"role": "user", "content": [{"type": "image", "path": image},
            {"type": "text", "text": "Remember the visible scene."}]},
        {"role": "assistant", "content": "I will compare the next observation with this one."},
        {"role": "user", "content": [{"type": "image", "path": image},
            {"type": "text", "text": ""}]},
    ]
    requests, sizes = [], []
    for target in [8192, 16384, 32768, 57336, 65496]:
        repeats = target - 200
        for attempt in range(6):
            messages = deepcopy(base)
            messages[-1]["content"][-1]["text"] = (
                "Archived neutral padding for a capacity diagnostic:" + " data" * repeats
                + "\nDescribe the current image briefly.")
            prepared, _ = prepare_messages(messages)
            text = processor.apply_chat_template(prepared, tokenize=False, add_generation_prompt=True)
            images = [b["image"] for m in prepared for b in m["content"] if b["type"] == "image"]
            inputs = processor(text=[text], images=images, padding=False, truncation=False, return_tensors="pt")
            actual = inputs["input_ids"].shape[1]
            if actual == target:
                break
            repeats += target - actual
        else:
            raise ValueError("Could not construct exact processor-token capacity fixture")
        requests.append(validate_request(dict(request_id=f"capacity-{target}", benchmark="stage2-capacity-development",
            task_id=f"capacity-{target}", turn_id=1, messages=messages,
            generation={"max_new_tokens": 32, "eos_token_ids": [], "temperature": 0.0})))
        sizes.append(dict(request_id=requests[-1]["request_id"], prompt_tokens=actual,
            image_count=2, visual_tokens=int((inputs["input_ids"] == 151655).sum()),
            output_tokens=32, sd_position_reserve=7, total_position_budget=actual + 32 + 7))
    with (out / "capacity-requests.jsonl").open("x") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    write(out / "capacity-inputs.json", sizes, exclusive=True)


def client(out, run, method, label, pair):
    prefix = run["logs"]["launcher"].removesuffix(".launcher.log")
    return StreamWorkerClient(python="envs/qwen-msd/bin/python", config=out / "workers" / (method + ".json"),
        gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=7200, shutdown_timeout=60,
        log_path=prefix + "." + label + ".worker.log", output_path=out / "results" / (label + ".jsonl"))


def progress(out, label, **values):
    write(out / "results" / (label + "-live.json"), {"at": now(), **values})
    print(json.dumps({"lane": label, **values}), flush=True)


def capacity_lane(out, run, method, requests, label, allow_oom):
    records, boundary, code = [], None, None
    worker = client(out, run, method, label, run["gpu_pairs"][method])
    worker.__enter__()
    try:
        for request in requests:
            progress(out, label, stage="generating", request=request["request_id"])
            try:
                row = worker.send(request)
            except WorkerResponseError as exc:
                detail = (exc.record or {}).get("response", {}).get("error", {})
                if not allow_oom or "out of memory" not in str(detail).lower():
                    raise
                boundary = {"request_id": request["request_id"], "error": detail,
                            "kind": "first_measured_oom", "no_larger_requests_attempted": True}
                progress(out, label, stage="memory_boundary", **boundary)
                break
            records.append(row)
            progress(out, label, stage="generated", request=request["request_id"],
                tokens=len(row["response"]["output_token_ids"]),
                input=row["response"]["metadata"]["input"])
        code = worker.close()
        if code != (1 if boundary else 0):
            raise RuntimeError(f"Unexpected capacity worker exit {code}")
        if not records:
            raise RuntimeError("No successful capacity level")
    finally:
        if not worker._closed:
            code = worker.close(graceful=False)
        write(out / "results" / (label + "-exit.json"), dict(exit_code=code, finished_at=now(), boundary=boundary), exclusive=True)
    return {"records": records, "boundary": boundary, "exit_code": code}


def agent_lane(out, run):
    episodes, full_requests, full_records, ablated, references = [], [], [], [], {}
    pair = run["gpu_pairs"]["agent"]
    with client(out, run, "ar", "agent-live-ar", pair) as worker:
        for sample in run["development_samples"]:
            result = run_episode(sample=sample, infer=worker.send,
                output_dir=out / "episodes" / sample["task_id"], run_tag=out.name, run_type="smoke",
                method="ar", max_turns=run["budget"]["development_turns"],
                max_new_tokens=run["budget"]["development_output_tokens"],
                repeat_final_lines=run.get("repeat_final_lines", False),
                progress=lambda **kw: progress(out, "agent", **kw))
            episodes.append(result["summary"])
            full_requests.extend(result["requests"])
            full_records.extend(result["records"])
            # One noninitial turn per development game: paired history ablation.
            if len(result["requests"]) >= 2:
                request = result["requests"][-1]
                r = replay_conditions(request, public_goal=result["summary"]["public_goal"])["no_history"]
                r["request_id"] += "/no-history"
                ablated.append(r)
        references["full_history"] = full_records
        references["no_history"] = [worker.send(r) for r in ablated]
    exits = {"ar": worker.returncode}
    for kind, requests in [("full_history", full_requests), ("no_history", ablated)]:
        with (out / ("agent-" + kind + "-requests.jsonl")).open("x") as f:
            for r in requests:
                f.write(json.dumps(r) + "\n")
    if len(full_requests) != len(full_records):
        raise ValueError("Development live Agent hit a context/request failure")
    comparisons, protocol = [], []
    for method in ("hivis", "hivis_vskip"):
        with client(out, run, method, "agent-replay-" + method, pair) as worker:
            for kind, requests in [("full_history", full_requests), ("no_history", ablated)]:
                for r, reference in zip(requests, references[kind]):
                    row = worker.send(r)
                    check = compare(reference, row)
                    comparisons.append(dict(method=method, condition=kind, **check))
                    progress(out, "agent", stage="replay", method=method, condition=kind,
                             request=r["request_id"], matched=check["matched"])
                    if not check["matched"]:
                        write(out / "results/agent-comparison.json", comparisons)
                        raise ValueError("Agent frozen-input output mismatch; no formal continuation")
        exits[method] = worker.returncode
    for ep in episodes:
        events = [json.loads(s) for s in (out / "episodes" / ep["task_id"] / "events.jsonl").read_text().splitlines()]
        protocol.append(dict(task_id=ep["task_id"], valid_actions=sum(e["action"] is not None for e in events),
            invalid_outputs=ep["invalid_outputs"], termination=ep["termination"]))
    write(out / "results/agent-comparison.json", comparisons, exclusive=True)
    # A finite pilot may reach its turn cap without reaching the game objective.
    passed = (len(episodes) == 5 and len(ablated) == 5 and all(e["valid_actions"] >= 2 for e in protocol)
              and all(e["invalid_outputs"] == 0 and e["termination"] not in
                      ("token_limit", "context_limit", "infrastructure_error") for e in protocol)
              and all(c["matched"] for c in comparisons) and all(code == 0 for code in exits.values()))
    value = dict(check_passed=passed, episodes=episodes, protocol=protocol, worker_exits=exits,
                 full_history_requests=len(full_requests), no_history_requests=len(ablated),
                 comparisons=len(comparisons), successful_games=sum(e["success"] for e in episodes),
                 scope="Development protocol and frozen-request correctness, not formal task success rate or performance")
    write(out / "results/agent-summary.json", value, exclusive=True)
    if not passed:
        raise ValueError("Finite BALROG protocol/multiturn acceptance failed")
    return value


def execute(out):
    run = json.loads((out / "run.json").read_text())
    error, code, capacity, agent, stress, checks = None, 1, {}, None, {}, []
    try:
        for name, sha in run["source_hashes"].items():
            if digest(ROOT / name) != sha:
                raise ValueError("Frozen source changed: " + name)
        for name, sha in run["input_hashes"].items():
            if digest(out / name) != sha:
                raise ValueError("Frozen input changed: " + name)
        receipt = run["reuse_resource_check"]
        if digest(receipt["receipt"]) != receipt["receipt_sha256"]:
            raise ValueError("Resource receipt changed")
        for name, identity in receipt["files"].items():
            if file_identity(Path(name)) != identity:
                raise ValueError("Model file identity changed")
        repo = ROOT / "third_party/MMSpec"
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        patch = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "HEAD"])
        if head != PIN or patch != (ROOT / "repro/patches/MMSpec.patch").read_bytes():
            raise ValueError("Upstream source/patch changed")
        usage = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        if any(int(v) > 500 for v in usage.splitlines()):
            raise ValueError("Selected paired GPUs are occupied")
        requests = [json.loads(s) for s in (out / "capacity-requests.jsonl").read_text().splitlines()]
        with ThreadPoolExecutor(max_workers=4) as pool:
            agent_future = pool.submit(agent_lane, out, run)
            futures = {m: pool.submit(capacity_lane, out, run, m, requests, "capacity-" + m, True) for m in METHODS}
            for method, future in futures.items():
                capacity[method] = future.result()
            maps = {m: {r["response"]["request_id"]: r for r in c["records"]} for m, c in capacity.items()}
            common = set.intersection(*(set(v) for v in maps.values()))
            for request in requests:
                key = request["request_id"]
                if key in common:
                    for method in METHODS[1:]:
                        checks.append(dict(method=method, **compare(maps["ar"][key], maps[method][key])))
            write(out / "results/capacity-comparison.json", checks, exclusive=True)
            if len(common) != len(requests) or not all(c["matched"] for c in checks):
                raise ValueError("Capacity outputs disagree; full-output stress not launched")
            sizes = {r["request_id"]: r for r in json.loads((out / "capacity-inputs.json").read_text())}
            supported = [r for r in requests if r["request_id"] in common and sizes[r["request_id"]]["prompt_tokens"] == 57336]
            request = deepcopy(supported[-1])
            request["request_id"] += "/full-output-8192"
            request["generation"]["max_new_tokens"] = 8192
            write(out / "stress-request.json", request, exclusive=True)
            futures = {m: pool.submit(capacity_lane, out, run, m, [request], "stress-" + m, False) for m in METHODS}
            for method, future in futures.items():
                stress[method] = future.result()
            stress_checks = [dict(method=m, **compare(stress["ar"]["records"][0], stress[m]["records"][0])) for m in METHODS[1:]]
            write(out / "results/stress-comparison.json", stress_checks, exclusive=True)
            if not all(c["matched"] for c in stress_checks) or any(len(s["records"][0]["response"]["output_token_ids"]) != 8192 for s in stress.values()):
                raise ValueError("Full-output stress failed exact 8192-token acceptance")
            agent = agent_future.result()
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {"type": type(exc).__name__, "message": str(exc)}
    def compact(lanes):
        return {m: {"successful_requests": [r["response"]["request_id"] for r in c["records"]],
                    "boundary": c["boundary"], "exit_code": c["exit_code"]} for m, c in lanes.items()}
    write(out / "summary.json", dict(run_tag=out.name, run_type="smoke", state="completed" if code == 0 else "failed",
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run["logs"],
        capacity=compact(capacity), stress=compact(stress), agent=agent, error=error,
        scope="Finite development correctness and measured capacity only; no formal samples promoted from this run",
        next_step="Freeze common formal configuration and new task manifests only after all checks pass"))
    return code


def prepare(previous):
    source = json.loads((previous / "run.json").read_text())
    summary = json.loads((previous / "summary.json").read_text())
    if not summary.get("check_passed") or summary.get("exit_code") != 0 or not source.get("gpu_pairs"):
        raise ValueError("Requires completed paired real-model correctness")
    out, run = archive("smoke", "hivis-balrog-and-65535-context", purpose="eval")
    for name, description in [("inputs", "Frozen BALROG development image; not a formal candidate."),
                              ("workers", "Three common FP32 paired placements with 65535-position guard."),
                              ("results", "Worker traces, per-lane progress, comparisons and real worker exits."),
                              ("episodes", "Five finite development episodes and their pre-generation observations.")]:
        directory(out / name, "# " + name + "\n\n" + description)
    from sdbench.balrog_games import open_game
    env, obs, _ = open_game("babyai-goto", seed=4242)
    try:
        obs["image"].convert("RGB").save(out / "inputs/balrog-development.png")
    finally:
        env.close()
    subprocess.run([str(ROOT / "envs/qwen-msd/bin/python"), "-B", __file__, "build-capacity", "--run-dir", str(out)], check=True)
    workers = {}
    for method in METHODS:
        workers[method] = deepcopy(source["workers"]["custom_ar" if method == "ar" else method])
        workers[method]["max_context_tokens"] = 65535
        write(out / "workers" / (method + ".json"), workers[method], exclusive=True)
    run.update(purpose="Check five BALROG development games with visible explanations and exact HiViS/ViSkip replay; measure FP32 paired context and full 8192-output capacity",
        repeat_final_lines=True, prerequisite=str(previous), models=source["models"], workers=workers,
        gpu_pairs=dict(zip((*METHODS, "agent"), source["gpu_pairs"].values())),
        development_samples=[dict(task_id=f"dev-{game}-4242", game=game, seed=4242) for game in GAMES],
        budget=dict(gpu_count=8, development_episodes=5, development_turns=8, development_output_tokens=8192,
                    prompt_ladder=[8192, 16384, 32768, 57336, 65496], short_output_tokens=32,
                    full_output_tokens=8192, stress_prompt_ceiling=57336, sd_position_reserve=7,
                    automatic_retries=0, diagnostic_request_timeout_seconds=7200, formal_wall_clock_limit=None),
        acceptance="All five capacity levels exact through 65496+32+7=65535, measured 57336+8192+7=65535 output exact, five games with >=2 parsed actions and no token/context truncation; pilot turn caps recorded separately from success",
        capacity_stop_rule="Stop each ladder at its first OOM; preserve failed response and worker exit 1. Unexpected errors stop acceptance. Full-output stress is one attempt per method, no blind retries.",
        reuse_resource_check=reuse_resource_identity(previous, source["models"]),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [*(ROOT / "sdbench").rglob("*.py"),
            Path(__file__), ROOT / "configs/balrog-easy-games.json", ROOT / "repro/patches/MMSpec.patch", ROOT / "repro/patches/HiViS.patch"]},
        input_hashes={str(p.relative_to(out)): digest(p) for p in [out / "capacity-requests.jsonl", out / "capacity-inputs.json",
            *(out / "inputs").glob("*.png"), *(out / "workers").glob("*.json")]})
    seal(out, run, [ROOT / "envs/balrog-games/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    return out, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "execute", "build-capacity"])
    p.add_argument("--previous", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--launch", action="store_true")
    a = p.parse_args()
    if a.action == "build-capacity":
        build_capacity(a.run_dir)
    elif a.action == "execute":
        return execute(a.run_dir)
    else:
        out, run = prepare(a.previous.absolute())
        if a.launch:
            launch(out, run)
        print(json.dumps({"run_dir": str(out), "tmux_session": run["tmux_session"], "logs": run["logs"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
