#!/usr/bin/env python3
"""Rank-stable single-method screening; isolated game processes per GPU pair."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import multiprocessing
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.check_msd_backend import reuse_resource_identity, file_identity
from sdbench.client import StreamWorkerClient
from sdbench.stage2_balrog import GAMES, run_episode, observation_signature
from sdbench.balrog_games import open_game
from scripts.multimodal_transfer.stage2_recovery import PrefixReplay


def selected_prefix(outcomes, target):
    """Do not select fast completions past a still-unresolved lower rank."""
    selected, rank = [], 0
    while str(rank) in outcomes:
        if outcomes[str(rank)]["success"]:
            selected.append(rank)
            if len(selected) == target:
                return selected
        rank += 1
    return None


@contextmanager
def state_lock(out):
    with (out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads((out / "queue.json").read_text())
        yield state
        write(out / "queue.json", state)


def interrupted(signum, frame):
    raise KeyboardInterrupt("Screening interrupted by signal " + str(signum))


def screen_worker(path, index):
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    out = Path(path)
    run = json.loads((out / "run.json").read_text())
    samples = json.loads((out / "candidates.json").read_text())
    worker, context_failures, failures, completed = None, 0, None, 0
    try:
        # Three pairs are reserved for the balanced static matrix until it exits.
        # Memory alone is insufficient: a loading worker can temporarily use 0 MiB.
        if index < 3:
            dependency = Path(run["static_run"])
            dep = json.loads((dependency / "run.json").read_text())
            while not Path(dep["logs"]["status"]).exists():
                with state_lock(out) as state:
                    if state["fatal"] or state["selected_ranks"] is not None:
                        return
                write(out / "results" / f"group{index}-live.json", dict(stage="waiting_static_pair_release", at=now()))
                time.sleep(10)
            if not json.loads((dependency / "summary.json").read_text()).get("check_passed"):
                raise ValueError("Static prerequisite failed; stop before adding GPU workers")
        pair = run["gpu_pairs"][index]
        usage = subprocess.check_output(["nvidia-smi", "-i", ",".join(pair), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        if any(int(v) > 500 for v in usage.splitlines()):
            raise ValueError("Screening GPU pair occupied")
        prefix = run["logs"]["launcher"].removesuffix(".launcher.log")
        worker = StreamWorkerClient(python="envs/qwen-msd/bin/python", config=out / "worker.json",
            gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=None, shutdown_timeout=30,
            log_path=prefix + f".group{index}.worker.log", output_path=out / "results" / f"group{index}.jsonl")
        worker.__enter__()
        worker.send(json.loads((out / "warmup.json").read_text()))
        while True:
            with state_lock(out) as state:
                rank = None
                if not state["fatal"] and state["selected_ranks"] is None and (state.get("pending_ranks") or state["next_rank"] < len(samples)):
                    if state.get("pending_ranks"):
                        rank = state["pending_ranks"].pop(0)
                    else:
                        rank = state["next_rank"]
                        state["next_rank"] += 1
                    state["assigned"][str(rank)] = index
            if rank is None:
                break
            sample = samples[rank]
            def checked_open(game, *, seed):
                env, observation, metadata = open_game(game, seed=seed)
                expected = sample.get("initial_signature")
                if expected and observation_signature(observation) != expected:
                    env.close()
                    raise ValueError("Frozen candidate initial observation changed")
                return env, observation, metadata
            episode = out / "episodes" / sample["task_id"]
            progress = lambda **kw: write(out / "results" / f"group{index}-live.json", dict(at=now(), rank=rank, **kw))
            recovery = run.get("recovery", {}).get("prefixes", {}).get(str(rank))
            replay = None if recovery is None else PrefixReplay(recovery["episode"], recovery["records"], worker.send, episode, progress)
            try:
                result = run_episode(sample=sample, infer=worker.send if replay is None else replay.infer,
                    output_dir=episode, run_tag=out.name, run_type="formal",
                    method=run["budget"]["method"], max_turns=64, max_new_tokens=8192, repeat_final_lines=True,
                    opener=checked_open, progress=progress if replay is None else replay.progress)
            finally:
                if replay is not None and (episode / "summary.json").exists():
                    replay.annotate_summary()
            summary = result["summary"]
            context_failures += summary["termination"] == "context_limit"
            completed += 1
            with state_lock(out) as state:
                state["outcomes"][str(rank)] = dict(success=summary["success"], termination=summary["termination"],
                    task_id=sample["task_id"], group=index, episode=str(out / "episodes" / sample["task_id"] / "summary.json"))
                state["selected_ranks"] = selected_prefix(state["outcomes"], 100)
            print(json.dumps(dict(group=index, rank=rank, task=sample["task_id"], success=summary["success"],
                                  termination=summary["termination"], turns=summary["model_turns"])), flush=True)
        exit_code = worker.close()
        if exit_code != (1 if context_failures else 0):
            raise RuntimeError("Unexpected screening worker exit: " + str(exit_code))
    except BaseException as exc:
        failures = dict(group=index, type=type(exc).__name__, message=str(exc))
        print(json.dumps(failures), flush=True)
        with state_lock(out) as state:
            state["fatal"].append(failures)
    finally:
        if worker is not None and not worker._closed:
            worker.close(graceful=False)
        write(out / "results" / f"group{index}-exit.json", dict(finished_at=now(), completed=completed,
            model_worker_exit=None if worker is None else worker.returncode,
            expected_context_limit_errors=context_failures, error=failures), exclusive=True)


def execute(out):
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    run = json.loads((out / "run.json").read_text())
    children, code, error = [], 1, None
    try:
        for p in run["prerequisites"]:
            s = json.loads((Path(p) / "summary.json").read_text())
            if not s.get("check_passed") or s.get("exit_code") != 0:
                raise ValueError("Screening prerequisite not complete: " + p)
        for p, sha in run["source_hashes"].items():
            if digest(ROOT / p) != sha:
                raise ValueError("Frozen screening source changed")
        for p, sha in run["input_hashes"].items():
            if digest(p) != sha:
                raise ValueError("Frozen screening input changed")
        for p, identity in run["reuse_resource_check"]["files"].items():
            if file_identity(Path(p)) != identity:
                raise ValueError("Model identity changed")
        receipt = run["reuse_resource_check"]
        if digest(receipt["receipt"]) != receipt["receipt_sha256"]:
            raise ValueError("Resource receipt changed")
        context = multiprocessing.get_context("spawn")
        for index in range(4):
            child = context.Process(target=screen_worker, args=(str(out), index), name=f"stage2-screen-group{index}")
            child.start()
            children.append(child)
        while any(p.is_alive() for p in children):
            with state_lock(out) as state:
                for index, child in enumerate(children):
                    if child.exitcode not in (None, 0) and not any(e.get("group") == index for e in state["fatal"]):
                        state["fatal"].append(dict(group=index, error="controller_process_exit", exit_code=child.exitcode))
                snapshot = dict(stage="screening", at=now(), assigned=state["next_rank"],
                    completed=len(state["outcomes"]), successes=sum(o["success"] for o in state["outcomes"].values()),
                    selected_count=len(state["selected_ranks"] or []), fatal=state["fatal"])
            write(out / "live.json", snapshot)
            for child in children:
                child.join(timeout=1)
            time.sleep(5)
        for child in children:
            child.join()
        state = json.loads((out / "queue.json").read_text())
        if state["fatal"] or any(c.exitcode != 0 for c in children):
            raise ValueError("Screening infrastructure failed; partial evidence retained")
        samples = json.loads((out / "candidates.json").read_text())
        selected = state["selected_ranks"] or [int(i) for i, value in sorted(state["outcomes"].items(), key=lambda x: int(x[0])) if value["success"]]
        write(out / "selected.json", [dict(samples[i], source_episode=state["outcomes"][str(i)]["episode"])
                                      for i in selected], exclusive=True)
        code = 0
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(timeout=45)
        state = json.loads((out / "queue.json").read_text())
        outcomes = list(state["outcomes"].values())
        selected = state["selected_ranks"] or [int(i) for i, value in state["outcomes"].items() if value["success"]]
        write(out / "summary.json", dict(run_tag=out.name, run_type="formal", state="completed" if code == 0 else "failed",
            check_passed=code == 0, exit_code=code, finished_at=now(), logs=run["logs"], error=error,
            completed_candidates=len(outcomes), successful_candidates=sum(o["success"] for o in outcomes),
            selected_count=len(selected) if (out / "selected.json").exists() else 0, target_reached=code == 0 and len(selected) == 100,
            candidate_pool_exhausted=state["next_rank"] == run["budget"]["max_candidates"] and len(outcomes) == run["budget"]["max_candidates"],
            raw_results=str(out / "episodes"), worker_records=str(out / "results"),
            recovery=run.get("recovery"), selection=str(out / "selected.json") if (out / "selected.json").exists() else None,
            statistics="One " + run["budget"]["method"] + " rollout per frozen candidate. All failures retained. First 100 successes in completed rank prefix; up to three higher-rank in-flight episodes may finish after cutoff. Selection is conditional on success, not a population accuracy estimate.",
            next_stage="Freeze selected trajectories, then paired AR/selected-SD/ViSkip full-history replay, no-history ablation and complete-task checks; this run is screening only."))
    return code


def prepare(pilot, static_run, model_run, cpu_check, candidate_manifest=None):
    source = json.loads((model_run / "run.json").read_text())
    method = "hivis" if "hivis" in source["workers"] else "msd"
    context = source["workers"][method]["max_context_tokens"] if method == "hivis" else 16384
    out, run = archive("formal", "balrog-" + method + "-screen-success100", purpose="eval")
    for name in ("episodes", "results"):
        directory(out / name, "# " + name + "\n\nScreening evidence in frozen candidate rank order; failed and extra in-flight candidates are retained.")
    samples = [dict(rank=i, task_id=f"balrog2-{i:03d}-{GAMES[i % 5]}-{20261028 + i // 5}",
                    game=GAMES[i % 5], seed=20261028 + i // 5) for i in range(300)]
    candidate_policy = "Five games alternate, 60 new seeds per game; development seed4242 excluded. Stop by candidate rank, never by completion speed or speedup."
    candidate_source = None
    if candidate_manifest:
        candidate_manifest = candidate_manifest.absolute()
        candidate_source = json.loads(candidate_manifest.read_text())
        samples = candidate_source["candidates"]
        if (not 100 <= len(samples) <= 300 or [s["rank"] for s in samples] != list(range(len(samples)))
                or len({(s["game"], s["seed"]) for s in samples}) != len(samples)
                or len({s["task_id"] for s in samples}) != len(samples)
                or any(s["game"] not in GAMES or s["seed"] in {42,43,44,4242} for s in samples)
                or not all(s.get("source_group") == "gemma_all_methods_success" for s in samples[:100])):
            raise ValueError("Invalid Gemma-priority candidate manifest")
        candidate_policy = candidate_source["policy"]
    config = deepcopy(source["workers"][method])
    config["max_context_tokens"] = context
    write(out / "worker.json", config, exclusive=True)
    write(out / "candidates.json", samples, exclusive=True)
    first = next((pilot / "episodes").glob("dev-babyai-goto-*/requests.jsonl"))
    warmup = json.loads(first.read_text().splitlines()[0])
    warmup["request_id"] = "development-warmup-only"
    write(out / "warmup.json", warmup, exclusive=True)
    write(out / "queue.json", dict(next_rank=0, assigned={}, outcomes={}, selected_ranks=None, fatal=[]), exclusive=True)
    run.update(purpose="New Qwen BALROG candidate screening with " + method + "; stop at 100 rank-ordered successful tasks or 300 frozen candidates",
        question="Construct a fresh success-conditioned Agent cohort for multimodal SD transfer, with candidate failure and screening cost retained separately.",
        prerequisites=[str(pilot), str(model_run), str(cpu_check)], static_run=str(static_run), seed=20261028,
        candidate_policy=candidate_policy,
        candidate_source=None if candidate_manifest is None else dict(path=str(candidate_manifest), sha256=digest(candidate_manifest),
            source_gemma_run=candidate_source["source_gemma_run"], priority_count=100,
            caveat="Gemma-conditioned candidate order; all success labels re-evaluated with current Qwen/HiViS. No previous answers or trajectories enter model prompts."),
        models=source["models"], worker=config, gpu_pairs=list(source["gpu_pairs"].values()),
        resource_schedule="GPU6/7 immediately; GPU0/1,2/3,4/5 only after formal static run exits successfully. Game environments isolated in separate processes.",
        reuse_resource_check=reuse_resource_identity(model_run, source["models"]),
        budget=dict(max_candidates=len(samples), target_successes=100, gpu_count=8, workers=4, max_turns=64,
                    max_new_tokens=8192, max_context_tokens=context, method=method, warmup_requests=4,
                    request_timeout=None, wall_clock_limit=None, automatic_retries=0),
        acceptance="All claimed candidates have archived terminal summaries; no infrastructure failure; target100 or explicit candidate-pool exhaustion; selected IDs frozen and all failures preserved.",
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / "scripts/multimodal_transfer/stage2_recovery.py", ROOT / "configs/balrog-easy-games.json", *(ROOT / "sdbench").rglob("*.py")]},
        input_hashes={str(p): digest(p) for p in [out / "worker.json", out / "candidates.json", out / "warmup.json"]})
    seal(out, run, [ROOT / "envs/balrog-games/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run["tmux_session"], logs=run["logs"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "execute"])
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--static-run", type=Path)
    p.add_argument("--model-run", type=Path)
    p.add_argument("--cpu-check", type=Path)
    p.add_argument("--candidate-manifest", type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.pilot.absolute(), a.static_run.absolute(), a.model_run.absolute(), a.cpu_check.absolute(), a.candidate_manifest)
                     if a.action == "prepare" else execute(a.run_dir))
