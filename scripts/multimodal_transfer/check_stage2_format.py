#!/usr/bin/env python3
"""Test one explicit final-line reminder on frozen development observations."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from sdbench.client import StreamWorkerClient
from sdbench.multimodal_stage2 import parse_visible_answer
from scripts.multimodal_transfer.check_stage2_agent import compare


def final_line_reminder(allowed):
    return ("\nResponse format: start with Explanation: and explain your next action. "
            "Then end with exactly one of these complete final lines:\n" +
            "\n".join("<|FINAL|>" + value + "<|END|>" for value in allowed))


def execute(out):
    run = json.loads((out / "run.json").read_text())
    code, error, checks, parsed, exits = 1, None, [], [], {}
    try:
        for name, sha in run["source_hashes"].items():
            if digest(ROOT / name) != sha:
                raise ValueError("Frozen source changed: " + name)
        requests = json.loads((out / "requests.json").read_text())
        if digest(out / "requests.json") != run["requests_sha256"]:
            raise ValueError("Frozen requests changed")
        for path, sha in run["image_hashes"].items():
            if digest(path) != sha:
                raise ValueError("Development image changed")
        prefix = run["logs"]["launcher"].removesuffix(".launcher.log")
        with Path(prefix + ".wait.log").open("x") as log:
            while True:
                used = subprocess.check_output(["nvidia-smi", "-i", ",".join(run["gpu_pair"]),
                    "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
                log.write(json.dumps(dict(at=now(), memory_mib=[int(v) for v in used.splitlines()],
                    threshold_mib=500, poll_seconds=10)) + "\n")
                log.flush()
                if all(int(v) <= 500 for v in used.splitlines()):
                    break
                time.sleep(10)
        reference = []
        for method in ("ar", "msd", "msd_vskip"):
            worker = StreamWorkerClient(python="envs/qwen-msd/bin/python", config=out / "workers" / (method + ".json"),
                gpu_uuid=run["gpu_pair"][0], gpu_uuids=run["gpu_pair"], cwd=ROOT,
                log_path=prefix + "." + method + ".worker.log", output_path=out / "results" / (method + ".jsonl"),
                request_timeout=1200, shutdown_timeout=60)
            with worker:
                for index, request in enumerate(requests):
                    row = worker.send(request)
                    response = row["response"]
                    try:
                        answer = parse_visible_answer(response["output_text"], run["allowed"][request["task_id"]])
                        value = dict(valid=response["stop_reason"] == "eos", final=answer.final, explanation=answer.explanation)
                    except ValueError as exc:
                        value = dict(valid=False, error=str(exc))
                    parsed.append(dict(method=method, request_id=request["request_id"], **value))
                    print(json.dumps(parsed[-1]), flush=True)
                    if method == "ar":
                        reference.append(row)
                    else:
                        checks.append(dict(method=method, **compare(reference[index], row)))
            exits[method] = worker.returncode
        write(out / "results/comparison.json", checks, exclusive=True)
        write(out / "results/protocol.json", parsed, exclusive=True)
        if not all(p["valid"] for p in parsed) or not all(c["matched"] for c in checks) or any(exits.values()):
            raise ValueError("Literal final-line reminder did not pass protocol/output acceptance")
        code = 0
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        print(json.dumps(error), flush=True)
    write(out / "summary.json", dict(run_tag=out.name, run_type="smoke", state="completed" if code == 0 else "failed",
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run["logs"], error=error,
        parsed=parsed, comparison=checks, worker_exits=exits,
        scope="Three first-turn development observations only; no game success or full multi-turn claim"))
    return code


def prepare(previous):
    source = json.loads((previous / "run.json").read_text())
    out, run = archive("smoke", "balrog-explicit-final-reminder", purpose="eval")
    for name, desc in [("results", "Raw output and strict parsing/exact-token comparisons."), ("workers", "Unchanged paired FP32 target/draft configurations.")]:
        directory(out / name, "# " + name + "\n\n" + desc)
    requests, allowed, hashes = [], {}, {}
    for game in ("babyai-goto", "baba-goto", "baba-make-win"):
        ep = previous / "episodes" / ("dev-" + game + "-4242")
        summary = json.loads((ep / "summary.json").read_text())
        request = json.loads((ep / "requests.jsonl").read_text().splitlines()[0])
        actions = summary["metadata"]["actions"]
        request["request_id"] += "/explicit-final-lines"
        for block in request["messages"][-1]["content"]:
            if block["type"] == "text":
                block["text"] += final_line_reminder(actions)
            elif block["type"] == "image":
                hashes[block["path"]] = digest(block["path"])
        requests.append(request)
        allowed[request["task_id"]] = actions
    write(out / "requests.json", requests, exclusive=True)
    for method, config in source["workers"].items():
        write(out / "workers" / (method + ".json"), config, exclusive=True)
    run.update(purpose="Check explicit legal final-line examples on three development observations; resolve Baba malformed output before formal sampling",
        source_run=str(previous), gpu_pair=source["gpu_pairs"]["agent"], allowed=allowed, image_hashes=hashes,
        requests_sha256=digest(out / "requests.json"),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / "scripts/multimodal_transfer/check_stage2_agent.py", *(ROOT / "sdbench").rglob("*.py")]},
        budget=dict(gpu_count=2, requests=9, output_tokens_per_request=512, automatic_retries=0,
                    diagnostic_request_timeout_seconds=1200, formal_wall_clock_limit=None),
        acceptance="9 strict valid EOS final values, 6 exact AR/SD comparisons, 3 successful worker exits")
    run["logs"]["wait"] = run["logs"]["launcher"].removesuffix(".launcher.log") + ".wait.log"
    seal(out, run, [ROOT / "envs/balrog-games/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run["tmux_session"], logs=run["logs"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.previous.absolute()) if args.action == "prepare" else execute(args.run_dir))
