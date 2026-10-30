#!/usr/bin/env python3
"""Check the common visible protocol on validation-only ScienceQA images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.check_msd_backend import reuse_resource_identity, file_identity
from scripts.multimodal_transfer.check_stage2_agent import compare
from sdbench.client import StreamWorkerClient
from sdbench.contracts import validate_request
from sdbench.multimodal_stage2 import final_line_reminder, parse_visible_answer


def execute(out):
    run = json.loads((out / "run.json").read_text())
    records, exits, checks, parsed, code, error = {}, {}, [], [], 1, None
    try:
        for p, sha in run["source_hashes"].items():
            if digest(ROOT / p) != sha:
                raise ValueError("Frozen source changed")
        for p, sha in run["input_hashes"].items():
            if digest(p) != sha:
                raise ValueError("Frozen validation input changed")
        for p, identity in run["reuse_resource_check"]["files"].items():
            if file_identity(Path(p)) != identity:
                raise ValueError("Model identity changed")
        requests = json.loads((out / "requests.json").read_text())
        def worker(method):
            pair = run["gpu_pairs"][method]
            used = subprocess.check_output(["nvidia-smi", "-i", ",".join(pair), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            if any(int(v) > 500 for v in used.splitlines()):
                raise ValueError("Validation GPUs are occupied")
            prefix = run["logs"]["launcher"].removesuffix(".launcher.log")
            w = StreamWorkerClient(python="envs/qwen-msd/bin/python", config=out / "workers" / (method + ".json"),
                gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=1800, shutdown_timeout=60,
                log_path=prefix + "." + method + ".worker.log", output_path=out / "results" / (method + ".jsonl"))
            records[method] = []
            with w:
                for request in requests:
                    records[method].append(w.send(request))
                    print(json.dumps(dict(method=method, request=request["request_id"], state="generated")), flush=True)
            exits[method] = w.returncode
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(worker, m) for m in run["workers"]]
            for future in futures:
                future.result()
        for method, rows in records.items():
            for i, row in enumerate(rows):
                response = row["response"]
                try:
                    answer = parse_visible_answer(response["output_text"], run["allowed"][response["request"]["task_id"]])
                    result = dict(valid=response["stop_reason"] == "eos", final=answer.final,
                                  correct=answer.final == run["answers"][response["request"]["task_id"]])
                except ValueError as exc:
                    result = dict(valid=False, error=str(exc))
                parsed.append(dict(method=method, request_id=response["request_id"], **result))
                if method != "ar":
                    checks.append(dict(method=method, **compare(records["ar"][i], row)))
        write(out / "results/comparison.json", checks, exclusive=True)
        write(out / "results/protocol.json", parsed, exclusive=True)
        if not all(p["valid"] for p in parsed) or not all(c["matched"] for c in checks) or any(exits.values()):
            raise ValueError("Validation protocol/output acceptance failed")
        code = 0
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        print(json.dumps(error), flush=True)
    write(out / "summary.json", dict(run_tag=out.name, run_type="smoke", state="completed" if code == 0 else "failed",
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run["logs"], error=error,
        responses=sum(map(len, records.values())), comparison=checks, protocol=parsed, worker_exits=exits,
        scope="Eight validation examples only; correctness reported separately, no test-split inference or formal timing"))
    return code


def prepare(data_run, model_run):
    data_summary = json.loads((data_run / "summary.json").read_text())
    if not data_summary.get("check_passed"):
        raise ValueError("Dataset preparation must pass first")
    source = json.loads((model_run / "run.json").read_text())
    if not json.loads((model_run / "summary.json").read_text()).get("check_passed"):
        raise ValueError("Model correctness prerequisite failed")
    data = Path(data_summary["data_dir"])
    inputs = json.loads((data / "validation-inputs.json").read_text())
    answers = {"scienceqa-" + r["official_id"]: r["answer"] for r in json.loads((data / "validation-scoring.json").read_text())}
    out, run = archive("smoke", "scienceqa-visible-validation", purpose="eval")
    for name in ("workers", "results"):
        directory(out / name, "# " + name + "\n\nCommon paired FP32 validation configurations and raw evidence.")
    requests, images, allowed = [], {}, {}
    for row in inputs:
        messages = deepcopy(row["messages"])
        messages[-1]["content"][0]["text"] += final_line_reminder(row["allowed_values"])
        for block in messages[-1]["content"]:
            if block["type"] == "image":
                images[block["path"]] = digest(block["path"])
        requests.append(validate_request(dict(request_id=row["task_id"] + "/validation", task_id=row["task_id"],
            benchmark="scienceqa-validation-stage2", turn_id=0, messages=messages,
            generation={"max_new_tokens": 8192, "temperature": 0.0})))
        allowed[row["task_id"]] = row["allowed_values"]
    write(out / "requests.json", requests, exclusive=True)
    workers, pairs = {}, {}
    for method, pair_key in zip(("ar", "msd", "msd_vskip"), ("native_ar", "custom_ar", "msd")):
        config = deepcopy(source["workers"]["custom_ar" if method == "ar" else method])
        config["max_context_tokens"] = 16384
        workers[method], pairs[method] = config, source["gpu_pairs"][pair_key]
        write(out / "workers" / (method + ".json"), config, exclusive=True)
    run.update(purpose="Check eight fixed ScienceQA validation images with identical visible explanation/final protocol, full 8192 output reservation and exact AR/MSD/ViSkip output",
        data_source=str(data_run), model_prerequisite=str(model_run), workers=workers, gpu_pairs=pairs,
        allowed=allowed, answers=answers, models=source["models"], reuse_resource_check=reuse_resource_identity(model_run, source["models"]),
        budget=dict(gpu_count=6, validation_questions=8, responses=24, max_new_tokens=8192, automatic_retries=0,
                    diagnostic_request_timeout_seconds=1800, formal_wall_clock_limit=None),
        acceptance="24 valid EOS outputs, 16 exact AR/SD pairs and all worker exits zero; no test data used",
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), *(ROOT / "sdbench").rglob("*.py")]},
        input_hashes={**images, str(out / "requests.json"): digest(out / "requests.json"),
                      **{str(p): digest(p) for p in (out / "workers").glob("*.json")}})
    seal(out, run, [ROOT / "envs/qwen-msd/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run["tmux_session"], logs=run["logs"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "execute"])
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--data-run", type=Path)
    p.add_argument("--model-run", type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.data_run.absolute(), a.model_run.absolute()) if a.action == "prepare" else execute(a.run_dir))
