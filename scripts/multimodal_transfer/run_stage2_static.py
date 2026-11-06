#!/usr/bin/env python3
"""Balanced three-pair static comparison, with a finite validation prerequisite."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.check_msd_backend import reuse_resource_identity, file_identity
from scripts.multimodal_transfer.check_stage2_agent import compare
from sdbench.client import StreamWorkerClient, WorkerResponseError, WorkerExitedError
from sdbench.contracts import validate_request
from sdbench.multimodal_stage2 import final_line_reminder, parse_visible_answer

METHODS = ("ar", "msd", "msd_vskip")


def wait_prerequisites(run, out):
    while True:
        pending = []
        for path in run["prerequisites"]:
            p = Path(path)
            state = json.loads((p / "summary.json").read_text())
            if state.get("exit_code") is None:
                pending.append(path)
            elif state["exit_code"] != 0 or not state.get("check_passed"):
                raise ValueError("Prerequisite failed: " + path)
            elif not Path(json.loads((p / "run.json").read_text())["logs"]["status"]).exists():
                pending.append(path)
        if not pending:
            return
        write(out / "live.json", dict(stage="waiting_prerequisites", pending=pending, at=now()))
        print("Waiting for prerequisite completion", flush=True)
        time.sleep(10)


def execute(out):
    run = json.loads((out / "run.json").read_text())
    methods = tuple(run["methods"]) if "methods" in run else METHODS
    records = {m: {} for m in methods}
    exits, comparisons, protocol, metrics = {}, [], [], {}
    retry_attempts, retry_guard = [], Lock()
    code, error = 1, None
    try:
        wait_prerequisites(run, out)
        for p, sha in run["source_hashes"].items():
            if digest(ROOT / p) != sha:
                raise ValueError("Frozen source changed: " + p)
        for p, sha in run["input_hashes"].items():
            if digest(p) != sha:
                raise ValueError("Frozen input changed: " + p)
        receipt = run["reuse_resource_check"]
        if digest(receipt["receipt"]) != receipt["receipt_sha256"]:
            raise ValueError("Resource receipt changed")
        for p, identity in receipt["files"].items():
            if file_identity(Path(p)) != identity:
                raise ValueError("Model file identity changed")
        requests = json.loads((out / "requests.json").read_text())
        warmups = json.loads((out / "warmups.json").read_text())
        write(out / "live.json", dict(stage="running", at=now(), samples=len(requests)))

        def group(index):
            pair, order = run["gpu_pairs"][index], run["method_orders"][index]
            used = subprocess.check_output(["nvidia-smi", "-i", ",".join(pair), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            if any(int(v) > 500 for v in used.splitlines()):
                raise ValueError("Selected paired GPUs occupied")
            shard = requests[index::3]
            prefix = run["logs"]["launcher"].removesuffix(".launcher.log")
            for method in order:
                position, attempt, retried = 0, 0, set()
                while True:
                    label = f"group{index}-{method}" + (f"-attempt{attempt}" if run['budget'].get('maximum_worker_restarts') else '')
                    write(out / 'results' / f'group{index}-live.json', dict(at=now(),stage='loading_and_warmup',method=method,completed_in_method=position))
                    worker = StreamWorkerClient(python="envs/qwen-msd/bin/python", config=out / "workers" / (method + ".json"),
                        gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT,
                        request_timeout=None if run["run_type"] == "formal" else 1800, shutdown_timeout=60,
                        log_path=prefix + "." + label + ".worker.log", output_path=out / "results" / (label + ".jsonl"))
                    failure, request = None, None
                    try:
                        with worker:
                            for request in warmups:
                                worker.send(request)
                            while position < len(shard):
                                request = shard[position]
                                row = worker.send(request)
                                records[method][request["request_id"]] = row
                                position += 1
                                write(out / "results" / (f"group{index}-live.json"), dict(at=now(), stage='measured', method=method,
                                    request_id=request["request_id"], completed_in_method=position))
                                print(json.dumps(dict(group=index, method=method, request=request["request_id"], state="generated")), flush=True)
                        exits[label] = worker.returncode
                        break
                    except (WorkerResponseError, WorkerExitedError) as exc:
                        failure = str(exc)
                        key = request['request_id'] if request else 'worker_start'
                        retryable = isinstance(exc, WorkerExitedError) or 'out of memory' in str(exc).lower()
                        if not retryable or run['run_type'] != 'formal' or key in retried:
                            raise
                        with retry_guard:
                            if len(retry_attempts) >= run['budget'].get('maximum_worker_restarts',0):
                                raise RuntimeError('Static worker restart budget exhausted') from exc
                            retry_attempts.append(dict(at=now(),group=index,method=method,request_id=key,worker=label,error=str(exc)))
                            write(out/'retries.json',dict(attempts=retry_attempts))
                        retried.add(key); attempt += 1
                    finally:
                        write(out / "results" / (label + "-exit.json"), dict(exit_code=worker.returncode, finished_at=now(), error=failure), exclusive=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(group, i) for i in range(3)]
            for future in futures:
                future.result()
        for request in requests:
            key, task = request["request_id"], request["task_id"]
            for method in methods:
                row = records[method][key]
                response = row["response"]
                try:
                    answer = parse_visible_answer(response["output_text"], run["allowed"][task])
                    value = dict(valid=response["stop_reason"] == "eos", final=answer.final,
                                 correct=answer.final == run["answers"][task])
                except ValueError as exc:
                    value = dict(valid=False, correct=False, error=str(exc))
                protocol.append(dict(method=method, request_id=key, **value))
                if method != "ar":
                    comparisons.append(dict(method=method, **compare(records["ar"][key], row)))
        write(out / "results/comparison.json", comparisons, exclusive=True)
        write(out / "results/protocol.json", protocol, exclusive=True)
        for method in methods:
            rows = [r["response"] for r in records[method].values()]
            timings = {key: sum(r["timings"][key] for r in rows) for key in ("prefill_seconds", "decode_seconds", "total_seconds")}
            model_seconds = timings["prefill_seconds"] + timings["decode_seconds"]
            metrics[method] = dict(samples=len(rows), completion_tokens=sum(len(r["output_token_ids"]) for r in rows),
                correct=sum(p["correct"] for p in protocol if p["method"] == method),
                protocol_valid=sum(p["valid"] for p in protocol if p["method"] == method),
                timings_seconds=timings, model_seconds=model_seconds)
            counts = {key:sum(r['metrics'][key] for r in rows) for key in
                ('verification_cycle_count','accepted_committed','proposed_path_token_count','accepted_verified')}
            metrics[method].update(decode_counts=counts,
                decode_tokens_per_second=metrics[method]['completion_tokens']/timings['decode_seconds'],
                mean_accepted_length=counts['accepted_committed']/counts['verification_cycle_count'] if counts['verification_cycle_count'] else None,
                acceptance_rate=counts['accepted_committed']/counts['proposed_path_token_count'] if counts['proposed_path_token_count'] else None)
        matched = all(c["matched"] for c in comparisons)
        if matched:
            for method in methods:
                metrics[method]["model_speedup_vs_ar"] = metrics["ar"]["model_seconds"] / metrics[method]["model_seconds"]
                metrics[method]['decode_speedup_vs_ar'] = metrics['ar']['timings_seconds']['decode_seconds']/metrics[method]['timings_seconds']['decode_seconds']
        if any(exits.values()) or not matched:
            raise ValueError("Worker/output consistency acceptance failed; no lossless performance claim")
        # Formal quality/format errors remain part of the fixed test set.
        if run["run_type"] == "smoke" and not all(p["valid"] for p in protocol):
            raise ValueError("Validation-only runner smoke failed output format")
        code = 0
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        print(json.dumps(error), flush=True)
    write(out / "summary.json", dict(run_tag=out.name, run_type=run["run_type"], state="completed" if code == 0 else "failed",
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run["logs"], error=error,
        completed_by_method={m: len(v) for m, v in records.items()}, worker_exits=exits, metrics=metrics,
        output_comparisons=len(comparisons), raw_results=str(out / "results"),
        worker_restarts=retry_attempts,
        measurement="One measurement per fixed task and method; two validation warmups per worker excluded. Sum of paired request times; prompt/image processing retained in total_seconds, vision/target prefill in prefill_seconds. Model load, warmups, parsing and artifact I/O outside model timer. Concurrent groups; method order rotated within the same physical pair.",
        failed_samples="All fixed test tasks retained, including wrong answers, format errors and length limits; infrastructure failures make the run incomplete. Output mismatches invalidate lossless comparison."))
    write(out/'live.json',dict(stage='completed' if code==0 else 'failed',at=now(),error=error,
        completed_by_method={m:len(v) for m,v in records.items()},expected_responses=run['budget']['measured_responses']))
    return code


def prepare(run_type, data_run, model_run, prerequisites, methods=None, benchmark='scienceqa', runner_check=None, start=True):
    from transformers import AutoProcessor
    from sdbench.runtime import prepare_messages
    dataset = json.loads((data_run / "summary.json").read_text())
    if not dataset.get("check_passed"):
        raise ValueError("Dataset must be validated")
    source = json.loads((model_run / "run.json").read_text())
    available = ("ar", "hivis", "hivis_vskip") if "hivis" in source["workers"] else METHODS
    methods = tuple(methods) if methods else available
    if len(methods)<2 or methods[0]!='ar' or len(set(methods))!=len(methods) or not set(methods)<=set(available):
        raise ValueError('Choose supported distinct methods with AR first')
    if benchmark!='scienceqa' and run_type=='formal':
        if runner_check is None:raise ValueError('New benchmark requires this runner GPU smoke')
        checked=json.loads((runner_check/'run.json').read_text())
        if not json.loads((runner_check/'summary.json').read_text()).get('check_passed') or not set(methods)<=set(checked['methods']):
            raise ValueError('Required methods were not accepted by runner smoke')
        for path,sha in checked['source_hashes'].items():
            if digest(ROOT/path)!=sha:raise ValueError('Validated runner source changed: '+path)
        prerequisites=[*prerequisites,runner_check]
    context = source["workers"]["custom_ar"]["max_context_tokens"] if "hivis" in source["workers"] else 16384
    if not json.loads((model_run / "summary.json").read_text()).get("check_passed"):
        raise ValueError("Model matrix must pass")
    data = Path(dataset["data_dir"])
    validation = json.loads((data / "validation-inputs.json").read_text())
    split = "test" if run_type == "formal" else "validation"
    inputs = json.loads((data / (split + "-inputs.json")).read_text())
    if run_type == "smoke":
        inputs = inputs[:8 if "hivis" in methods else 3]
    answers = {r['task_id'] if 'task_id' in r else "scienceqa-" + r["official_id"]: r["answer"] for r in json.loads((data / (split + "-scoring.json")).read_text())}
    out, run = archive(run_type, benchmark + ("-hivis-balanced-static-" if "hivis" in methods else "-balanced-static-") + str(len(inputs)), purpose="eval")
    for name in ("workers", "results"):
        directory(out / name, "# " + name + "\n\nFrozen worker settings or full raw outputs; warmup IDs are explicitly excluded from measured results.")
    processor = AutoProcessor.from_pretrained(str(ROOT / "models/Qwen2.5-VL-7B-Instruct"), local_files_only=True,
        use_fast=False, min_pixels=3136, max_pixels=262144)
    images, counts = {}, {}
    def request(row, suffix):
        messages = deepcopy(row["messages"])
        messages[-1]["content"][0]["text"] += final_line_reminder(row["allowed_values"])
        for block in messages[-1]["content"]:
            if block["type"] == "image":
                images[block["path"]] = digest(block["path"])
        r = validate_request(dict(request_id=row["task_id"] + suffix, task_id=row["task_id"],
            benchmark=row.get('benchmark',benchmark + '-' + split + '-stage2'), turn_id=0, messages=messages,
            generation={"max_new_tokens": 8192, "temperature": 0.0}))
        prepared, _ = prepare_messages(messages)
        text = processor.apply_chat_template(prepared, tokenize=False, add_generation_prompt=True)
        pictures = [b["image"] for m in prepared for b in m["content"] if b["type"] == "image"]
        processed = processor(text=[text], images=pictures, padding=False, truncation=False, return_tensors="pt")
        count = processed["input_ids"].shape[1]
        if count + 8192 + 7 > context:
            raise ValueError("Static input exceeds common reserved context; no truncation or substitution")
        counts[r["request_id"]] = dict(prompt_tokens=count, visual_tokens=int((processed["input_ids"] == 151655).sum()))
        return r
    requests = [request(row, "/measured") for row in inputs]
    warmups = [request(row, "/warmup") for row in validation[:2]]
    write(out / "requests.json", requests, exclusive=True)
    write(out / "warmups.json", warmups, exclusive=True)
    write(out / "input-counts.json", counts, exclusive=True)
    workers = {}
    for method in methods:
        config = deepcopy(source["workers"]["custom_ar" if method == "ar" else method])
        config["max_context_tokens"] = context
        workers[method] = config
        write(out / "workers" / (method + ".json"), config, exclusive=True)
    run.update(purpose="Measure fixed " + benchmark + " test100 " + "/".join(methods) + " with balanced paired-GPU orders" if run_type == "formal" else "Check the exact balanced static runner on independent validation examples before test inference",
        question="Does the selected multimodal SD checkpoint accelerate ordinary single-turn image QA under the common visible explanation protocol? This static result alone does not establish Agent transfer loss.",
        prerequisites=[str(p.absolute()) for p in prerequisites], data_source=str(data_run), dataset_manifest_sha256=digest(data / "manifest.json"),
        workers=workers, methods=list(methods), models=source["models"], seed=1234, allowed={r["task_id"]: r["allowed_values"] for r in inputs}, answers=answers,
        gpu_pairs=[source["gpu_pairs"][k] for k in ("native_ar", "custom_ar", methods[1])],
        benchmark=benchmark, development_policy=dataset.get('development_policy','Independent validation split of this dataset'),
        method_orders=[list(methods[i%len(methods):] + methods[:i%len(methods)]) for i in range(3)],
        allocation="Frozen input rank modulo 3; each task stays on the same physical pair for all methods. Each pair rotates method order, workers are serial within each pair.",
        reuse_resource_check=reuse_resource_identity(model_run, source["models"]),
        budget=dict(gpu_count=6, samples=len(inputs), measured_responses=len(methods) * len(inputs), warmup_responses=6*len(methods),
            repetitions=1, max_new_tokens=8192, max_context_tokens=context, common_max_prompt_tokens=context - 8192 - 7,
            maximum_worker_restarts=3 if run_type=='formal' else 0,retries_per_failed_request=1,
            request_timeout_seconds=None if run_type == "formal" else 1800, wall_clock_limit=None),
        acceptance="All fixed measured inputs generated by every selected method, successful final worker exits, exact paired outputs, complete raw records and structured timing/quality summary. Smoke additionally requires valid final syntax. Retries preserve completed rows and exclude failed attempts from performance metrics.",
        code_version=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / "scripts/multimodal_transfer/check_stage2_agent.py", ROOT / "repro/patches/MMSpec.patch", *(ROOT / "sdbench").rglob("*.py")]},
        input_hashes={**images, **{str(p): digest(p) for p in [data/'manifest.json',data/(split+'-inputs.json'),data/(split+'-scoring.json'),out / "requests.json", out / "warmups.json", out / "input-counts.json", *(out / "workers").glob("*.json")]}})
    write(out/'retries.json',dict(attempts=[]),exclusive=True)
    seal(out, run, [ROOT / "envs/qwen-msd/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    if not start:return out
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run["tmux_session"], logs=run["logs"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "execute"])
    p.add_argument("--run-type", choices=["smoke", "formal"], default="smoke")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--data-run", type=Path)
    p.add_argument("--model-run", type=Path)
    p.add_argument("--prerequisite", action="append", type=Path, default=[])
    p.add_argument('--methods',nargs='+')
    p.add_argument('--benchmark',default='scienceqa')
    p.add_argument('--runner-check',type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.run_type, a.data_run.absolute(), a.model_run.absolute(), a.prerequisite,a.methods,a.benchmark,
        a.runner_check.absolute() if a.runner_check else None) if a.action == "prepare" else execute(a.run_dir))
