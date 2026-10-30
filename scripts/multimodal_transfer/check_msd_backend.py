#!/usr/bin/env python3
"""Archive and run a finite FP32 Qwen/MSD/ViSkip GPU correctness matrix."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, launch, seal
from scripts.reproduction.bootstrap_reproduction import verify_model
from sdbench.client import StreamWorkerClient
from sdbench.contracts import validate_request
from sdbench.multimodal_stage2 import OUTPUT_INSTRUCTION, parse_visible_answer
from sdbench.runner import compare_matrix

PIN = "290486861eabd746075ca776adb66175636c1fc0"
TARGET = "Qwen2.5-VL-7B-Instruct"
DRAFT = "MSD-Qwen2.5-VL-7B-Instruct"


def file_identity(path):
    info = path.stat()
    return {"device": info.st_dev, "inode": info.st_ino, "size": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def reuse_resource_identity(previous, models):
    """Reuse an actual hash receipt only while every file has stayed unchanged.

    The previous GPU smoke may fail decoding after its resource phase passed.
    That does not invalidate its completed SHA checks. File creation/change times
    must predate that receipt, and the next launch checks the frozen identities.
    """
    receipt_path = previous / "results/resources.json"
    receipt = json.loads(receipt_path.read_text())
    checked_ns = int(datetime.fromisoformat(receipt["at"]).timestamp() * 1_000_000_000)
    identities = {}
    for model in models:
        match = next((r for r in receipt["models"] if r["name"] == model["name"]), None)
        if not match or not match.get("sha256_verified") or match["revision"] != model["revision"]:
            raise ValueError("Prior resource receipt does not cover the selected model")
        prior_run = json.loads((previous / "run.json").read_text())
        prior_model = next(r for r in prior_run["models"] if r["name"] == model["name"])
        if prior_model["files"] != model["files"]:
            raise ValueError("Model file manifest changed since verification")
        for item in model["files"]:
            path = ROOT / "models" / model["name"] / item["path"]
            identity = file_identity(path)
            if identity["size"] != item["size"] or max(identity["ctime_ns"], identity["mtime_ns"]) > checked_ns:
                raise ValueError("Model file was changed after the completed hash check: " + str(path))
            identities[str(path)] = identity
    return {"receipt": str(receipt_path), "receipt_sha256": digest(receipt_path),
            "files": identities, "rule": "same pinned manifest; all file creation/change times predate verified receipt; identities unchanged at launch"}


def wait_resource(path, out):
    while True:
        state = json.loads((path / "summary.json").read_text())
        if state.get("exit_code") is not None:
            if state["exit_code"] or not state.get("check_passed"):
                raise ValueError("Prerequisite failed: " + str(path))
            return
        write(out / "live.json", {"stage": "waiting_resource", "resource": str(path), "at": now()})
        print("Waiting for pinned MSD checkpoint:", now(), flush=True)
        time.sleep(15)


def execute(out):
    run = json.loads((out / "run.json").read_text())
    code, error, comparison, protocol = 1, None, None, []
    records, exits = {}, {}
    try:
        for path, sha in run["source_hashes"].items():
            if digest(ROOT / path) != sha:
                raise ValueError("Frozen source changed: " + path)
        for path, sha in run["input_hashes"].items():
            if digest(out / path) != sha:
                raise ValueError("Frozen input changed: " + path)
        repo = ROOT / "third_party/MMSpec"
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        diff = subprocess.run(["git", "-C", str(repo), "diff", "--binary", "HEAD"], capture_output=True, check=True).stdout
        if head != PIN or diff != (ROOT / "repro/patches/MMSpec.patch").read_bytes():
            raise ValueError("MMSpec source differs from pinned patch")
        for path in run["prerequisites"]:
            wait_resource(Path(path), out)
        write(out / "live.json", {"stage": "verifying_weights", "at": now()})
        verified = []
        reuse = run.get("reuse_resource_check")
        if reuse:
            if digest(Path(reuse["receipt"])) != reuse["receipt_sha256"]:
                raise ValueError("Prior resource receipt changed")
            for path, identity in reuse["files"].items():
                if file_identity(Path(path)) != identity:
                    raise ValueError("Model file identity changed; a fresh hash check is required: " + path)
        for model in run["models"]:
            if not reuse:
                verify_model(ROOT / "models" / model["name"], model["files"])
            verified.append({"name": model["name"], "revision": model["revision"], "sha256_verified": True})
        write(out / "results/resources.json", {"models": verified, "source_commit": head,
              "patch_sha256": digest(ROOT / "repro/patches/MMSpec.patch"), "at": now(),
              "reuse": reuse, "files": {str(ROOT / "models" / m["name"] / f["path"]):
                  file_identity(ROOT / "models" / m["name"] / f["path"]) for m in run["models"] for f in m["files"]}}, exclusive=True)
        requests = [json.loads(s) for s in (out / "requests.jsonl").read_text().splitlines()]

        def worker(name):
            gpu = run["gpus"][name]
            usage = subprocess.run(["nvidia-smi", "-i", ",".join(run.get("gpu_pairs", {}).get(name, [gpu])), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, check=True).stdout.strip()
            if any(int(value) > 500 for value in usage.splitlines()):
                raise ValueError("Selected diagnostic GPU is occupied: " + gpu)
            prefix = run["logs"]["launcher"].removesuffix(".launcher.log") + "." + name
            records[name] = []
            client = StreamWorkerClient(python="envs/qwen-msd/bin/python", config=out / "workers" / (name + ".json"),
                gpu_uuid=gpu, log_path=prefix + ".worker.log", output_path=out / "results" / (name + ".jsonl"),
                cwd=ROOT, request_timeout=1200, shutdown_timeout=60,
                gpu_uuids=run.get("gpu_pairs", {}).get(name))
            try:
                with client:
                    for request in requests:
                        row = client.send(request)
                        records[name].append(row)
                        print(json.dumps({"worker": name, "request": request["request_id"],
                            "status": row["response"]["status"], "tokens": len(row["response"]["output_token_ids"])}), flush=True)
                exits[name] = client.returncode
            finally:
                write(out / "results" / (name + "-exit.json"), {"exit_code": client.returncode, "finished_at": now()}, exclusive=True)
            return name

        write(out / "live.json", {"stage": "gpu_matrix", "at": now()})
        failures = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(worker, name): name for name in run["workers"]}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    failures.append({"worker": futures[future], "type": type(exc).__name__, "message": str(exc)})
        if failures:
            write(out / "results/worker-failures.json", failures, exclusive=True)
            raise RuntimeError("One or more GPU workers failed; original evidence retained")
        comparison = compare_matrix(requests, records,
            {"custom_ar": "native_ar", "msd": "custom_ar", "msd_vskip": "custom_ar"}, worker_configs=run["workers"])
        write(out / "results/comparison.json", comparison, exclusive=True)
        for name, rows in records.items():
            row = next(r["response"] for r in rows if r["response"]["request_id"] == "visible-protocol")
            try:
                answer = parse_visible_answer(row["output_text"], ["red", "blue"])
                protocol.append({"worker": name, "final": answer.final, "explanation": answer.explanation,
                                 "stop_reason": row["stop_reason"], "correct": answer.final == "red"})
            except ValueError as exc:
                protocol.append({"worker": name, "correct": False, "parse_error": str(exc),
                                 "stop_reason": row["stop_reason"]})
        write(out / "results/protocol.json", protocol, exclusive=True)
        if not comparison["passed"] or any(v != 0 for v in exits.values()) or not all(r["correct"] for r in protocol):
            raise ValueError("Output, protocol or worker-exit acceptance failed")
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {"type": type(exc).__name__, "message": str(exc)}
    write(out / "summary.json", {"run_tag": out.name, "run_type": "smoke", "state": "completed" if code == 0 else "failed",
        "check_passed": code == 0, "exit_code": code, "finished_at": now(), "logs": run["logs"],
        "responses": sum(map(len, records.values())), "worker_exits": exits, "comparison": comparison,
        "protocol": protocol, "error": error,
        "scope": "FP32 short fixed-input correctness, including image history and visible final parsing; not formal performance or full Agent/context capacity."})
    return code


def prepare(resource_run, cpu_run, reuse_resource_run=None, paired=False):
    from PIL import Image, ImageDraw
    cpu_summary = json.loads((cpu_run / "summary.json").read_text())
    if not cpu_summary.get("check_passed") or cpu_summary.get("exit_code") != 0 or cpu_summary.get("skipped"):
        raise ValueError("Requires completed no-skip CPU inference checks")
    target = next(x for x in json.loads((ROOT / "models/manifest.json").read_text())["models"] if x["name"] == TARGET)
    draft = json.loads((resource_run / "run.json").read_text())["model"]
    out, run = archive("smoke", "msd-viskip-paired-gpu-matrix" if paired else "msd-viskip-fp32-gpu-matrix", purpose="eval")
    for path, content in [("results", "Worker responses/traces, checkpoint receipts, parsed values and output comparisons."),
                          ("workers", "Frozen per-method settings; identical FP32 target, processor and stopping."),
                          ("inputs", "Synthetic development images, not benchmark or formal samples.")]:
        directory(out / path, "# " + path + "\n\n" + content)
    for name, color, shape, size in [("red", "red", "square", (224, 224)), ("blue", "blue", "circle", (280, 224))]:
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        if shape == "square":
            draw.rectangle((40, 40, 184, 184), fill=color)
        else:
            draw.ellipse((60, 30, 220, 190), fill=color)
        image.save(out / "inputs" / (name + ".png"))
    def message(color, text):
        return {"role": "user", "content": [{"type": "image", "path": str(out / "inputs" / (color + ".png"))}, {"type": "text", "text": text}]}
    requests = []
    for name, messages, budget in [
        ("text", [{"role": "user", "content": "Explain briefly why 2 plus 3 equals 5."}], 64),
        ("single-image", [message("red", "Describe the shape and color in one sentence.")], 64),
        ("image-history", [message("red", "Remember this first image."), {"role": "assistant", "content": "I will compare the next image with this one."},
                           message("blue", "How do the two images differ? Answer briefly.")], 64),
        ("visible-protocol", [{"role": "system", "content": OUTPUT_INSTRUCTION},
                              message("red", "What color is the central shape? Allowed final values: red, blue.")], 128)]:
        requests.append(validate_request({"request_id": name, "benchmark": "stage2-development-fixture", "task_id": name,
            "turn_id": 1 if name == "image-history" else 0, "messages": messages,
            "generation": {"max_new_tokens": budget, "temperature": 0.0, "repetition_penalty": 1.0}}))
    with (out / "requests.jsonl").open("x") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    workers = {}
    for name, backend, method in [("native_ar", "qwen-msd-native", "ar"), ("custom_ar", "qwen-msd", "ar"),
                                  ("msd", "qwen-msd", "msd"), ("msd_vskip", "qwen-msd", "msd_vskip")]:
        config = dict(backend=backend, method=method, model_id="Qwen/Qwen2.5-VL-7B-Instruct",
            target_path=str(ROOT / "models" / TARGET), target_revision=target["revision"],
            draft_path=str(ROOT / "models" / DRAFT), draft_revision=draft["revision"],
            device="cuda:0", dtype="float32", attention="eager", max_context_tokens=4096,
            min_pixels=3136, max_pixels=262144, total_token=59, depth=5, top_k=10,
            visual_attn_threshold=0.35, visual_probe_interval=1)
        workers[name] = config
        if paired:
            config["target_split_layer"] = 8
        write(out / "workers" / (name + ".json"), config, exclusive=True)
    gpu_rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.splitlines()
    ids = {int(row.split(",")[0]): row.split(",")[1].strip() for row in gpu_rows}
    run.update(purpose="Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests",
        prerequisites=[str(cpu_run), str(resource_run)], models=[target, draft], workers=workers,
        gpus={name: ids[index] for name, index in zip(workers, [0, 2, 4, 6])}, seed=1234,
        budget={"responses": 16, "max_new_tokens_per_request": 128, "gpu_count": 4, "automatic_retries": 0,
                "diagnostic_request_timeout_seconds": 1200, "formal_wall_clock_limit": None},
        acceptance="16 successful responses, 12 exact AR pairings, valid/correct visible finals and all worker exit codes 0",
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [
            *(ROOT / "sdbench").rglob("*.py"), ROOT / "scripts/multimodal_transfer/check_msd_backend.py", ROOT / "repro/patches/MMSpec.patch"]},
        input_hashes={str(p.relative_to(out)): digest(p) for p in [out / "requests.jsonl", *(out / "inputs").glob("*.png"), *(out / "workers").glob("*.json")]})
    if reuse_resource_run:
        run["reuse_resource_check"] = reuse_resource_identity(reuse_resource_run, [target, draft])
    if paired:
        run["gpu_pairs"] = {name: [ids[i], ids[i + 1]] for name, i in zip(workers, [0, 2, 4, 6])}
        run["budget"]["gpu_count"] = 8
    seal(out, run, [ROOT / "envs/qwen-msd/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    print(json.dumps({"run_dir": str(out), "tmux_session": run["tmux_session"], "logs": run["logs"], "gpus": run["gpus"]}), flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "execute"])
    p.add_argument("--resource-run", type=Path)
    p.add_argument("--cpu-run", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--reuse-resource-run", type=Path)
    p.add_argument("--paired", action="store_true")
    a = p.parse_args()
    raise SystemExit(prepare(a.resource_run.resolve(), a.cpu_run.resolve(), a.reuse_resource_run.resolve() if a.reuse_resource_run else None, a.paired)
                     if a.action == "prepare" else execute(a.run_dir.resolve()))
