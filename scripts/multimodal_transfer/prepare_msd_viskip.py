#!/usr/bin/env python3
"""Restore the pinned MMSpec MSD checkpoint selected for MSD and MSD+ViSkip."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, launch, seal
from scripts.multimodal_transfer.prepare_multimodal_stage2 import fetch
from scripts.reproduction import bootstrap_reproduction as bootstrap

REPO = "Cloudriver/MSD-Qwen2.5-VL-7B-Instruct"
REVISION = "20715f9fee2a1b309b1a0a949ca71b530631fbc2"
NAME = "MSD-Qwen2.5-VL-7B-Instruct"
EXPECTED_WEIGHT_SHA = "7abebece2d134db012c6c65a9a304b72a3dacb7dae859c1dc2bb60911973547f"


def fetch_weight(record, item, run, out):
    dest = ROOT / "models" / record["name"] / item["path"]
    if dest.exists():
        bootstrap.verify_model(dest.parent, [item])
        return {"file": item["path"], "state": "reused", "sha256": item["sha256"]}
    part = Path(run["tmp_dir"]) / record["name"] / item["path"]
    part.parent.mkdir(parents=True, exist_ok=True)
    if run.get("resume_from"):
        old_run = json.loads((Path(run["resume_from"]) / "run.json").read_text())
        old = Path(old_run["tmp_dir"]) / record["name"] / item["path"]
        for src, dst in [(old, part), (old.with_name(old.name + ".aria2"), part.with_name(part.name + ".aria2"))]:
            if src.is_symlink() or not src.is_file() or dst.exists():
                raise ValueError("Resume requires stopped regular partial/control files and fresh destinations")
        for src, dst in [(old, part), (old.with_name(old.name + ".aria2"), part.with_name(part.name + ".aria2"))]:
            src.rename(dst)
            src.symlink_to(os.path.relpath(dst, src.parent))
        write(out / "results/resume-map.json", {"from": str(old), "to": str(part)}, exclusive=True)
    url = f"https://huggingface.co/{record['repo_id']}/resolve/{record['revision']}/{item['path']}"
    command = ["aria2c", "--split=16", "--max-connection-per-server=16", "--min-split-size=1M",
        "--max-tries=3", "--retry-wait=10", "--connect-timeout=30", "--timeout=120",
        "--file-allocation=none", "--auto-file-renaming=false", "--allow-overwrite=false",
        "--continue=true", "--console-log-level=warn", "--summary-interval=60",
        "--download-result=hide", "--checksum=sha-256=" + item["sha256"],
        "--dir", str(part.parent), "--out", part.name, url]
    write(out / "results/download-command.json", {"command": command, "started_at": now()}, exclusive=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            # Never publish signed redirect URLs or credential-bearing proxy values.
            safe = re.sub(r"https?://[^\s]+", "<redacted-url>", line)
            for key, value in os.environ.items():
                if value and len(value) >= 6 and any(x in key.upper() for x in ("PROXY", "TOKEN", "PASSWORD", "SECRET", "API_KEY")):
                    safe = safe.replace(value, "<redacted-secret>")
            print(safe, end="", flush=True)
        code = child.wait()
    if code:
        raise RuntimeError(f"Resumable checkpoint download exited {code}; partial ranges preserved")
    if part.stat().st_size != item["size"] or digest(part) != item["sha256"]:
        raise ValueError("Checkpoint differs from frozen publisher SHA-256")
    if dest.exists():
        raise FileExistsError(dest)
    part.rename(dest)
    return {"file": item["path"], "state": "verified", "sha256": item["sha256"], "bytes": item["size"]}


def read_public(url, limit=2 << 20):
    with urllib.request.urlopen(url, timeout=30) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Metadata exceeds the bounded response size")
    return raw


def execute(out):
    run = json.loads((out / "run.json").read_text())
    code, error = 1, None
    try:
        for name, sha in run["source_hashes"].items():
            if digest(ROOT / name) != sha:
                raise ValueError("Frozen preparation source changed: " + name)
        record = run["model"]
        dest = ROOT / "models" / record["name"]
        if dest.exists() and not (dest / ".stage2-ownership.json").exists():
            raise ValueError("Refusing an unowned model directory")
        dest.mkdir(exist_ok=True)
        if not (dest / ".stage2-ownership.json").exists():
            write(dest / ".stage2-ownership.json", {"owner": "multimodal-stage2", "revision": REVISION,
                  "run": str(out)}, exclusive=True)
        receipts = []
        with (out / "results/operations.jsonl").open("x", buffering=1) as log:
            bootstrap._OPERATION_LOG = log
            for item in sorted(record["files"], key=lambda f: (f["path"] != "README.md", f["size"])):
                receipts.append(fetch_weight(record, item, run, out) if item["path"] == "pytorch_model.bin"
                                else fetch(record, item, {}, Path(run["tmp_dir"])))
                write(out / "live.json", {"state": "downloading", "files": receipts, "updated_at": now()})
            bootstrap.verify_model(dest, record["files"])
        write(out / "results/model.json", {"model": record, "files": receipts, "verified_at": now()}, exclusive=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        bootstrap._OPERATION_LOG = None
        write(out / "summary.json", {"run_tag": out.name, "run_type": "smoke", "exit_code": code,
            "state": "completed" if code == 0 else "failed", "check_passed": code == 0,
            "error": error, "finished_at": now(), "logs": run["logs"], "gpu_calls": 0,
            "model_calls": 0, "note": "Checkpoint integrity only; training lineage and native/SD correctness require separate checks."})
    return code


def prepare(resume_from=None):
    # Pin metadata before downloading any weight file. Small-file hashes are derived
    # from this immutable revision; large-file hashes use the Hub LFS metadata.
    if resume_from:
        resume_from = resume_from.resolve()
        previous = json.loads((resume_from / "summary.json").read_text())
        if previous.get("exit_code") is None or previous.get("state") != "failed":
            raise ValueError("Resume source must have a terminal failed record")
        metadata = json.loads((resume_from / "results/hub-metadata.json").read_text())
    else:
        metadata = json.loads(read_public(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"))
    if metadata["sha"] != REVISION:
        raise ValueError("Hub revision does not match the selected immutable model")
    files = []
    for item in metadata["siblings"]:
        name, size = item["rfilename"], item["size"]
        if "/" in name or name in (".", ".."):
            raise ValueError("Unexpected checkpoint path")
        sha = item.get("lfs", {}).get("sha256")
        if sha is None:
            raw = read_public(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}")
            if len(raw) != size:
                raise ValueError("Small-file metadata size mismatch")
            sha = hashlib.sha256(raw).hexdigest()
        files.append({"path": name, "size": size, "sha256": sha})
    if next(x for x in files if x["path"] == "pytorch_model.bin")["sha256"] != EXPECTED_WEIGHT_SHA:
        raise ValueError("Selected checkpoint weight SHA changed")
    out, run = archive("smoke", "msd-viskip-checkpoint-resume" if resume_from else "msd-viskip-checkpoint", purpose="other")
    directory(out / "results", "# MSD resource evidence\n\nImmutable Hub metadata, verified per-file receipts and operation commands; no inference results.")
    write(out / "results/hub-metadata.json", metadata, exclusive=True)
    run.update(purpose="Prepare the pinned MMSpec MSD checkpoint shared by MSD and MSD+ViSkip; preserve publisher attribution",
        model={"name": NAME, "repo_id": REPO, "revision": REVISION, "files": files},
        budget={"model_bytes": sum(x["size"] for x in files), "gpu_calls": 0, "model_calls": 0,
                "download_routes_per_file": 1, "attempts_per_segment": 3, "retry_wait_seconds": 10,
                "stall_timeout_seconds": 120, "formal_wall_clock_limit": None},
        source_hashes={name: digest(ROOT / name) for name in ["scripts/multimodal_transfer/prepare_msd_viskip.py",
            "scripts/multimodal_transfer/prepare_multimodal_stage2.py", "scripts/multimodal_transfer/stage2_runs.py", "scripts/reproduction/bootstrap_reproduction.py"]})
    if resume_from:
        run["resume_from"] = str(resume_from)
        run["diagnosis"] = "Existing partial contains 226902016 allocated bytes and valid aria2 ranges; a fresh 1MiB HTTP range probe returned 206 in 7.29 seconds. Resume with bounded transient-network retries and retained progress."
    seal(out, run, [sys.executable, "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    append_once(ROOT / "models/README.md", "- `MSD-Qwen2.5-VL-7B-Instruct/`: Cloudriver/MMSpec checkpoint at revision `" + REVISION
        + "`, shared by MSD and MSD+ViSkip. Integrity is recorded in [the resource run](../" + str(out.relative_to(ROOT))
        + "/README.md); this is a benchmark release, not an original-author Qwen2.5 checkpoint.")
    print(json.dumps({"run_dir": str(out), "tmux_session": run["tmux_session"], "logs": run["logs"]}), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.resume_from) if args.action == "prepare" else execute(args.run_dir.resolve()))
