"""Download pinned resources and verify shared model files without modifying them."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "outputs/cache/huggingface"))
from huggingface_hub import HfApi, snapshot_download


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    run_dir = Path(sys.argv[1]).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    api = HfApi()
    model_manifest = {
        "status": "preparing", "download_authorized": True,
        "plan": "git:93e419b:docs/research/unified-sd-implementation-plan.md", "models": [],
    }
    repository_manifest = {
        "status": "preparing", "download_authorized": True, "repositories": [],
    }
    summary = {"run_tag": run["run_tag"], "run_type": run["run_type"], "status": "running",
               "resources": [], "log": run["log_path"]}
    free_start = shutil.disk_usage(ROOT).free
    max_bytes = config["max_new_disk_gib"] * 1024**3
    if free_start < max_bytes + 10 * 1024**3:
        raise RuntimeError("Not enough free disk for configured resource budget plus reserve")

    def persist():
        save(ROOT / "models/manifest.json", model_manifest)
        save(ROOT / "third_party/manifest.json", repository_manifest)
        save(run_dir / "summary.json", summary)

    def execute(item, operation):
        record = {"name": item["name"], "status": "running"}
        summary["resources"].append(record)
        persist()
        for attempt in range(1, config["attempts_per_resource"] + 1):
            record["attempt"] = attempt
            print(f"RESOURCE {item['name']} attempt={attempt}", flush=True)
            try:
                if free_start - shutil.disk_usage(ROOT).free > max_bytes:
                    raise RuntimeError("Resource disk budget exceeded")
                operation(item)
                record["status"] = "passed"
                record["finished_at"] = datetime.now().astimezone().isoformat()
                persist()
                return
            except Exception as error:
                record["status"] = "failed"
                record.setdefault("errors", []).append({"type": type(error).__name__, "message": str(error)})
                print(f"FAILED {item['name']}: {type(error).__name__}: {error}", flush=True)
                persist()
                if attempt < config["attempts_per_resource"]:
                    time.sleep(5)

    def repository(item):
        path = ROOT / "third_party" / item["name"]
        if not path.exists():
            subprocess.run(["git", "clone", "--depth", "1", item["url"], str(path)], check=True, timeout=300)
        if not (path / ".git").is_dir():
            raise RuntimeError(f"Existing path is not a Git checkout: {path}")
        remote = subprocess.check_output(["git", "-C", str(path), "remote", "get-url", "origin"], text=True).strip()
        if remote != item["url"]:
            raise RuntimeError(f"Existing checkout remote mismatch: {item['name']}")
        if item.get("commit"):
            current = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
            if current != item["commit"]:
                subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", "origin", item["commit"]], check=True, timeout=300)
                subprocess.run(["git", "-C", str(path), "checkout", "--detach", item["commit"]], check=True)
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        repository_manifest["repositories"].append({**item, "commit": commit, "local_path": str(path.relative_to(ROOT)), "status": "ready"})

    def model(item):
        info = api.model_info(item["repo_id"], revision=item["revision"], files_metadata=True)
        path = ROOT / "models" / item["name"]
        if item.get("source"):
            source = Path(item["source"])
            if not source.is_dir():
                raise FileNotFoundError(source)
            if path.exists() or path.is_symlink():
                if path.resolve() != source.resolve():
                    raise RuntimeError(f"Refusing to replace {path}")
            else:
                path.symlink_to(source, target_is_directory=True)
        else:
            snapshot_download(item["repo_id"], revision=info.sha, local_dir=str(path), max_workers=4)
        verified = []
        for entry in info.siblings:
            file_path = path / entry.rfilename
            if not file_path.is_file():
                raise FileNotFoundError(file_path)
            if entry.size is not None and file_path.stat().st_size != entry.size:
                raise RuntimeError(f"Size mismatch: {file_path}")
            expected = getattr(entry.lfs, "sha256", None) if entry.lfs else None
            actual = checksum(file_path)
            if expected and actual != expected:
                raise RuntimeError(f"SHA256 mismatch: {file_path}")
            verified.append({"path": entry.rfilename, "size": file_path.stat().st_size,
                             "sha256": actual, "upstream_sha256": expected})
            print(f"VERIFIED {item['name']}/{entry.rfilename}", flush=True)
        model_manifest["models"].append({
            **item, "revision": info.sha, "local_path": str(path.relative_to(ROOT)),
            "status": "verified", "files": verified, "reused": bool(item.get("source")),
        })

    persist()
    for item in config["repositories"]:
        execute(item, repository)
    for item in config["reuse"]:
        execute(item, model)
    for item in config["download"]:
        execute(item, model)
    failed = [r["name"] for r in summary["resources"] if r["status"] != "passed"]
    summary.update(status="failed" if failed else "passed", exit_code=1 if failed else 0,
                   failed_resources=failed, finished_at=datetime.now().astimezone().isoformat())
    model_manifest["status"] = "partial" if len(model_manifest["models"]) != len(config["reuse"]) + len(config["download"]) else "verified"
    repository_manifest["status"] = "partial" if len(repository_manifest["repositories"]) != len(config["repositories"]) else "ready"
    persist()
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
