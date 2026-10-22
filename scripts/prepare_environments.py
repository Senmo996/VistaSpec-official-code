"""Provision isolated inference environments; never install into the shared base."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    run_dir = Path(sys.argv[1]).resolve()
    run = json.loads((run_dir / "run.json").read_text())
    summary = {"run_tag": run["run_tag"], "run_type": run["run_type"],
               "status": "running", "environments": [], "log": run["log_path"]}
    env = os.environ.copy()
    env["PIP_CACHE_DIR"] = str(ROOT / "outputs/cache/pip")
    env["HF_HOME"] = str(ROOT / "outputs/cache/huggingface")
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    plans = [
        ("qwen-vispec", "/data4/zhuhengjie/.conda/vispyid/bin/python", True,
         [["transformers==4.51.3", "accelerate==1.6.0", "qwen-vl-utils==0.0.11",
           "safetensors==0.5.3", "shortuuid==1.0.13"]]),
        ("qwen-hivis", "/data4/zhuhengjie/.conda/vispyid/bin/python", True,
         [["transformers==4.54.0", "accelerate==1.9.0", "qwen-vl-utils==0.0.11",
           "safetensors==0.7.0", "shortuuid==1.0.13"]]),
        ("gemma", sys.executable, False,
         [["--index-url", "https://download.pytorch.org/whl/cu128", "torch==2.9.1", "torchvision==0.24.1"],
          ["-r", str(ROOT / "third_party/DeepSpec/requirements.txt"), "Pillow==11.3.0"]]),
    ]

    def save():
        temporary = run_dir / "summary.json.partial"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(run_dir / "summary.json")

    def execute(command, record, timeout=7200):
        record.setdefault("commands", []).append(command)
        save()
        print("COMMAND", json.dumps(command), flush=True)
        subprocess.run(command, check=True, cwd=ROOT, env=env, timeout=timeout)

    save()
    for name, base, inherited, installs in plans:
        path = ROOT / "envs" / name
        record = {"name": name, "status": "running", "base_python": base,
                  "inherits_readonly_site_packages": inherited, "path": str(path.relative_to(ROOT))}
        summary["environments"].append(record)
        save()
        try:
            if not (path / "bin/python").exists():
                execute([base, "-m", "venv", *(["--system-site-packages"] if inherited else []), str(path)], record, 180)
            python = str(path / "bin/python")
            for packages in installs:
                execute([python, "-m", "pip", "install", "--retries", "1", "--timeout", "60", *packages], record)
            execute([python, "-c", "import torch, transformers, torchvision, safetensors; print('VERSIONS',torch.__version__,transformers.__version__,torchvision.__version__,safetensors.__version__)"], record, 120)
            packages = subprocess.check_output([python, "-m", "pip", "freeze"], env=env, text=True, timeout=120)
            (run_dir / f"{name}-packages.txt").write_text(packages)
            record.update(status="passed", packages_sha256=hashlib.sha256(packages.encode()).hexdigest(),
                          packages_file=f"{name}-packages.txt")
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            print("FAILED", name, record["error"], flush=True)
        record["finished_at"] = datetime.now().astimezone().isoformat()
        save()
    failed = any(item["status"] != "passed" for item in summary["environments"])
    summary.update(status="failed" if failed else "passed", exit_code=int(failed),
                   finished_at=datetime.now().astimezone().isoformat())
    save()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
