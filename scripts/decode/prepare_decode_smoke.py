#!/usr/bin/env python3
"""Archive a small decode matrix and its exact source/configuration before launch."""
from datetime import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.contracts import validate_request
from sdbench.agent import AGENT_CONTEXT_TOKENS, MAX_AGENT_OUTPUT_TOKENS


def load_fixed_requests(path):
    """Preserve caller observations; this mode executes no Agent tools."""
    path = Path(path).resolve(strict=True)
    with path.open("rb") as handle:
        raw = handle.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("fixed request file exceeds the 8 MiB smoke input budget")
    requests = [validate_request(json.loads(line)) for line in raw.decode("utf-8").split("\n")
                if line.strip()]
    if not 1 <= len(requests) <= 8:
        raise ValueError("fixed request smoke requires 1..8 requests")
    if len({request["request_id"] for request in requests}) != len(requests):
        raise ValueError("fixed request IDs must be unique")
    if any(request["generation"]["max_new_tokens"] > MAX_AGENT_OUTPUT_TOKENS for request in requests):
        raise ValueError(f"fixed request smoke allows at most {MAX_AGENT_OUTPUT_TOKENS} generated tokens per request")
    # Fail before creating an archive if escaped input contains invalid Unicode.
    json.dumps(requests, ensure_ascii=False).encode("utf-8")
    return requests, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                      "mode": "fixed_request_replay", "tools_executed": False}


def dump(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["gemma", "qwen", "all"], default="all")
    parser.add_argument("--run-type", choices=["smoke", "debug"], default="smoke")
    parser.add_argument("--gpu", default="GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7",
                        help="GPU UUID; defaults to the user-selected physical GPU 3")
    parser.add_argument("--qwen-dtype", choices=["bfloat16", "float32"],
                        help="Qwen AR/SD precision; defaults to verified float32")
    parser.add_argument("--qwen-max-pixels", type=int, choices=[131072, 262144],
                        help="Qwen image budget; use 131072 to match InterLV Agent, default 262144")
    parser.add_argument("--gemma-dtype", choices=["bfloat16", "float16", "float32"],
                        help="Gemma text/draft precision; defaults to verified float32")
    parser.add_argument("--gemma-vision-dtype", choices=["bfloat16", "float16", "float32"],
                        help="Gemma vision precision; defaults to verified bfloat16")
    parser.add_argument("--gemma-thinking", action="store_true",
                        help="Enable native Gemma thinking consistently for every Gemma worker")
    parser.add_argument("--gemma-native-tools", action="store_true",
                        help="Use native Gemma tool history for every Gemma worker; implies --gemma-thinking")
    parser.add_argument("--requests-jsonl", type=Path,
                        help="Replay 1..8 fixed full-history requests; no tool execution")
    parser.add_argument("--max-context-tokens", type=int, choices=[4096, 8192, AGENT_CONTEXT_TOKENS], default=4096)
    args = parser.parse_args()
    if args.gemma_native_tools and args.family == "qwen":
        parser.error("--gemma-native-tools only applies to --family gemma/all")
    if args.gemma_native_tools and args.requests_jsonl is None:
        parser.error("--gemma-native-tools requires --requests-jsonl with native tool declarations and history")
    if args.gemma_native_tools:
        args.gemma_thinking = True
    if args.family == "gemma" and args.qwen_dtype is not None:
        parser.error("--qwen-dtype only applies to --family qwen/all")
    if args.family == "gemma" and args.qwen_max_pixels is not None:
        parser.error("--qwen-max-pixels only applies to --family qwen/all")
    if args.family == "qwen" and args.gemma_dtype is not None:
        parser.error("--gemma-dtype only applies to --family gemma/all")
    if args.gemma_vision_dtype is not None and args.family == "qwen":
        parser.error("--gemma-vision-dtype only applies to --family gemma/all")
    if args.gemma_thinking and args.family == "qwen":
        parser.error("--gemma-thinking only applies to --family gemma/all")
    args.qwen_dtype = args.qwen_dtype or "float32"
    args.gemma_dtype = args.gemma_dtype or "float32"
    if args.gemma_vision_dtype not in (None, args.gemma_dtype, "bfloat16"):
        parser.error("Gemma vision dtype must match text or preserve bfloat16")
    gemma_vision_dtype = args.gemma_vision_dtype or "bfloat16"
    fixed_requests, request_source = (load_fixed_requests(args.requests_jsonl)
                                     if args.requests_jsonl else (None, None))
    if args.gemma_native_tools:
        from sdbench.gemma_agent import validate_tool_schemas
        from sdbench.backends.gemma import render_tool_observations
        for request in fixed_requests:
            validate_tool_schemas(request.get("tools"))
            render_tool_observations(request["messages"], native_tool_protocol=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    precision_suffix = "-fp32" if args.family in {"qwen", "all"} and args.qwen_dtype == "float32" else ""
    if args.family in {"gemma", "all"} and args.gemma_dtype in {"float16", "float32"}:
        precision = "fp16" if args.gemma_dtype == "float16" else "fp32"
        precision_suffix += f"-gemma-{precision}" if args.family == "all" else f"-{precision}"
        if gemma_vision_dtype != args.gemma_dtype:
            precision_suffix += "-vision-bf16"
    tag = f"{stamp}-{args.family}{precision_suffix}-decode-matrix"
    if args.gemma_thinking:
        tag += "-thinking"
    if args.gemma_native_tools:
        tag += "-native-tools"
    if fixed_requests is not None:
        tag += "-replay"
    launch = f"{stamp}-initial"
    relative = Path(f"outputs/experiments/{args.run_type}/decode-consistency/{tag}")
    directory = ROOT / relative
    directory.mkdir(parents=True, exist_ok=False)
    logs = Path(f"outputs/logs/eval/{args.run_type}")
    (ROOT / logs).mkdir(parents=True, exist_ok=True)
    prefix = str(logs / f"{tag}.{launch}")
    temporary = Path(f"outputs/tmp/{args.run_type}/{tag}")
    (ROOT / temporary).mkdir(parents=True, exist_ok=False)
    matrix = json.loads((ROOT / "configs/decode-matrix.json").read_text())
    if args.gemma_thinking:
        matrix["budget"]["total_seconds"] = min(matrix["budget"]["total_seconds"], 3600)
        matrix["budget"]["worker_seconds"] = min(matrix["budget"]["worker_seconds"], 600)
    workers = [w for w in matrix["workers"] if args.family == "all" or w["name"].startswith(args.family)]
    for worker in workers:
        worker["config"]["max_context_tokens"] = args.max_context_tokens
        if worker["name"].startswith("gemma"):
            worker["config"]["enable_thinking"] = args.gemma_thinking
            if args.gemma_native_tools:
                worker["config"]["native_tool_protocol"] = True
            else:
                worker["config"].pop("native_tool_protocol", None)
            worker["config"]["dtype"] = args.gemma_dtype
            worker["config"]["vision_dtype"] = gemma_vision_dtype
            worker["min_free_mib"] = 65000 if args.gemma_dtype == "float32" else 36000
        if worker["name"].startswith("qwen"):
            worker["config"]["dtype"] = args.qwen_dtype
            worker["config"]["max_pixels"] = args.qwen_max_pixels or 262144
            worker["min_free_mib"] = 65000 if args.qwen_dtype == "float32" else 24000
        worker["log"] = f"{prefix}.{worker['name']}.launcher.log"
        worker["status"] = f"{prefix}.{worker['name']}.status"
    image_a = str(ROOT / "third_party/MM-BrowseComp/MMBC_images/2.png")
    image_b = str(ROOT / "third_party/MM-BrowseComp/MMBC_images/4.png")
    def image(path):
        return {"type": "image", "image": path}
    def text(value):
        return {"type": "text", "text": value}
    histories = [
        [{"role": "user", "content": "Explain in two sentences why a Python function may return None unexpectedly."}],
        [{"role": "user", "content": [image(image_a), text("Describe the most visible object in this image in two sentences.")]}],
        [{"role": "user", "content": [image(image_a), text("We will compare visual observations.")]},
         {"role": "assistant", "content": "I will retain this image as the previous observation."},
         {"role": "tool", "name": "search", "content": "The next result contains a second image. Compare it with the earlier observation."},
         {"role": "user", "content": [image(image_b), text("Describe how the second image differs from the first.")]}],
    ]
    requests = [{"request_id": f"fixture-{name}", "benchmark": "decode-fixture",
                 "task_id": name, "turn_id": 1 if i == 2 else 0, "messages": history,
                 "generation": {"max_new_tokens": 32, "temperature": 0.0, "repetition_penalty": 1.0}}
                for i, (name, history) in enumerate(zip(("text", "single-image", "image-history"), histories))]
    if fixed_requests is not None:
        requests = fixed_requests
    request_fd = os.open(directory / "requests.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(request_fd, "w", encoding="utf-8") as handle:
        for request in requests:
            # Escape Unicode line separators for legacy JSONL readers using splitlines().
            handle.write(json.dumps(request, ensure_ascii=True) + "\n")
    hashes = {}
    for pattern in ("sdbench/**/*.py", "scripts/*.py", "configs/*.json"):
        for path in sorted(ROOT.glob(pattern)):
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    patches = {}
    for repo in ("DeepSpec", "ViSpec", "HiViS"):
        patch = subprocess.run(["git", "-C", str(ROOT / "third_party" / repo), "diff"],
                               text=True, capture_output=True, check=True).stdout
        if patch:
            filename = f"{repo}.patch"
            (directory / filename).write_text(patch)
            patches[repo] = filename
    command = [sys.executable, "scripts/decode/run_decode_matrix.py", str(relative)]
    run = {
        "run_tag": tag, "run_type": args.run_type, "launch_id": launch,
        "purpose": ("Real-weight greedy consistency on fixed requests; no tool execution or live Agent score"
                    if fixed_requests is not None else
                    "Real-weight greedy decode consistency and trace smoke; synthetic requests, not benchmark scores"),
        "created_at": datetime.now().astimezone().isoformat(), "command": command,
        "gpu_uuid": args.gpu, "workers": workers, "budget": matrix["budget"],
        "request_count": len(requests),
        "max_new_tokens_per_request": max(r["generation"]["max_new_tokens"] for r in requests),
        "request_source": request_source,
        "interaction_mode": "fixed_request_replay" if fixed_requests is not None else "synthetic_fixture",
        "temporary_directory": str(temporary), "source_sha256": hashes, "upstream_patches": patches,
        "model_manifest": "models/manifest.json", "repository_manifest": "third_party/manifest.json",
        "environment_summary": "outputs/experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/summary.json",
        "plan": "git:93e419b:docs/research/unified-sd-implementation-plan.md",
        "launcher_log": prefix + ".launcher.log", "status_file": prefix + ".status",
        "wait_log": prefix + ".wait.log",
        "tmux_session": f"decode-{tag}", "seed": None,
        "precision_scope": {
            "gemma": args.gemma_dtype if args.family in {"gemma", "all"} else None,
            "gemma_vision": gemma_vision_dtype if args.family in {"gemma", "all"} else None,
            "qwen": args.qwen_dtype if args.family in {"qwen", "all"} else None,
            "purpose": "Explicit precision correctness smoke; not performance evidence",
        },
        "acceptance": "All workers exit zero; all expected requests present; valid trace and exact AR/SD token/stopping/processor metadata equality",
    }
    dump(directory / "run.json", run)
    input_scope = ("固定完整请求回放，不执行工具，也不代表真实Agent端到端评测。"
                   if fixed_requests is not None else "输入为工程fixture，不能作为benchmark成绩。")
    (directory / "README.md").write_text(
        f"# {tag}\n\n真实权重解码检查，类型 `{args.run_type}`。{input_scope}\n\n"
        "入口：[配置](run.json)、[请求](requests.jsonl)。各 worker 配置由运行器保存；存在上游修改时同层保存 patch。\n"
        "执行后 `results/` 保存逐请求 JSONL，`summary.json` 保存一致性核对；日志与状态路径见配置。\n")
    launcher = ["bash", "scripts/launch_job.sh", tag, run["status_file"], *command]
    shell = "exec " + shlex.join(launcher) + " > " + shlex.quote(run["launcher_log"]) + " 2>&1"
    print(json.dumps({"run_dir": str(relative), "run_tag": tag, "tmux_session": run["tmux_session"],
                      "launch_command": shlex.join(["tmux", "new-session", "-d", "-s", run["tmux_session"],
                                                   "-c", str(ROOT), "bash", "-C", "-c", shell])},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
