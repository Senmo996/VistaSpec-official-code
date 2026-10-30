#!/usr/bin/env python3
"""Archive the finite, no-GPU stage-two protocol and replay checks."""
import argparse
import json
from pathlib import Path
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, launch, seal


def execute(out):
    run = json.loads((out / "run.json").read_text())
    error, result, code = None, None, 1
    try:
        for path, expected in run["source_hashes"].items():
            if digest(ROOT / path) != expected:
                raise ValueError("Frozen check source changed: " + path)
        suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_multimodal_stage2")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        code = 0 if result.wasSuccessful() and result.testsRun > 0 and not result.skipped else 1
    except BaseException as exc:
        traceback.print_exc()
        error = {"type": type(exc).__name__, "message": str(exc)}
    write(out / "summary.json", {"run_tag": out.name, "run_type": "smoke",
        "state": "completed" if code == 0 else "failed", "check_passed": code == 0,
        "exit_code": code, "finished_at": now(), "logs": run["logs"], "error": error,
        "tests_run": result.testsRun if result else 0,
        "failures": len(result.failures) if result else None,
        "errors": len(result.errors) if result else None,
        "skipped": len(result.skipped) if result else None,
        "gpu_calls": 0, "model_calls": 0,
        "scope": "Output parser, prefix/ablation controls and private scoring-field isolation; not a real-model or capacity check."})
    return code


def prepare():
    out, run = archive("smoke", "visible-protocol-and-replay", purpose="eval")
    run.update(purpose="Validate the second experiment's visible explanation/final-action execution boundary and frozen replay controls",
        budget={"gpu_calls": 0, "model_calls": 0, "automatic_retries": 0},
        source_hashes={name: digest(ROOT / name) for name in [
            "scripts/multimodal_transfer/check_multimodal_stage2.py", "scripts/multimodal_transfer/stage2_runs.py", "scripts/common/alfworld_runs.py",
            "sdbench/multimodal_stage2.py", "tests/test_multimodal_stage2.py"]})
    seal(out, run, [sys.executable, "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    print(json.dumps({"run_dir": str(out), "tmux_session": run["tmux_session"], "logs": run["logs"]}))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare() if args.action == "prepare" else execute(args.run_dir.resolve()))
