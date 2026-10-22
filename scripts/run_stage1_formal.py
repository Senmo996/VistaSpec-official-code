#!/usr/bin/env python3
"""Prepare a frozen stage-one live-agent matrix, or run/resume its remaining cells."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sdbench.formal_run import prepare_run, run_prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="create immutable inputs and launch.sh; never starts a GPU")
    prepare.add_argument("--root", type=Path, default=ROOT)
    prepare.add_argument("--workers", type=Path, required=True,
                         help="explicit three-worker JSON with configuration-bound passed validation")
    prepare.add_argument("--swe-data", type=Path,
                         default=Path("outputs/data/swe-bench-verified/78f471bf655a-test-formal-v1-n200-seed42-v1"))
    prepare.add_argument("--interlv-data", type=Path,
                         default=Path("outputs/data/interlv-search/307187ff12ce-level2-formal-v2-n200-seed42-v1"))
    prepare.add_argument("--run-tag", default=None)
    prepare.add_argument("--run-type", choices=("formal", "smoke"), default="formal")
    prepare.add_argument("--total-seconds", type=float, required=True,
                         help="explicit cumulative wall budget, including reloads, waits and earlier launches")
    for command in ("run", "resume"):
        run = commands.add_parser(command, help="claim and execute the unchanged frozen plan")
        run.add_argument("--root", type=Path, default=ROOT)
        run.add_argument("--run-dir", type=Path, required=True)
        run.add_argument("--launch-id", default=None)
    args = parser.parse_args(argv)
    root = args.root.absolute()
    if args.command == "prepare":
        run_dir = prepare_run(root=root, workers_file=root / args.workers,
            datasets={"swe-bench-verified": root / args.swe_data, "interlv-level2": root / args.interlv_data},
            run_tag=args.run_tag or datetime.now().strftime("%Y%m%d-%H%M%S-stage1-live-agent"),
            run_type=args.run_type, total_seconds=args.total_seconds)
        summary = json.loads((run_dir / "summary.json").read_text())
        print(json.dumps({"run_directory": str(run_dir), "run_type": args.run_type,
                          "planned_task_methods": summary["counts"]["planned"],
                          "launcher": str(run_dir / "launch.sh"), "started": False}))
        return 0
    return run_prepared(root=root, run_dir=root / args.run_dir, launch_id=args.launch_id)


if __name__ == "__main__":
    raise SystemExit(main())
