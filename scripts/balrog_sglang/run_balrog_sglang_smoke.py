#!/usr/bin/env python3
"""Execute the recorded, bounded Crafter/SGLang smoke (no server auto-start)."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/BALROG"))

from sdbench.balrog_sglang import play_episode, request_once


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "run.json").read_text())
    if run["run_type"] != "smoke" or run["budget"]["max_steps"] > 8:
        raise ValueError("Only the recorded finite smoke is authorized by this entrypoint")
    import crafter
    from balrog.environments.crafter import CrafterLanguageWrapper, get_instruction_prompt
    config = run["config"]
    env = CrafterLanguageWrapper(
        crafter.Env(seed=config["seed"], size=(256, 256), area=(64, 64), view=(9, 9)),
        task="default", max_episode_steps=run["budget"]["max_steps"])
    try:
        result = play_episode(
            env, lambda payload, actions: request_once(config["base_url"], payload, actions),
            args.run_dir / "results/trajectory", config["model"], get_instruction_prompt(),
            seed=config["seed"], max_steps=run["budget"]["max_steps"])
        result.update({"run_tag": run["run_tag"], "run_type": "smoke",
                       "finished_at": datetime.now().astimezone().isoformat(),
                       "exit_code": 0 if result["termination"] != "model_or_transport_error" else 1})
        result["check_passed"] = (result["measured_responses"] == result["model_requests"]
                                  and result["environment_steps"] > 0
                                  and result["state_changes_observed"] > 0)
        (args.run_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        return result["exit_code"]
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
