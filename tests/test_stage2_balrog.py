"""Decision boundaries that can otherwise turn format/limit failures into success."""
from pathlib import Path
import tempfile
import unittest
from PIL import Image

from sdbench.stage2_balrog import run_episode


class FakeGame:
    def __init__(self, truncated=False):
        self.actions = []
        self.closed = False
        self.truncated = truncated
        self.observation = {"image": Image.new("RGB", (28, 28), "red"),
                            "text": {"visible": "red target"}, "mission": "reach red"}

    def open(self, key, seed):
        return self, self.observation, {"instructions": "Move to the target.", "actions": ["go forward"], "max_steps": 10}

    def step(self, action):
        self.actions.append(action)
        done = len(self.actions) == 2 or self.truncated
        return self.observation, float(done), done, self.truncated, {}

    def close(self):
        self.closed = True


class VisibleBalrogDriver(unittest.TestCase):
    def episode(self, directory, game, outputs):
        outputs = iter(outputs)
        def infer(request):
            text, reason = next(outputs)
            return {"response": {"request_id": request["request_id"], "output_text": text,
                "output_token_ids": [1, 2], "stop_reason": reason, "metadata": {}}, "cycles": []}
        return run_episode(sample={"task_id": "dev", "game": "fake", "seed": 1}, infer=infer,
            output_dir=Path(directory) / "episode", run_tag="unit", run_type="smoke", method="ar",
            max_turns=3, max_new_tokens=16, opener=game.open)

    def test_invalid_prose_never_executes_and_frozen_history_has_no_future_answer(self):
        valid = "Explanation: The target is ahead.\n<|FINAL|>go forward<|END|>"
        game = FakeGame()
        with tempfile.TemporaryDirectory() as d:
            result = self.episode(d, game, [("Maybe go forward", "eos"), (valid, "eos"), (valid, "eos")])
        self.assertEqual(game.actions, ["go forward", "go forward"])
        self.assertTrue(game.closed)
        self.assertTrue(result["summary"]["success"])
        self.assertEqual(result["summary"]["invalid_outputs"], 1)
        self.assertEqual([len(r["messages"]) for r in result["requests"]], [2, 4, 6])
        self.assertEqual(result["requests"][0]["messages"][-1]["role"], "user")
        self.assertNotIn("Maybe", str(result["requests"][0]))
        self.assertIn("Maybe go forward", str(result["requests"][1]))
        self.assertIn("No action was executed", str(result["requests"][1]))

    def test_length_stop_with_valid_final_is_not_executed(self):
        game = FakeGame()
        with tempfile.TemporaryDirectory() as d:
            result = self.episode(d, game, [("Explanation: ahead <|FINAL|>go forward<|END|>", "length")])
        self.assertEqual(game.actions, [])
        self.assertEqual(result["summary"]["termination"], "token_limit")
        self.assertFalse(result["summary"]["success"])

    def test_environment_truncation_cannot_be_counted_as_success(self):
        game = FakeGame(truncated=True)
        with tempfile.TemporaryDirectory() as d:
            result = self.episode(d, game, [("Explanation: ahead <|FINAL|>go forward<|END|>", "eos")])
        self.assertEqual(result["summary"]["termination"], "environment_limit")
        self.assertFalse(result["summary"]["success"])


if __name__ == "__main__":
    unittest.main()
