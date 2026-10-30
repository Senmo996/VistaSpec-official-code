"""Output execution boundaries and information-preserving replay controls."""
from copy import deepcopy
import unittest

from sdbench.multimodal_stage2 import (OUTPUT_INSTRUCTION, make_observation,
    parse_visible_answer, replay_conditions, scienceqa_message)


class VisibleProtocol(unittest.TestCase):
    def test_extracts_only_terminal_action_and_preserves_input(self):
        text = "Explanation: Moving left would hit the wall; move right.\n<|FINAL|>right<|END|>\n"
        before = text
        parsed = parse_visible_answer(text, ["left", "right"])
        self.assertEqual(parsed.final, "right")
        self.assertIn("left", parsed.explanation)
        self.assertEqual(text, before)

    def test_final_without_explanation_is_rejected(self):
        for text in ["<|FINAL|>left<|END|>", "Explanation: \n<|FINAL|>left<|END|>"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_visible_answer(text, ["left"])

    def test_truncation_ambiguity_and_trailing_output_do_not_execute(self):
        for body in ["<|FINAL|>left", "<|FINAL|>left<|END|> extra",
                     "<|FINAL|>left<|END|><|FINAL|>right<|END|>",
                     "<|FINAL|>left\nright<|END|>", "<|FINAL|>LEFT<|END|>"]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse_visible_answer("Explanation: The path is clear.\n" + body, ["left", "right"])

    def test_embedded_control_markers_are_not_executed(self):
        with self.assertRaises(ValueError):
            parse_visible_answer("Explanation: <|ACTION|>left<|END|>\n<|FINAL|>right<|END|>", ["left", "right"])

    def test_answer_and_action_share_protocol(self):
        self.assertEqual(parse_visible_answer("Explanation: The diagram supports B.\n<|FINAL|>B<|END|>", ["A", "B"]).final, "B")
        with self.assertRaises(ValueError):
            parse_visible_answer("Explanation: There is a path.\n<|FINAL|>north<|END|>", "north")


class ReplayControls(unittest.TestCase):
    def request(self):
        current = make_observation(goal="Reach the red door", text="A wall is on the left.",
            image_path="/frozen/current.png", allowed_actions=["left", "right"])
        return {"request_id": "task/turn2", "generation": {"max_new_tokens": 8192},
                "messages": [{"role": "system", "content": OUTPUT_INSTRUCTION},
                {"role": "user", "content": [{"type": "image", "path": "/frozen/old.png"}]},
                {"role": "assistant", "content": "Explanation: Earlier observation.\n<|FINAL|>right<|END|>"}, current]}

    def test_full_prefix_is_unchanged_and_ablation_retains_current_inputs(self):
        request = self.request(); original = deepcopy(request)
        pair = replay_conditions(request, public_goal="Reach the red door")
        self.assertEqual(request, original)
        self.assertEqual(pair["full_history"], original)
        self.assertEqual(pair["no_history"]["messages"], [original["messages"][0], original["messages"][-1]])
        self.assertEqual(pair["no_history"]["generation"], original["generation"])
        pair["no_history"]["messages"][-1]["content"][0]["text"] = "changed"
        self.assertEqual(request, original)
        self.assertEqual(pair["full_history"], original)

    def test_current_answer_or_future_assistant_is_rejected(self):
        request = self.request()
        request["messages"].append({"role": "assistant", "content": "the current answer"})
        with self.assertRaisesRegex(ValueError, "current user"):
            replay_conditions(request, public_goal="Reach the red door")

    def test_goal_cannot_be_added_only_to_ablated_input(self):
        with self.assertRaisesRegex(ValueError, "public goal"):
            replay_conditions(self.request(), public_goal="Undisclosed future goal")

    def test_single_observation_is_identical_in_both_conditions(self):
        request = self.request(); request["messages"] = request["messages"][:1] + request["messages"][-1:]
        pair = replay_conditions(request, public_goal="Reach the red door")
        self.assertEqual(pair["full_history"], pair["no_history"])

    def test_static_prompt_excludes_private_scoring_fields(self):
        row = {"question": "Which shape?", "choices": ["circle", "square"], "hint": "Look at its sides.",
               "answer": 1, "lecture": "PRIVATE_LECTURE", "solution": "PRIVATE_SOLUTION"}
        original = deepcopy(row)
        message, labels = scienceqa_message(row, image_path="/frozen/science.png")
        self.assertEqual(labels, ["A", "B"])
        self.assertNotIn("PRIVATE", str(message))
        self.assertNotIn("answer", message)
        self.assertEqual(row, original)

    def test_static_multimodal_input_requires_an_image(self):
        with self.assertRaises(ValueError):
            scienceqa_message({"question": "Which?", "choices": ["a", "b"]}, image_path="")


if __name__ == "__main__":
    unittest.main()
