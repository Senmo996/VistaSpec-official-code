"""Contracts for the local BALROG/SGLang client; no GPU or network required."""
import copy
import tempfile
import unittest
from pathlib import Path

from sdbench.balrog_sglang import build_chat_request, normalize_response, parse_action, play_episode


class BalrogSglangContracts(unittest.TestCase):
    def response(self, content="<|ACTION|>Move East<|END|>", finish="stop"):
        return {
            "id": "response-1", "model": "gemma",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": content,
                "reasoning_content": "There is open ground to the east."},
                "finish_reason": finish,
                "meta_info": {"spec_num_correct_drafts": 9,
                              "spec_num_proposed_drafts": 18,
                              "spec_verify_ct": 3, "completion_tokens": 12}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12},
        }

    def test_request_keeps_greedy_native_thinking_and_budget(self):
        messages = [{"role": "user", "content": "observation"}]
        got = build_chat_request(messages, "gemma")
        self.assertEqual(got["temperature"], 0)
        self.assertEqual(got["max_completion_tokens"], 2048)
        self.assertEqual(got["repetition_penalty"], 1.08)
        self.assertTrue(got["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(got["return_meta_info"])
        got["messages"][0]["content"] = "changed"
        self.assertEqual(messages[0]["content"], "observation")

    def test_valid_response_keeps_native_metrics_and_full_raw(self):
        raw = self.response()
        before = copy.deepcopy(raw)
        got = normalize_response(raw, 1.25, ["Move East", "Do"])
        self.assertEqual(got["action"], "Move East")
        self.assertEqual(got["completion_tokens"], 12)
        self.assertEqual(got["speculative"]["acceptance_rate_from_counts"], .5)
        self.assertEqual(got["reasoning"], before["choices"][0]["message"]["reasoning_content"])
        self.assertEqual(got["raw_response"], before)
        self.assertEqual(raw, before)

    def test_thinking_only_length_is_measured_without_action(self):
        raw = self.response(None, "length")
        raw["usage"]["completion_tokens"] = 2048
        got = normalize_response(raw, 10.0, ["Move East"])
        self.assertEqual(got["finish_reason"], "length")
        self.assertEqual(got["completion_tokens"], 2048)
        self.assertIsNone(got["action"])
        self.assertTrue(got["measurement_valid"])
        self.assertFalse(got["retry"])

    def test_zero_proposals_do_not_manufacture_acceptance(self):
        raw = self.response()
        raw["choices"][0]["meta_info"]["spec_num_proposed_drafts"] = 0
        raw["choices"][0]["meta_info"]["spec_num_correct_drafts"] = 0
        got = normalize_response(raw, .5, ["Move East"])
        self.assertIsNone(got["speculative"]["acceptance_rate_from_counts"])

    def test_missing_usage_is_unknown_not_zero(self):
        raw = self.response()
        raw.pop("usage")
        raw["choices"][0].pop("meta_info")
        got = normalize_response(raw, .5, ["Move East"])
        self.assertIsNone(got["completion_tokens"])
        self.assertFalse(got["measurement_valid"])

    def test_api_error_retains_payload(self):
        raw = {"error": {"message": "context exceeded"}}
        got = normalize_response(raw, .25, ["Move East"])
        self.assertEqual(got["status"], "error")
        self.assertEqual(got["raw_response"], raw)
        self.assertFalse(got["retry"])

    def test_action_is_not_taken_from_reasoning(self):
        raw = self.response("No valid action")
        raw["choices"][0]["message"]["reasoning_content"] = "<|ACTION|>Move East<|END|>"
        self.assertIsNone(normalize_response(raw, 1, ["Move East"])["action"])

    def test_multiple_actions_and_invalid_names_rejected(self):
        self.assertIsNone(parse_action("<|ACTION|>Move East<|END|><|ACTION|>Do<|END|>", ["Move East", "Do"]))
        self.assertIsNone(parse_action("<|ACTION|>Fly<|END|>", ["Move East"]))

    def test_nonfinite_time_and_invalid_counts_rejected(self):
        with self.assertRaises(ValueError):
            normalize_response(self.response(), float("nan"), ["Move East"])
        raw = self.response()
        raw["usage"]["completion_tokens"] = True
        with self.assertRaises(ValueError):
            normalize_response(raw, .1, ["Move East"])

    def test_repeated_game_actions_are_executed_and_all_metrics_retained(self):
        from PIL import Image
        class Env:
            language_action_space = ["Move East"]
            calls = 0
            def reset(self):
                return {"image": Image.new("RGB", (4, 4)), "text": {"long_term_context": "grass", "short_term_context": "healthy"}}
            def step(self, action):
                self.calls += 1
                return self.reset(), 0, False, {"player_pos": [self.calls, 0]}
            def get_stats(self):
                return {"score": 0}
        env = Env()
        payloads = []
        def infer(payload, actions):
            payloads.append(copy.deepcopy(payload))
            return normalize_response(self.response(), .5, actions)
        with tempfile.TemporaryDirectory() as directory:
            got = play_episode(env, infer, Path(directory), "gemma", "instructions", max_steps=2)
            self.assertEqual(env.calls, 2)
            self.assertEqual(got["completion_tokens"], 24)
            self.assertEqual(got["model_requests"], 2)
            self.assertEqual(len(list((Path(directory)/"images").glob("*.png"))), 3)
            self.assertEqual(len(payloads[1]["messages"]), 4)

    def test_length_stop_saves_metrics_and_does_not_execute_partial_action(self):
        from PIL import Image
        class Env:
            language_action_space = ["Move East"]
            def reset(self):
                return {"image": Image.new("RGB", (4, 4)), "text": {}}
            def step(self, action):
                raise AssertionError("Truncated response must not drive an action")
            def get_stats(self):
                return {}
        raw = self.response(None, "length")
        raw["usage"]["completion_tokens"] = 2048
        with tempfile.TemporaryDirectory() as directory:
            got = play_episode(Env(), lambda p,a: normalize_response(raw, 2, a), Path(directory), "gemma", "instructions")
            self.assertEqual(got["completion_tokens"], 2048)
            self.assertEqual(got["model_requests"], 1)
            self.assertEqual(got["termination"], "output_token_limit")


if __name__ == "__main__":
    unittest.main()
