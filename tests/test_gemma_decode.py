import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "run in a model environment with PyTorch")
class GemmaDecodeTest(unittest.TestCase):
    def setUp(self):
        import torch
        from sdbench.backends.gemma_decode import decode_greedy
        self.torch = torch
        self.decode = decode_greedy

        class Cache:
            def __init__(self):
                self.length = 0

            def crop(self, length):
                self.length = length

        self.cache = Cache

        class Target:
            def __init__(self):
                self.calls = []

            def __call__(self, input_ids, past_key_values, **kwargs):
                self.calls.append({"ids": input_ids.tolist(), **kwargs})
                past_key_values.length += input_ids.shape[1]
                logits = torch.full((*input_ids.shape, 32), -100.0)
                logits.scatter_(-1, ((input_ids + 1) % 32).unsqueeze(-1), 100.0)
                return SimpleNamespace(logits=logits, hidden_states=(input_ids.unsqueeze(-1).float(),))

        self.target = Target

        class Proposer:
            max_proposal_tokens = 3

            def __init__(self, wrong_at=None):
                self.wrong_at = wrong_at
                self.proposed = 0
                self.updates = []

            def _init_context(self, **kwargs):
                return SimpleNamespace()

            def _propose(self, *, output_ids, start, **kwargs):
                self.proposed += 1
                root = int(output_ids[0, start])
                values = [(root + i) % 32 for i in range(4)]
                if self.wrong_at is not None:
                    values[self.wrong_at + 1] = 31
                return SimpleNamespace(verify_input_ids=torch.tensor([values]), draft_token_count=3)

            def _update(self, context, verification):
                self.updates.append(verification.committed_tokens.tolist())

        self.proposer = Proposer

    def run_decode(self, proposer=None, count=10, eos=(), suppress=()):
        target = self.target()
        result = self.decode(
            target, {"input_ids": self.torch.tensor([[2, 3]]), "pixel_values": "fixture",
                     "mm_token_type_ids": self.torch.tensor([[0, 0]])},
            {"max_new_tokens": count, "eos_token_ids": list(eos), "suppress_tokens": list(suppress)},
            proposer=proposer, cache_factory=self.cache)
        return result, target

    def test_all_accepted_and_rejected_paths_equal_ar(self):
        baseline, _ = self.run_decode()
        for wrong_at in (None, 0, 1, 2):
            with self.subTest(wrong_at=wrong_at):
                actual, target = self.run_decode(self.proposer(wrong_at))
                self.assertEqual(actual["tokens"], baseline["tokens"])
                self.assertEqual(actual["tokens"], list(range(4, 14)))
                self.assertEqual([t for c in actual["cycles"] for t in c["committed_token_ids"]],
                                 actual["tokens"])
                self.assertTrue(any(c["proposal_count"] for c in actual["cycles"]))
                self.assertIn("pixel_values", target.calls[0])
                self.assertTrue(all("pixel_values" not in call for call in target.calls[1:]))
                from sdbench.runtime import make_response
                make_response(
                    {"backend": "gemma", "method": "eagle3", "model_id": "fake"},
                    {"request_id": "r", "benchmark": "fixture", "task_id": "t", "turn_id": 0,
                     "messages": [{"role": "user", "content": "test"}],
                     "generation": {"max_new_tokens": 10, "eos_token_ids": []}},
                    actual["tokens"], "", actual["stop_reason"], actual["cycles"], actual["timings"], {})

    def test_eos_inside_accepted_block_crops_only_committed_prefix(self):
        result, _ = self.run_decode(self.proposer(), eos=[6])
        self.assertEqual(result["tokens"], [4, 5, 6])
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(result["cycles"][0]["accepted_verified"], 3)
        self.assertEqual(result["cycles"][0]["accepted_committed"], 2)

    def test_initial_eos_and_single_budget_never_propose(self):
        for kwargs in ({"eos": [4]}, {"count": 1}):
            proposer = self.proposer()
            result, _ = self.run_decode(proposer, **kwargs)
            self.assertEqual(result["tokens"], [4])
            self.assertEqual(proposer.proposed, 0)

    def test_zero_budget_does_not_call_target(self):
        result, target = self.run_decode(self.proposer(), count=0)
        self.assertEqual(result["tokens"], [])
        self.assertEqual(target.calls, [])

    def test_suppressed_target_token_identical_in_ar_and_sd(self):
        baseline, _ = self.run_decode(suppress=[6])
        actual, _ = self.run_decode(self.proposer(), suppress=[6])
        self.assertEqual(actual["tokens"], baseline["tokens"])
        self.assertNotIn(6, actual["tokens"])

    def test_mid_decode_exception_keeps_progress(self):
        proposer = self.proposer()
        original = proposer._propose
        def fails_second(**kwargs):
            if proposer.proposed:
                raise RuntimeError("draft failed")
            return original(**kwargs)
        proposer._propose = fails_second
        progress = {}
        with self.assertRaisesRegex(RuntimeError, "draft failed"):
            self.decode(self.target(), {"input_ids": self.torch.tensor([[2, 3]])},
                        {"max_new_tokens": 10, "eos_token_ids": [], "suppress_tokens": []},
                        proposer=proposer, cache_factory=self.cache, progress=progress)
        self.assertEqual(progress["tokens"], [4, 5, 6, 7])
        self.assertEqual(progress["cycles"][0]["committed_token_ids"], [4, 5, 6, 7])

    def test_update_failure_keeps_current_verified_cycle(self):
        proposer = self.proposer()
        def fails(*args):
            raise RuntimeError("update failed")
        proposer._update = fails
        progress = {}
        with self.assertRaisesRegex(RuntimeError, "update failed"):
            self.decode(self.target(), {"input_ids": self.torch.tensor([[2, 3]])},
                        {"max_new_tokens": 10, "eos_token_ids": [], "suppress_tokens": []},
                        proposer=proposer, cache_factory=self.cache, progress=progress)
        self.assertEqual(progress["tokens"], [4, 5, 6, 7])
        self.assertEqual(progress["cycles"][0]["committed_token_ids"], [4, 5, 6, 7])

    def test_cache_crop_failure_keeps_current_verified_cycle(self):
        class BrokenCache(self.cache):
            def crop(self, length):
                raise RuntimeError("crop failed")
        progress = {}
        with self.assertRaisesRegex(RuntimeError, "crop failed"):
            self.decode(self.target(), {"input_ids": self.torch.tensor([[2, 3]])},
                        {"max_new_tokens": 10, "eos_token_ids": [], "suppress_tokens": []},
                        proposer=self.proposer(), cache_factory=BrokenCache, progress=progress)
        self.assertEqual(progress["tokens"], [4, 5, 6, 7])
        self.assertEqual(progress["cycles"][0]["committed_token_ids"], [4, 5, 6, 7])


if __name__ == "__main__":
    unittest.main()
