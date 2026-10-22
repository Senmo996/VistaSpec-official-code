"""No-weight tests for trace, stopping, mRoPE and cache compaction."""
import importlib
import importlib.util
import unittest

from sdbench.contracts import validate_cycle


class TreeTrace(unittest.TestCase):
    def api(self):
        try:
            return importlib.import_module("sdbench.backends.qwen")
        except ModuleNotFoundError:
            self.fail("Qwen backend implementation is missing")

    def test_impossible_tree_is_rejected_before_framework_or_weight_loading(self):
        with self.assertRaisesRegex(ValueError, "tree candidate capacity"):
            self.api().QwenBackend({
                "backend": "qwen-vispec", "method": "vispec",
                "total_token": 6, "depth": 0, "top_k": 2,
            })

    def test_float32_can_reach_configuration_checks_without_framework_loading(self):
        with self.assertRaisesRegex(ValueError, "tree candidate capacity"):
            self.api().QwenBackend({
                "backend": "qwen-vispec", "method": "vispec", "dtype": "float32",
                "total_token": 6, "depth": 0, "top_k": 2,
            })

    def test_float16_is_rejected_before_framework_loading(self):
        with self.assertRaisesRegex(ValueError, "bfloat16 or float32"):
            self.api().QwenBackend({
                "backend": "qwen-native", "method": "ar", "dtype": "float16",
            })

    def test_tree_path_padding_is_not_proposed_or_accepted(self):
        cycle, reason = self.api().tree_cycle(
            0, [40, 41, 42, 99], [[0, 1, -1], [0, 2, 3]],
            best=0, accepted=1, next_token=50, remaining=10, eos=[])
        self.assertEqual(cycle["proposal_count"], 3)
        self.assertEqual(cycle["proposed_token_ids"], [41])
        self.assertEqual(cycle["accepted_token_ids"], [41])
        self.assertEqual(cycle["committed_token_ids"], [40, 41])
        self.assertEqual(cycle["bonus_token_id"], 50)
        self.assertIsNone(reason)
        validate_cycle(cycle)

    def test_tree_root_eos_keeps_full_verification_evidence(self):
        cycle, reason = self.api().tree_cycle(
            0, [40, 41, 42], [[0, 1, 2]], best=0, accepted=2,
            next_token=50, remaining=10, eos=[40])
        self.assertEqual(cycle["committed_token_ids"], [40])
        self.assertEqual(cycle["accepted_token_ids"], [41, 42])
        self.assertEqual(reason, "eos")
        validate_cycle(cycle)

    def test_tree_length_cap_and_rejection(self):
        cycle, reason = self.api().tree_cycle(
            0, [40, 41, 42], [[0, 1, 2]], best=0, accepted=1,
            next_token=50, remaining=1, eos=[])
        self.assertEqual(cycle["committed_token_ids"], [40])
        self.assertEqual(cycle["correction_token_id"], 50)
        self.assertEqual(reason, "length")
        validate_cycle(cycle)

    def test_tree_rejects_invalid_padding_acceptance(self):
        with self.assertRaisesRegex(ValueError, "accept"):
            self.api().tree_cycle(0, [40, 41], [[0, 1, -1]], best=0,
                                  accepted=2, next_token=50, remaining=10, eos=[])

    def test_target_loading_error_messages_are_fatal(self):
        class Loader:
            @staticmethod
            def from_pretrained(path, **kwargs):
                return object(), {"error_msgs": ["failed to materialize parameter"]}
        with self.assertRaisesRegex(RuntimeError, "error_msgs"):
            self.api().load_target_strict(Loader, "unused")


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch CPU")
class TensorOperations(unittest.TestCase):
    def test_compact_cache_uses_selected_branch_and_avoids_overlap(self):
        import torch
        api = TreeTrace().api()
        storage = torch.arange(10).view(1, 1, 1, 10, 1).clone()
        length = torch.tensor([8, 8])
        api.compact_cache([storage], length, previous_length=3,
                          tree_indices=torch.tensor([0, 3, 4]))
        self.assertEqual(storage.flatten().tolist()[:6], [0, 1, 2, 3, 6, 7])
        self.assertEqual(length.tolist(), [6, 6])

    def test_mrope_continuation_uses_delta_and_all_three_dimensions(self):
        import torch
        api = TreeTrace().api()
        actual = api.continuation_positions(torch.tensor([0, 1, 1, 2]), 20,
                                            torch.tensor([[-7]]))
        self.assertEqual(tuple(actual.shape), (3, 1, 4))
        self.assertEqual(actual.tolist(), [[[13, 14, 14, 15]]] * 3)

    def toy_backend(self):
        """Model calls are replaced only at the boundary; actual SD loop runs."""
        import torch
        from types import SimpleNamespace
        api = TreeTrace().api()
        if not hasattr(api, "QwenBackend"):
            self.fail("executable QwenBackend is missing")
        backend = api.QwenBackend.__new__(api.QwenBackend)
        backend.torch = torch
        backend.device = torch.device("cpu")
        backend.config = {"method": "vispec", "max_context_tokens": 64}
        backend.total_token = 4
        backend.events = []
        backend._trace_events = []
        backend._prefill_custom = lambda inputs, generation: {
            "input_ids": inputs["input_ids"].clone(),
            "draft_input_ids": inputs["input_ids"].clone(),
            "root": torch.tensor([[40]]),
            "hidden": torch.zeros(1, 2, 4),
            "rope_delta": torch.zeros(1, 1, dtype=torch.long),
            "prefill_seconds": None,
        }
        backend._draft_tree = lambda state, first: (
            torch.tensor([[int(state["root"].item()), 41, 42, 99]]),
            torch.tensor([[0, 1, 2], [0, 3, -1]]),
            torch.eye(4)[None, None], torch.tensor([0, 1, 2, 1]))
        backend.verify_calls = 0

        def verify(state, tree, generation):
            backend.verify_calls += 1
            # First round accepts 41; rejects 42 with target correction 50.
            # Second root is 50, and target chooses 60 immediately.
            accepted = 1 if backend.verify_calls == 1 else 0
            return 0, accepted, 50 if accepted else 60, torch.zeros(1, 4, 4)
        backend._verify_tree = verify
        backend.cache = []
        backend.cache_storage = [torch.zeros(1, 1, 1, 64, 1)]
        backend.cache_lengths = torch.zeros(2, dtype=torch.long)
        backend.target_decoder = SimpleNamespace(tree_mask=None)
        return backend

    def test_real_loop_carries_correction_as_next_root_and_clips_budget(self):
        import torch
        backend = self.toy_backend()
        tokens, reason, cycles, _ = backend._run_speculative(
            {"input_ids": torch.tensor([[7, 8]])},
            {"max_new_tokens": 3, "eos_token_ids": [], "suppress_tokens": []})
        self.assertEqual(tokens, [40, 41, 50])
        self.assertEqual(reason, "length")
        self.assertEqual(len(cycles), 2)
        self.assertEqual(backend.verify_calls, 2)
        self.assertEqual(cycles[0]["correction_token_id"], 50)
        self.assertEqual(cycles[1]["root_token_id"], 50)
        self.assertIsNone(backend.target_decoder.tree_mask)

    def test_real_loop_root_eos_stops_without_next_draft_cycle(self):
        import torch
        backend = self.toy_backend()
        tokens, reason, cycles, _ = backend._run_speculative(
            {"input_ids": torch.tensor([[7, 8]])},
            {"max_new_tokens": 8, "eos_token_ids": [40], "suppress_tokens": []})
        self.assertEqual(tokens, [40])
        self.assertEqual(reason, "eos")
        self.assertEqual(backend.verify_calls, 1)
        self.assertEqual(cycles[0]["accepted_committed"], 0)

    def test_real_loop_zero_budget_does_not_prefill_or_draft(self):
        import torch
        backend = self.toy_backend()
        def forbidden(*args):
            raise AssertionError("zero-budget request must not call the model")
        backend._prefill_custom = forbidden
        tokens, reason, cycles, _ = backend._run_speculative(
            {"input_ids": torch.tensor([[7, 8]])},
            {"max_new_tokens": 0, "eos_token_ids": [], "suppress_tokens": []})
        self.assertEqual((tokens, reason, cycles), ([], "length", []))

    def test_cache_update_failure_preserves_verified_committed_prefix(self):
        import torch
        from unittest.mock import patch
        backend = self.toy_backend()
        with patch("sdbench.backends.qwen.compact_cache", side_effect=RuntimeError("cache failed")):
            with self.assertRaisesRegex(RuntimeError, "cache failed"):
                backend._run_speculative(
                    {"input_ids": torch.tensor([[7, 8]])},
                    {"max_new_tokens": 8, "eos_token_ids": [], "suppress_tokens": []})
        self.assertTrue(hasattr(backend, "_progress"), "failed decoding lost all progress")
        self.assertEqual(backend._progress["tokens"], [40, 41])
        self.assertEqual(backend._progress["cycles"][0]["committed_token_ids"], [40, 41])

    def test_generate_failure_exposes_partial_response_and_trace(self):
        import torch
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from sdbench.runtime import BackendFailure
        backend = self.toy_backend()
        backend.family, backend.depth, backend.top_k = "vispec", 2, 2
        backend.config.update(backend="qwen-vispec", model_id="tiny", target_revision="tiny-r1",
                              dtype="bfloat16", attention="eager")
        backend.generation_config = SimpleNamespace(eos_token_id=None, suppress_tokens=None)
        backend.versions = {}
        backend.target = SimpleNamespace(config=SimpleNamespace(image_token_id=151655))

        class Inputs(dict):
            def to(self, device):
                return self

        class Processor:
            image_processor = SimpleNamespace()
            chat_template = "tiny-template"
            tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens))
            def apply_chat_template(self, messages, **kwargs):
                return "hello"
            def __call__(self, **kwargs):
                return Inputs(input_ids=torch.tensor([[7, 8]]))
        backend.processor = Processor()
        request = {"messages": [{"role": "user", "content": "hello"}],
                   "generation": {"max_new_tokens": 8, "eos_token_ids": [], "suppress_tokens": []}}
        with patch("sdbench.backends.qwen.compact_cache", side_effect=RuntimeError("cache failed")), \
             patch("torch.cuda.device", return_value=nullcontext()):
            with self.assertRaises(BackendFailure) as raised:
                backend.generate(request)
        error = raised.exception
        self.assertEqual(error.partial_response["output_token_ids"], [40, 41])
        self.assertEqual(error.cycles[0]["committed_token_ids"], [40, 41])
        self.assertIn("comparison", error.partial_response["metadata"])

    def test_target_nan_and_positive_infinity_are_explicit_errors(self):
        import torch
        backend = self.toy_backend()
        for bad in [float("nan"), float("inf")]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    backend._suppress(torch.tensor([[0.0, bad, 1.0]]),
                                      {"suppress_tokens": []})

    def test_processed_image_digest_tracks_tensor_contents(self):
        import torch
        api = TreeTrace().api()
        self.assertTrue(hasattr(api, "tensor_provenance"), "processed tensor hashing is missing")
        a = torch.tensor([[1.0, 2.0]])
        b = torch.tensor([[1.0, 3.0]])
        record = api.tensor_provenance(a)
        self.assertEqual(record["shape"], [1, 2])
        self.assertEqual(record["dtype"], "torch.float32")
        self.assertNotEqual(record["sha256"], api.tensor_provenance(b)["sha256"])


if __name__ == "__main__":
    unittest.main()
