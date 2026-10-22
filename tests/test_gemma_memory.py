"""Rollback and feature capture must preserve target computations at long prefixes."""
import unittest
from types import SimpleNamespace

import torch


class RollingCacheTest(unittest.TestCase):
    def layer(self, window=4, rollback=3):
        from sdbench.backends.gemma_memory import RollbackSlidingLayer
        return RollbackSlidingLayer(window, rollback)

    def states(self, begin, end):
        return torch.arange(begin, end, dtype=torch.float32).reshape(1, 1, -1, 1)

    def test_large_prefill_releases_storage_and_retains_absolute_positions(self):
        layer = self.layer()
        values = self.states(0, 100)
        returned, _ = layer.update(values, values)
        self.assertTrue(torch.equal(returned, values))
        self.assertEqual(layer.get_seq_length(), 100)
        self.assertEqual(layer.get_mask_sizes(4), (10, 94))
        self.assertEqual(layer.keys.flatten().tolist(), list(range(94, 100)))
        self.assertEqual(layer.keys.untyped_storage().nbytes(), layer.keys.numel() * 4)

    def test_rejected_suffix_keeps_the_required_attention_window(self):
        layer = self.layer()
        layer.update(self.states(0, 10), self.states(0, 10))
        before = layer.keys.clone()
        full, _ = layer.update(self.states(10, 14), self.states(10, 14))
        self.assertEqual(full.flatten().tolist(), list(range(4, 14)))
        layer.crop(11)  # root committed, all three speculative tokens rejected
        self.assertEqual(layer.get_seq_length(), 11)
        self.assertEqual(layer.keys.flatten().tolist(), [8, 9, 10])
        full, _ = layer.update(self.states(11, 13), self.states(11, 13))
        self.assertEqual(full.flatten().tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(before.flatten().tolist(), list(range(4, 10)))

    def test_out_of_range_rollback_is_rejected_without_mutation(self):
        layer = self.layer()
        layer.update(self.states(0, 20), self.states(0, 20))
        before = layer.keys.clone()
        with self.assertRaisesRegex(ValueError, "rollback"):
            layer.crop(16)
        self.assertEqual(layer.get_seq_length(), 20)
        self.assertTrue(torch.equal(before, layer.keys))
        layer.crop(-3)
        self.assertEqual(layer.get_seq_length(), 17)

    def test_reset_removes_previous_task_states(self):
        layer = self.layer()
        layer.update(self.states(0, 20), self.states(0, 20))
        layer.reset()
        self.assertEqual(layer.get_seq_length(), 0)
        self.assertEqual(layer.get_mask_sizes(2), (2, 0))
        full, _ = layer.update(self.states(100, 102), self.states(100, 102))
        self.assertEqual(full.flatten().tolist(), [100, 101])

    def test_full_layers_and_shared_layers_are_configured_explicitly(self):
        from sdbench.backends.gemma_memory import make_rollback_cache
        config = SimpleNamespace(num_hidden_layers=4, num_kv_shared_layers=1,
                                 layer_types=["sliding_attention", "full_attention"] * 2,
                                 sliding_window=4)
        cache = make_rollback_cache(config, rollback_tokens=3)
        self.assertEqual(cache.is_sliding, [True, False, True])
        for i in range(3):
            cache.update(self.states(0, 10), self.states(0, 10), i)
        cache.crop(8)
        self.assertEqual(cache.layers[1].keys.flatten().tolist(), list(range(8)))
        self.assertEqual(cache.layers[0].keys.flatten().tolist(), [4, 5, 6, 7])

    def test_tiny_real_model_logits_match_unbounded_cache_after_rejection(self):
        from sdbench.backends.gemma_memory import make_rollback_cache
        from transformers import DynamicCache
        from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
        from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM
        torch.manual_seed(11)
        config = Gemma4UnifiedTextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
            num_global_key_value_heads=1, layer_types=["sliding_attention", "full_attention"] * 2,
            sliding_window=4, num_kv_shared_layers=0, use_bidirectional_attention=None,
            max_position_embeddings=128, pad_token_id=0)
        config._attn_implementation = "eager"
        model = Gemma4UnifiedForCausalLM(config).eval()
        unbounded, rolling = DynamicCache(), make_rollback_cache(config, rollback_tokens=3)
        with torch.inference_mode():
            for start, ids, crop in ((0, [1, 2, 3, 4, 5, 6], None),
                                     (6, [7, 8, 9, 10], 7), (7, [11, 12], None)):
                arguments = dict(input_ids=torch.tensor([ids]),
                                 position_ids=torch.arange(start, start + len(ids))[None],
                                 attention_mask=torch.ones(1, start + len(ids), dtype=torch.long))
                expected = model(**arguments, past_key_values=unbounded).logits
                actual = model(**arguments, past_key_values=rolling).logits
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                if crop is not None:
                    unbounded.crop(crop)
                    rolling.crop(crop)


class HiddenCaptureTest(unittest.TestCase):
    def test_capture_selected_decoder_outputs_and_input(self):
        from sdbench.backends.gemma_memory import SelectedHiddenStates
        layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = layers
            def forward(self, x):
                history = [x]
                for layer in self.layers:
                    x = layer(x)
                    history.append(x)
                return history
        model = Tiny()
        x = torch.randn(1, 5, 4)
        with SelectedHiddenStates(model, [-1, 0, 2]) as capture:
            expected = model(x)
            hidden = capture.result()
        self.assertEqual(len(hidden), 5)
        for index in (0, 1, 3):
            torch.testing.assert_close(hidden[index], expected[index], rtol=0, atol=0)
        self.assertIsNone(hidden[2])
        self.assertIsNone(hidden[4])
        self.assertTrue(all(not layer._forward_hooks and not layer._forward_pre_hooks for layer in layers))

    def test_reusing_capture_cannot_return_previous_forward_features(self):
        from sdbench.backends.gemma_memory import SelectedHiddenStates
        model = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()]))
        capture = SelectedHiddenStates(model, [-1, 0])
        with capture:
            model.layers[0](torch.ones(1, 2, 3))
            capture.result()
        with capture:
            with self.assertRaisesRegex(ValueError, "did not visit"):
                capture.result()

    def test_selected_features_match_real_transformers_recording(self):
        from sdbench.backends.gemma_memory import SelectedHiddenStates
        from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
        from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM
        torch.manual_seed(19)
        config = Gemma4UnifiedTextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
            num_global_key_value_heads=1, layer_types=["sliding_attention", "full_attention"] * 2,
            sliding_window=4, num_kv_shared_layers=0, use_bidirectional_attention=None,
            max_position_embeddings=128, pad_token_id=0)
        config._attn_implementation = "eager"
        target = Gemma4UnifiedForCausalLM(config).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.inference_mode():
            expected = target(input_ids=ids, use_cache=False, output_hidden_states=True)
            with SelectedHiddenStates(target.model, [-1, 0, 2]) as capture:
                actual = target(input_ids=ids, use_cache=False, output_hidden_states=False)
                hidden = capture.result()
        self.assertIsNone(actual.hidden_states)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        for index in (0, 1, 3):
            torch.testing.assert_close(hidden[index], expected.hidden_states[index], rtol=0, atol=0)

    def test_exception_cleans_hooks_and_final_norm_layer_is_rejected(self):
        from sdbench.backends.gemma_memory import SelectedHiddenStates
        model = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()] * 2))
        with self.assertRaises(ValueError):
            SelectedHiddenStates(model, [1])
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with SelectedHiddenStates(model, [0]):
                raise RuntimeError("fixture")
        self.assertFalse(model.layers[0]._forward_hooks)


if __name__ == "__main__":
    unittest.main()
