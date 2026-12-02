"""Round-cache correctness: restored sliding windows, prefix identity and isolation."""
import unittest
from types import SimpleNamespace

import torch
from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

from scripts.method.gemma_cached_backend import GemmaCachedBackend, PromptCheckpoint
from sdbench.backends.gemma_memory import make_rollback_cache


class RoundCacheTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(93)
        config = Gemma4UnifiedTextConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, global_head_dim=8, num_global_key_value_heads=1,
            sliding_window=4, layer_types=['sliding_attention', 'full_attention'] * 2,
            num_kv_shared_layers=0, use_bidirectional_attention=None, max_position_embeddings=256, pad_token_id=0)
        config._attn_implementation = 'eager'
        return Gemma4UnifiedForCausalLM(config).float().eval()

    def backend(self, model):
        b = GemmaCachedBackend.__new__(GemmaCachedBackend)
        b.target, b.torch, b.placement, b.proposer = model, torch, None, None
        b.config = dict(method='ar', cache_implementation='sliding_rollback')
        b._initialize_round_state()
        return b

    def inputs(self, ids):
        ids = torch.tensor([ids])
        return dict(input_ids=ids, position_ids=torch.arange(ids.shape[1])[None],
                    attention_mask=torch.ones_like(ids), use_cache=True, output_hidden_states=True, logits_to_keep=1)

    def request(self, turn, task='a'):
        return dict(benchmark='test', task_id=task, turn_id=turn)

    def test_real_model_multiturn_logits_and_features_after_long_reply(self):
        model = self.model(); b = self.backend(model)
        full = [3, 4, 5, 6, 7, 8]
        with torch.inference_mode():
            for turn in range(3):
                b._begin_round(self.request(turn))
                args = self.inputs(full)
                expected = model(**args, past_key_values=make_rollback_cache(model.config, rollback_tokens=7))
                actual = b._decode_target(**args, past_key_values=b._new_cache())
                torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
                for x, y in zip(actual.hidden_states, expected.hidden_states):
                    torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
                self.assertEqual(b.round_info['reused_tokens'], 0 if turn == 0 else len(full) - 13)
                checkpoint = b.checkpoint
                # Simulate a reply much longer than the seven-token SD rollback allowance.
                n = len(full)
                b._decode_target(input_ids=torch.tensor([[9] * 12]), position_ids=torch.arange(n, n + 12)[None],
                    attention_mask=torch.ones(1, n + 12, dtype=torch.long), past_key_values=checkpoint.cache, use_cache=True)
                checkpoint.restore()
                self.assertTrue(all(layer.get_seq_length() == n for layer in checkpoint.cache.layers))
                full += [9] * 12 + [10]

    def test_changed_prefix_falls_back_to_cold_without_stale_kv(self):
        model = self.model(); b = self.backend(model)
        with torch.inference_mode():
            b._begin_round(self.request(0))
            b._decode_target(**self.inputs([3, 4, 5, 6]), past_key_values=b._new_cache())
            b.checkpoint.restore()
            b._begin_round(self.request(1))
            args = self.inputs([3, 7, 5, 6, 8])
            actual = b._decode_target(**args, past_key_values=b._new_cache())
            expected = model(**args, past_key_values=make_rollback_cache(model.config, rollback_tokens=7))
            self.assertEqual(b.round_info['reason'], 'tensor_prefix_changed')
            torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)

    def test_generation_only_suffix_is_recomputed_with_sliding_restore(self):
        model = self.model(); b = self.backend(model)
        b._unstable_suffix_ids = [31, 32, 33, 34]
        stable = [3, 4, 5, 6, 7, 8]
        with torch.inference_mode():
            for turn in range(3):
                b._begin_round(self.request(turn))
                args = self.inputs(stable + b._unstable_suffix_ids)
                expected = model(**args, past_key_values=make_rollback_cache(model.config, rollback_tokens=7))
                actual = b._decode_target(**args, past_key_values=b._new_cache())
                torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
                for x, y in zip(actual.hidden_states, expected.hidden_states):
                    torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
                self.assertEqual(b.round_info['reused_tokens'], 0 if turn == 0 else len(stable) - 13)
                n = len(stable) + 4
                b._decode_target(input_ids=torch.tensor([[9] * 12]), position_ids=torch.arange(n, n + 12)[None],
                    attention_mask=torch.ones(1, n + 12, dtype=torch.long), past_key_values=b.checkpoint.cache, use_cache=True)
                b.checkpoint.restore()
                self.assertTrue(all(layer.get_seq_length() == len(stable) for layer in b.checkpoint.cache.layers))
                stable += [9] * 12 + [10]

    def test_processed_image_and_vision_block_boundaries_are_verified(self):
        inputs = dict(input_ids=torch.tensor([[1, 2, 3]]), position_ids=torch.tensor([[0, 1, 2]]),
            mm_token_type_ids=torch.tensor([[0, 1, 0]]), pixel_values=torch.ones(1, 2, 3),
            image_position_ids=torch.zeros(1, 2, 2, dtype=torch.long))
        state = PromptCheckpoint(SimpleNamespace(layers=[]), inputs, None)
        new = dict(input_ids=torch.tensor([[1, 2, 3, 4]]), position_ids=torch.tensor([[0, 1, 2, 3]]),
            mm_token_type_ids=torch.tensor([[0, 1, 0, 1]]), pixel_values=torch.ones(2, 2, 3),
            image_position_ids=torch.zeros(2, 2, 2, dtype=torch.long))
        self.assertTrue(state.prefix_matches(new, torch))
        new['pixel_values'][0, 0, 0] = 2
        self.assertFalse(state.prefix_matches(new, torch))
        new['pixel_values'][0, 0, 0] = 1
        new['position_ids'][0, 1] = 2
        self.assertFalse(state.prefix_matches(new, torch))
        new['position_ids'][0, 1] = 1
        inputs['mm_token_type_ids'][0, -1] = 1
        new['mm_token_type_ids'][0, -2] = 1
        self.assertFalse(state.prefix_matches(new, torch))

    def test_namespace_switch_and_rewind_release_previous_task(self):
        b = self.backend(self.model())
        b._begin_round(self.request(3))
        b.checkpoint = object()
        b._begin_round(self.request(4, task='b'))
        self.assertIsNone(b.checkpoint)
        self.assertEqual(b.round_info['reason'], 'namespace_changed')
        b.checkpoint = object()
        b._begin_round(self.request(2, task='b'))
        self.assertIsNone(b.checkpoint)
        self.assertEqual(b.round_info['reason'], 'nonincreasing_turn')


if __name__ == '__main__':
    unittest.main()
