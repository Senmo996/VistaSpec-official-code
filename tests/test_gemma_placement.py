"""Tiny paired-GPU check, without downloading or loading checkpoint weights."""
import copy
from types import SimpleNamespace
import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available() and torch.cuda.device_count() == 2,
                     'requires exactly two explicitly visible CUDA devices')
class PlacementTests(unittest.TestCase):
    def test_real_gemma_decoder_prefill_rollback_and_continuation(self):
        from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
        from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel
        from sdbench.backends.gemma_placement import TwoDevicePlacement
        from sdbench.backends.gemma_memory import make_rollback_cache, SelectedHiddenStates
        torch.manual_seed(19)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        config = Gemma4UnifiedTextConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            num_global_key_value_heads=1, head_dim=16, global_head_dim=32,
            sliding_window=8, layer_types=['sliding_attention', 'full_attention'] * 2,
            max_position_embeddings=256, attention_k_eq_v=True)
        config._attn_implementation = 'sdpa'

        class Target(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = Gemma4UnifiedTextModel(config)
                self.config = config
            def forward(self, **kwargs):
                return self.model.language_model(**kwargs)

        target = Target().float().eval()
        reference = copy.deepcopy(target).to('cuda:0')
        placement = TwoDevicePlacement(target, 2)
        actual_cache, reference_cache = [make_rollback_cache(config, rollback_tokens=7) for _ in range(2)]
        with torch.no_grad():
            for length in (19, 4, 1):
                start = reference_cache.get_seq_length()
                ids = torch.randint(3, 128, (1, length), device='cuda:0')
                kwargs = {'input_ids': ids, 'position_ids': torch.arange(start, start + length, device='cuda:0')[None],
                          'attention_mask': torch.ones((1, start + length), dtype=torch.long, device='cuda:0'),
                          'use_cache': True}
                with SelectedHiddenStates(reference.model.language_model, [0, 2]) as capture:
                    expected = reference(**kwargs, past_key_values=reference_cache)
                    expected_hidden = capture.result()
                with placement.forward_scope(), SelectedHiddenStates(target.model.language_model, [0, 2]) as capture:
                    actual = target(**kwargs, past_key_values=actual_cache)
                    actual_hidden = placement.gather_hidden(capture.result())
                self.assertTrue(torch.equal(expected.last_hidden_state, actual.last_hidden_state))
                for wanted, received in zip(expected_hidden, actual_hidden):
                    if wanted is not None:
                        self.assertTrue(torch.equal(wanted, received))
                for index, layer in enumerate(actual_cache.layers):
                    self.assertEqual(layer.keys.device, torch.device('cuda:0' if index < 2 else 'cuda:1'))
                    self.assertTrue(torch.equal(layer.keys.to('cuda:0'), reference_cache.layers[index].keys))
                if length == 4:
                    for cache in (actual_cache, reference_cache):
                        cache.crop(cache.get_seq_length() - 2)

    def test_exact_output_cache_identity_and_feature_gather(self):
        from sdbench.backends.gemma_placement import TwoDevicePlacement
        from sdbench.backends.gemma_memory import SelectedHiddenStates
        torch.manual_seed(17)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        seen, cache = [], object()

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(16, 16)
            def forward(self, hidden_states, *, positions, past_key_values):
                device = self.projection.weight.device
                assert hidden_states.device == positions['value'].device == device
                assert past_key_values is cache
                seen.append(str(device))
                return torch.tanh(self.projection(hidden_states) + positions['value'])

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList([Layer() for _ in range(4)])
                self.model.language_model.norm = torch.nn.LayerNorm(16)
                self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(num_kv_shared_layers=0))
            def forward(self, value, positions):
                for layer in self.model.language_model.layers:
                    value = layer(value, positions={'value': positions}, past_key_values=cache)
                return self.model.language_model.norm(value)

        target = Toy().float().eval()
        reference = copy.deepcopy(target).to('cuda:0')
        inputs, positions = [torch.randn(1, 12, 16, device='cuda:0') for _ in range(2)]
        with torch.no_grad():
            expected = reference(inputs, positions)
            seen.clear()
            placement = TwoDevicePlacement(target, 2)
            with placement.forward_scope(), SelectedHiddenStates(target.model.language_model, [-1, 0, 2]) as capture:
                actual = target(inputs, positions)
                hidden = placement.gather_hidden(capture.result())
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(seen, ['cuda:0', 'cuda:0', 'cuda:1', 'cuda:1'])
            self.assertTrue(all(v is None or v.device == torch.device('cuda:0') for v in hidden))
            self.assertEqual(placement.transfers, {})
            self.assertFalse(placement.active)
            self.assertTrue(all(p.dtype == torch.float32 for p in target.parameters()))


if __name__ == '__main__':
    unittest.main()
