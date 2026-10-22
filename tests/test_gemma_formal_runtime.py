"""Formal timing mode must preserve tokens, acceptance, and request isolation."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_gemma_decode as fixtures


class FormalTimingTest(unittest.TestCase):
    def test_aggregate_mode_preserves_verified_output_without_cycle_events(self):
        fixture = fixtures.GemmaDecodeTest()
        fixture.setUp()
        from sdbench.backends.gemma_decode import DeviceClock
        begins = []
        class RecordingClock(DeviceClock):
            def begin(self, name):
                super().begin(name)
                begins[:] = self.starts
        arguments = (fixture.target(), {"input_ids":fixture.torch.tensor([[2, 3]])},
                     {"max_new_tokens":10,"eos_token_ids":[],"suppress_tokens":[]})
        with patch('sdbench.backends.gemma_decode.DeviceClock', RecordingClock):
            actual = fixture.decode(*arguments, proposer=fixture.proposer(wrong_at=1),
                                    cache_factory=fixture.cache, detailed_timing=False)
        expected, _ = fixture.run_decode(fixture.proposer(wrong_at=1))
        self.assertEqual(actual['tokens'], expected['tokens'])
        self.assertEqual(set(begins), {'prefill', 'decode'})
        timings = {'draft_seconds', 'verify_seconds', 'total_seconds'}
        for new, old in zip(actual['cycles'], expected['cycles']):
            self.assertEqual({k:v for k,v in new.items() if k not in timings},
                             {k:v for k,v in old.items() if k not in timings})
            for key in timings:
                self.assertIsNone(new[key])
        for name in ('prefill_seconds','decode_seconds','model_seconds'):
            self.assertGreaterEqual(actual['timings'][name], 0)

    def test_timing_switch_is_explicit_boolean(self):
        fixture = fixtures.GemmaDecodeTest()
        fixture.setUp()
        with self.assertRaisesRegex(ValueError, 'boolean'):
            fixture.decode(fixture.target(), {"input_ids":fixture.torch.tensor([[2,3]])},
                           {"max_new_tokens":1,"eos_token_ids":[],"suppress_tokens":[]},
                           cache_factory=fixture.cache, detailed_timing="false")


class BackendMemoryTest(unittest.TestCase):
    def backend(self, **config):
        from sdbench.backends.gemma import GemmaBackend
        backend = GemmaBackend.__new__(GemmaBackend)
        backend.config = config
        backend.proposer = None
        return backend

    def test_runtime_options_reject_typoes_before_loading(self):
        from sdbench.backends.gemma import GemmaBackend
        for key in ('cache_implementation', 'target_feature_mode', 'timing_detail', 'sdpa_backend'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                GemmaBackend({key: 'invalid'})
        with self.assertRaisesRegex(ValueError, 'sdpa'):
            GemmaBackend({'sdpa_backend': 'efficient', 'attention': 'eager'})

    def test_new_cache_is_independent_and_covers_full_seven_token_rejection(self):
        import torch
        backend = self.backend(cache_implementation='sliding_rollback')
        backend.target = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2,
            num_kv_shared_layers=0, layer_types=['sliding_attention','full_attention'], sliding_window=4))
        first, second = backend._new_cache(), backend._new_cache()
        values = torch.arange(20.).reshape(1,1,20,1)
        for index in range(2): first.update(values, values, index)
        first.crop(13)
        self.assertEqual(first.get_seq_length(),13)
        self.assertEqual(second.get_seq_length(),0)
        self.assertEqual(first.layers[0].keys.flatten().tolist(), [10.,11.,12.])

    def test_selected_backend_forward_matches_real_hidden_states(self):
        import torch
        from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
        from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM
        config = Gemma4UnifiedTextConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=4,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
            global_head_dim=8,num_global_key_value_heads=1,layer_types=['sliding_attention','full_attention']*2,
            sliding_window=4,num_kv_shared_layers=0,use_bidirectional_attention=None,pad_token_id=0)
        config._attn_implementation='eager'
        model = Gemma4UnifiedForCausalLM(config).eval()
        class Outer:
            def __init__(self): self.model=SimpleNamespace(language_model=model.model)
            def __call__(self, **kwargs): return model(**kwargs)
        backend = self.backend(target_feature_mode='selected')
        backend.target=Outer()
        backend.proposer=SimpleNamespace(draft_model=SimpleNamespace(target_layer_ids=[-1,0,2]))
        arguments=dict(input_ids=torch.tensor([[1,2,3,4,5,6]]),use_cache=False,output_hidden_states=True)
        with torch.inference_mode():
            expected=model(**arguments)
            original_hooks=[dict(layer._forward_hooks) for layer in model.model.layers]
            actual=backend._decode_target(**arguments)
        torch.testing.assert_close(actual.logits,expected.logits,rtol=0,atol=0)
        for index in (0,1,3):
            torch.testing.assert_close(actual.hidden_states[index],expected.hidden_states[index],rtol=0,atol=0)
        self.assertIsNone(actual.hidden_states[2])
        self.assertIsNone(actual.hidden_states[4])
        self.assertEqual([dict(layer._forward_hooks) for layer in model.model.layers], original_hooks)


if __name__ == '__main__':
    unittest.main()
