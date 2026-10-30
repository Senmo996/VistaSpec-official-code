"""Actual tiny Qwen/HiViS math, multi-image cache and forced ViSkip checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'third_party/HiViS')]
import test_msd_tiny_models as tiny_msd


class TinyHivisInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tiny_msd.TinyMsdInference.setUpClass.__func__(cls)
        from sdbench.backends.hivis import HivisBackend, chunk_draft_prefill
        from hivis.model.cnets_hivis import Model
        from hivis.model.configs import EConfig
        from hivis.model import utils_hivis
        old = cls.custom
        backend = HivisBackend.__new__(HivisBackend)
        backend.__dict__.update(old.__dict__)
        draft = Model(EConfig(vocab_size=151660, hidden_size=24, intermediate_size=48,
            num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=1,
            max_position_embeddings=256, qkv_bias=True),
            total_tokens=6, depth=2, top_k=2, residual_count=4).eval()
        draft.init_tree()
        cls.unwrapped_draft = deepcopy(draft)
        chunk_draft_prefill(draft, 8)
        backend.draft = backend.model.ea_layer = draft
        backend.family, backend.utils, backend.placement = 'hivis', utils_hivis, None
        backend.config.update(method='hivis', prefill_chunk_size=8)
        backend._install_last_attention_probe()
        cls.custom = backend

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    inputs = tiny_msd.TinyMsdInference.inputs

    def test_independent_vision_matches_batched_and_preserves_single_image(self):
        from sdbench.backends.hivis import encode_independent_images
        torch, visual = self.torch, self.custom.target.visual
        with torch.inference_mode():
            for count in (1, 2):
                inputs = self.inputs(count)
                pixels, grid = inputs['pixel_values'], inputs['image_grid_thw']
                expected = visual(pixels, grid_thw=grid)
                actual = encode_independent_images(visual, pixels, grid)
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
                if count == 1:
                    self.assertTrue(torch.equal(actual, expected))
            # Same 44-image count as the real failure, including unequal sizes.
            pixels, grid = pixels.repeat(22, 1), grid.repeat(22, 1)
            expected = visual(pixels, grid_thw=grid)
            actual = encode_independent_images(visual, pixels, grid)
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)

    def compare(self, images, method='hivis', threshold=0.35, maximum=12, eos=(), suppress=()):
        gen = dict(max_new_tokens=maximum, eos_token_ids=list(eos), suppress_tokens=list(suppress))
        self.custom.config.update(method=method, visual_attn_threshold=threshold)
        with self.torch.inference_mode():
            native = self.native._run_ar(self.inputs(images), gen)[0]
            ar = self.custom._run_ar(self.inputs(images), gen)[0]
            sd, reason, cycles, timing = self.custom._run_speculative(self.inputs(images), gen)
        self.assertEqual(native, ar)
        self.assertEqual(native, sd)
        self.assertEqual(sd, [t for c in cycles for t in c['committed_token_ids']])
        self.custom.release_idle_resources()
        return sd, reason, cycles

    def test_native_ar_sd_text_and_unequal_multi_image(self):
        for count in (0, 1, 2, 0, 2):
            with self.subTest(images=count):
                self.compare(count)

    def test_viskip_forced_switch_and_prefetch_replacement(self):
        _, _, cycles = self.compare(2, 'hivis_vskip', threshold=0.0)
        self.assertTrue(any(c.get('viskip_forced_ar') for c in cycles))
        self.assertTrue(any(c.get('replacement_tree_token_ids') for c in cycles))
        self.assertTrue(any(c.get('visual_gate_hit') for c in cycles))

    def test_gate_no_hit_and_no_image(self):
        for count in (0, 2):
            _, _, cycles = self.compare(count, 'hivis_vskip', threshold=1.0)
            self.assertFalse(any(c.get('viskip_forced_ar') for c in cycles))

    def test_eos_and_budget_and_suppression(self):
        tokens = self.compare(2)[0]
        for index in (0, 1, 3):
            out, reason, _ = self.compare(2, 'hivis_vskip', threshold=0.0, eos=[tokens[index]])
            self.assertEqual(reason, 'eos')
            self.assertEqual(out[-1], tokens[index])
        for limit in (0, 1, 2, 3):
            self.assertEqual(len(self.compare(2, 'hivis_vskip', threshold=0.0, maximum=limit)[0]), limit)
        out = self.compare(2, 'hivis_vskip', threshold=0.0, suppress=tokens[:2])[0]
        self.assertFalse(set(out) & set(tokens[:2]))

    def test_draft_chunked_hidden_and_kv_match_full_causal_prefill(self):
        torch = self.torch
        hidden = torch.randn(1, 35, 24)
        embeds = torch.randn_like(hidden)
        positions = torch.arange(35)[None] * 2
        self.custom.draft.reset()
        self.unwrapped_draft.reset()
        with torch.inference_mode():
            expected, cache = self.unwrapped_draft(hidden, inputs_embeds=embeds, position_ids=positions, use_cache=True)
            actual, split_cache = self.custom.draft(hidden, inputs_embeds=embeds, position_ids=positions, use_cache=True)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        for a, b in zip(split_cache[0], cache[0]):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_target_chunked_hidden_and_logits_match_full(self):
        backend, torch = self.custom, self.torch
        gen = dict(max_new_tokens=12, eos_token_ids=[], suppress_tokens=[])
        backend.config.update(method='hivis', prefill_chunk_size=256)
        with torch.inference_mode():
            full = backend._prefill_custom(self.inputs(2), gen)
            full_logits = backend.head(full['hidden'])
            backend.release_idle_resources()
            backend.config['prefill_chunk_size'] = 8
            split = backend._prefill_custom(self.inputs(2), gen)
            split_logits = backend.head(split['hidden'])
        torch.testing.assert_close(split['hidden'], full['hidden'], rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(split_logits, full_logits, rtol=3e-5, atol=3e-6)
        self.assertEqual(split['root'].tolist(), full['root'].tolist())
        backend.release_idle_resources()


if __name__ == '__main__':
    unittest.main()
