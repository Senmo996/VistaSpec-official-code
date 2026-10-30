"""Real CPU Qwen/SD inference checks, independent of downloaded checkpoints."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
AVAILABLE = importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")


@unittest.skipUnless(AVAILABLE, "requires the qwen-msd environment")
class TinyMsdInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from sdbench.backends.msd import MsdBackend
        from sdbench.backends.qwen import QwenBackend
        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(723)
        sys.path.insert(0, str(ROOT / "third_party/MMSpec"))
        from method.eagle.modeling_qwen2_5_vl_kv import Qwen2_5_VLForConditionalGeneration as Target
        from method.msd.cnets import Model as Draft
        from method.msd.configs import Qwen2VLConfig as DraftConfig
        from method.msd_vskip.ea_model import EaModel as Wrapper
        from method.msd import utils
        from method.msd.kv_cache import KVCache
        text = dict(vocab_size=151660, hidden_size=24, intermediate_size=48,
                    num_hidden_layers=2, num_attention_heads=3, num_key_value_heads=1,
                    max_position_embeddings=256, rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
                    bos_token_id=151643, eos_token_id=151645, use_sliding_window=False)
        vision = dict(depth=1, hidden_size=24, intermediate_size=48, num_heads=3,
                      patch_size=2, temporal_patch_size=1, spatial_merge_size=1,
                      window_size=4, out_hidden_size=24, fullatt_block_indexes=[0])
        config = Qwen2_5_VLConfig(**text, vision_config=vision, image_token_id=151655,
                                 video_token_id=151656, vision_start_token_id=151652,
                                 vision_end_token_id=151653)
        config._attn_implementation = "eager"
        cls.native = QwenBackend.__new__(QwenBackend)
        cls.native.torch, cls.native.device, cls.native.family = torch, torch.device("cpu"), "native"
        cls.native.target = Qwen2_5_VLForConditionalGeneration(config).eval()
        cls.native.config = {"method": "ar"}
        target = Target(config).eval()
        target.load_state_dict(cls.native.target.state_dict(), strict=True)
        draft_config = DraftConfig(**{**text, "num_hidden_layers": 1})
        cls.draft_config = draft_config
        draft = Draft(draft_config, total_tokens=6, depth=2, top_k=2).eval()
        draft.init_tree()
        wrapper = Wrapper.__new__(Wrapper)
        torch.nn.Module.__init__(wrapper)
        wrapper.base_model, wrapper.ea_layer = target, draft
        wrapper.config, wrapper._lm_head = config, target.lm_head
        wrapper._is_qwen2vl, wrapper._is_hf_llava = True, False
        backend = MsdBackend.__new__(MsdBackend)
        backend.torch, backend.device, backend.family = torch, torch.device("cpu"), "msd"
        backend.target, backend.target_decoder, backend.rope_owner = target, target.model, target
        backend.draft, backend.model, backend.head = draft, wrapper.eval(), target.lm_head
        backend.total_token, backend.depth, backend.top_k = 6, 2, 2
        backend.utils, backend.KVCache = utils, KVCache
        utils.temp_cache.use_msd = True
        backend.config = {"method": "msd", "max_context_tokens": 256,
                          "visual_attn_threshold": 0.35, "visual_probe_interval": 1}
        cls.custom = backend

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def inputs(self, images):
        torch = self.torch
        ids, grids = [7, 8], []
        for i in range(images):
            grid = [1, 2, 2 + i]
            grids.append(grid)
            ids.extend([151652] + [151655] * (grid[1] * grid[2]) + [151653, 10])
            ids.extend([11] * (i + 1))
        ids.extend([12, 13])
        result = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if images:
            pixels = sum(g[1] * g[2] for g in grids)
            result["image_grid_thw"] = torch.tensor(grids)
            result["pixel_values"] = torch.arange(pixels * 12).reshape(pixels, 12).float() / 100
        return result

    def check_outputs(self, images, method="msd", threshold=0.35, maximum=7, eos=None, suppress=None):
        generation = {"max_new_tokens": maximum, "eos_token_ids": eos or [], "suppress_tokens": suppress or []}
        self.custom.config.update(method=method, visual_attn_threshold=threshold)
        with self.torch.inference_mode():
            expected = self.native._run_ar(self.inputs(images), generation)[0]
            ar = self.custom._run_ar(self.inputs(images), generation)[0]
            actual, reason, cycles, timing = self.custom._run_speculative(self.inputs(images), generation)
        self.assertEqual(ar, expected)
        self.assertEqual(actual, expected)
        self.assertEqual(actual, [t for c in cycles for t in c["committed_token_ids"]])
        if maximum:
            self.assertTrue(any(c["proposal_count"] for c in cycles))
        self.assertTrue(all(x >= 0 for x in timing.values()))
        return actual, reason, cycles

    def test_text_only(self):
        self.check_outputs(0)

    def test_one_image(self):
        self.check_outputs(1)

    def test_multi_image_unequal_spans_and_fresh_request_reset(self):
        first = self.check_outputs(2)[0]
        self.check_outputs(0)
        self.assertEqual(first, self.check_outputs(2)[0])

    def test_viskip_forced_gate_matches_native_and_records_actual_ar_steps(self):
        _, _, cycles = self.check_outputs(2, "msd_vskip", threshold=0.0)
        self.assertTrue(any(c.get("viskip_forced_ar") for c in cycles))
        self.assertTrue(any(c.get("replacement_tree_token_ids") for c in cycles))
        self.assertTrue(any(c.get("visual_gate_hit") for c in cycles))

    def test_viskip_no_hit_and_no_image(self):
        for images in (0, 2):
            _, _, cycles = self.check_outputs(images, "msd_vskip", threshold=1.0)
            self.assertFalse(any(c.get("viskip_forced_ar") for c in cycles))

    def test_eos_before_and_after_forced_ar_and_budget(self):
        tokens = self.check_outputs(2)[0]
        for i in (0, 1, 3):
            with self.subTest(eos_index=i):
                out, reason, _ = self.check_outputs(2, "msd_vskip", threshold=0.0, eos=[tokens[i]])
                self.assertEqual(reason, "eos")
                self.assertEqual(out[-1], tokens[i])
        for budget in (0, 1, 2, 3):
            out, reason, _ = self.check_outputs(2, "msd_vskip", threshold=0.0, maximum=budget)
            self.assertEqual(len(out), budget)
            self.assertEqual(reason, "length")

    def test_suppression_applies_to_verification_and_forced_ar(self):
        tokens = self.check_outputs(1)[0]
        out, _, _ = self.check_outputs(1, "msd_vskip", threshold=0.0, suppress=tokens[:2])
        self.assertFalse(set(out) & set(tokens[:2]))

    def test_multi_image_draft_preserves_every_visual_feature(self):
        # Observe the actual decoder input before its attention. MSD must copy
        # image features while fusing text with target hidden states.
        torch = self.torch
        draft = self.custom.draft
        captured = []
        hook = draft.layers[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
        try:
            ids = self.inputs(2)["input_ids"]
            hidden = torch.randn(1, ids.shape[1], 24)
            embeds = torch.randn_like(hidden)
            draft.reset()
            with torch.inference_mode():
                draft(hidden, ids, inputs_embeds=embeds.clone(), image_tokens_num=[10], use_cache=True)
            mask = ids.eq(151655)
            self.assertTrue(torch.equal(captured[0][mask], embeds[mask]))
        finally:
            hook.remove()

    def test_single_image_draft_is_identical_to_unmodified_pinned_upstream(self):
        # Load the pinned pre-patch implementation independently. This checks
        # backwards compatibility of the visual bypass, not just target outputs.
        import subprocess
        import types
        source = subprocess.run(["git", "-C", str(ROOT / "third_party/MMSpec"),
                                 "show", "HEAD:method/msd/cnets.py"],
                                capture_output=True, text=True, check=True).stdout
        reference = types.ModuleType("method.msd._upstream_single_image_reference")
        reference.__package__ = "method.msd"
        exec(compile(source, "<pinned-msd-single-image>", "exec"), reference.__dict__)
        original = reference.Model(self.draft_config, total_tokens=6, depth=2, top_k=2).eval()
        original.load_state_dict(self.custom.draft.state_dict(), strict=True)
        original.init_tree()
        torch = self.torch
        for images in (0, 1):
            ids = self.inputs(images)["input_ids"]
            hidden = torch.randn(1, ids.shape[1], 24)
            embeds = torch.randn_like(hidden) if images else None
            def invoke(model):
                model.reset()
                return model(hidden.clone(), ids.clone(), use_cache=True,
                    inputs_embeds=embeds.clone() if embeds is not None else None,
                    image_tokens_num=[4] if images else [])
            with torch.inference_mode():
                old_hidden, old_cache = invoke(original)
                new_hidden, new_cache = invoke(self.custom.draft)
            self.assertTrue(torch.equal(old_hidden, new_hidden))
            for old_layer, new_layer in zip(old_cache, new_cache):
                for old_tensor, new_tensor in zip(old_layer, new_layer):
                    self.assertTrue(torch.equal(old_tensor, new_tensor))

    def test_every_tree_node_logits_match_its_isolated_causal_path(self):
        # Random-model argmax alone can hide attention errors. Compare full
        # logits on a manually branched tree against independent serial paths.
        from sdbench.backends.qwen import continuation_positions
        torch = self.torch
        model = self.custom
        tree_ids = torch.tensor([[7, 8, 9, 11, 12]])
        depths = torch.tensor([0, 1, 1, 2, 2])
        mask = torch.tensor([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 1, 0, 0],
                             [1, 1, 0, 1, 0], [1, 0, 1, 0, 1]])[None, None]
        gen = {"max_new_tokens": 9, "eos_token_ids": [], "suppress_tokens": []}
        for images, explicit_mask in [(0, False), (2, False), (2, True)]:
            inputs = self.inputs(images)
            prefix = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                state = model._prefill_custom(inputs, gen)
                model.target_decoder.tree_mask = mask
                positions = continuation_positions(depths, prefix, state["rope_delta"])
                _, logits, _ = model.model(tree_ids, past_key_values=model.cache, position_ids=positions,
                    attention_mask=torch.ones(1, prefix + 5) if explicit_mask else None, output_orig=True)
                for path in [(0, 1, 3), (0, 2, 4)]:
                    state = model._prefill_custom(inputs, gen)
                    for depth, node in enumerate(path):
                        positions = continuation_positions(torch.tensor([depth]), prefix, state["rope_delta"])
                        _, serial, _ = model.model(tree_ids[:, node:node + 1], past_key_values=model.cache,
                                                  position_ids=positions, output_orig=True)
                        torch.testing.assert_close(logits[:, node], serial[:, 0], rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
