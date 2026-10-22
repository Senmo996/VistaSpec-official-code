"""Actual small random Qwen target/draft inference on CPU, with no downloaded weights.

TF 4.51 selects original ViSpec; TF 4.54 selects original HiViS. These tests
exercise the real custom target attention, draft trees and cache update.
"""
import importlib.util
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
AVAILABLE = importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")


@unittest.skipUnless(AVAILABLE, "run in a Qwen environment")
class TinyQwenInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import transformers
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from sdbench.backends.qwen import QwenBackend
        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(723)
        minor = int(transformers.__version__.split(".")[1])
        cls.family = "hivis" if minor >= 54 else "vispec"
        text = dict(vocab_size=151660, hidden_size=24, intermediate_size=48,
                    num_hidden_layers=2, num_attention_heads=3, num_key_value_heads=1,
                    max_position_embeddings=128, rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
                    bos_token_id=151643, eos_token_id=151645, use_sliding_window=False)
        vision = dict(depth=1, hidden_size=24, intermediate_size=48, num_heads=3,
                      patch_size=2, temporal_patch_size=1, spatial_merge_size=1,
                      window_size=4, out_hidden_size=24, fullatt_block_indexes=[0])
        extra = dict(vision_config=vision, image_token_id=151655,
                     video_token_id=151656, vision_start_token_id=151652,
                     vision_end_token_id=151653)
        config = Qwen2_5_VLConfig(**(dict(text_config=text, **extra) if cls.family == "hivis"
                                   else dict(**text, **extra)))
        config._attn_implementation = "eager"
        if cls.family == "hivis":
            config.text_config._attn_implementation = "eager"
        config.architectures = ["Qwen2_5_VLForConditionalGeneration"]
        cls.native = QwenBackend.__new__(QwenBackend)
        cls.native.torch, cls.native.device = torch, torch.device("cpu")
        cls.native.family = "native"
        cls.native.target = Qwen2_5_VLForConditionalGeneration(config).eval()
        cls.native.config = {"method": "ar"}

        sys.path.insert(0, str(ROOT / "third_party" / ("HiViS" if cls.family == "hivis" else "ViSpec")))
        if cls.family == "vispec":
            from vispec.model.modeling_qwen2_5_vl_kv import Qwen2_5_VLForConditionalGeneration as Target
            from vispec.model.spec_model_ours import SpecModel as Wrapper
            from vispec.model.cnets_ours import Model as Draft
            from vispec.model.configs import EConfig
            from vispec.model import utils
            from vispec.model.kv_cache import KVCache
        else:
            from hivis.model.modeling_qwen2_5_vl_kv import Qwen2_5_VLForConditionalGeneration as Target
            from hivis.model.model_hivis import EaModel as Wrapper
            from hivis.model.cnets_hivis import Model as Draft
            from hivis.model.configs import EConfig
            from hivis.model import utils_hivis as utils
            from hivis.model.kv_cache import KVCache
        target = Target(config).eval()
        target.load_state_dict(cls.native.target.state_dict(), strict=True)
        draft_config = EConfig(vocab_size=text["vocab_size"], hidden_size=24, intermediate_size=48,
                               num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=3,
                               max_position_embeddings=128)
        draft = Draft(draft_config, total_tokens=6, depth=2, top_k=2).eval()
        draft.init_tree()
        wrapper = Wrapper.__new__(Wrapper)
        torch.nn.Module.__init__(wrapper)
        backend = QwenBackend.__new__(QwenBackend)
        backend.torch, backend.device, backend.family = torch, torch.device("cpu"), cls.family
        backend.target, backend.draft, backend.model = target, draft, wrapper
        backend.total_token, backend.depth, backend.top_k = 6, 2, 2
        backend.utils, backend.KVCache = utils, KVCache
        backend.head = target.lm_head
        backend.config = {"method": cls.family, "max_context_tokens": 128}
        if cls.family == "vispec":
            wrapper.base_model, wrapper.spec_layer = target, draft
            backend.target_decoder, backend.rope_owner = target.model, target
        else:
            wrapper.embed_model, wrapper.base_model = target, target.model.language_model
            wrapper.ea_layer, wrapper.is_qwen_vl = draft, True
            backend.target_decoder, backend.rope_owner = target.model.language_model, target.model
        wrapper.eval()
        cls.custom = backend

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def inputs(self, images):
        torch = self.torch
        ids = [7, 8]
        for index in range(images):
            ids.extend([151652, 151655, 151655, 151655, 151655, 151653, 10])
            ids.extend([11] * (index + 1))
        ids.extend([12, 13])
        result = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if images:
            result["image_grid_thw"] = torch.tensor([[1, 2, 2]] * images)
            result["pixel_values"] = torch.arange(images * 4 * 12).reshape(images * 4, 12).float() / 100
        return result

    def check_outputs(self, images, suppress=None):
        generation = {"max_new_tokens": 5, "eos_token_ids": [], "suppress_tokens": suppress or []}
        inputs = self.inputs(images)
        with self.torch.inference_mode():
            expected = self.native._run_ar(inputs, generation)[0]
            ar = self.custom._run_ar(inputs, generation)[0]
            actual, reason, cycles, _ = self.custom._run_speculative(inputs, generation)
        self.assertEqual(ar, expected)
        self.assertEqual(actual, expected)
        self.assertEqual(reason, "length")
        self.assertTrue(all(c["proposal_count"] > 0 for c in cycles))
        self.assertEqual(actual, [t for c in cycles for t in c["committed_token_ids"]])
        return expected

    def test_text_only_native_custom_ar_and_sd_match(self):
        self.check_outputs(0)

    def test_single_image_native_custom_ar_and_sd_match(self):
        self.check_outputs(1)

    def test_two_images_unequal_history_segments_match_and_reset(self):
        first = self.check_outputs(2)
        self.check_outputs(0)
        self.assertEqual(self.check_outputs(2), first)

    def test_suppression_is_applied_to_target_before_root_and_verification(self):
        first = self.check_outputs(0)
        suppressed = self.check_outputs(0, [first[0]])
        self.assertNotIn(first[0], suppressed)

    def test_model_position_config_is_preserved_and_cache_capacity_is_independent(self):
        cfg = self.custom.target_decoder.config
        cfg = getattr(cfg, "text_config", cfg)
        self.assertEqual(cfg.max_position_embeddings, 128)
        self.custom._allocate_cache(17)
        self.assertTrue(all(storage.shape[-2] == 17 for storage in self.custom.cache_storage))
        self.assertEqual(cfg.max_position_embeddings, 128)

    @contextmanager
    def target_checkpoint(self, defect=None):
        """Save actual random target weights, optionally corrupt one parameter."""
        from safetensors.torch import load_file, save_file
        with tempfile.TemporaryDirectory(prefix="qwen-tiny-target-") as directory:
            self.native.target.save_pretrained(directory, safe_serialization=True)
            path = Path(directory) / "model.safetensors"
            if defect is not None:
                state = load_file(str(path))
                key = next(k for k in state if k.endswith("self_attn.q_proj.weight"))
                if defect == "missing":
                    del state[key]
                elif defect == "unexpected":
                    state["not_a_target_parameter"] = self.torch.ones(2)
                elif defect == "mismatched":
                    state[key] = state[key][:1]
                elif defect == "legacy_names":
                    state = {name.replace("model.language_model.", "model.")
                             .replace("model.visual.", "visual."): value
                             for name, value in state.items()}
                save_file(state, str(path), metadata={"format": "pt"})
            yield directory

    def strict_native_loader(self):
        from sdbench.backends import qwen
        self.assertTrue(hasattr(qwen, "load_target_strict"),
                        "native target loading must reject randomly initialized missing weights")
        return qwen.load_target_strict

    def test_native_target_loading_rejects_incomplete_or_incompatible_checkpoint(self):
        from transformers import Qwen2_5_VLForConditionalGeneration as Target
        load = self.strict_native_loader()
        for defect in ("missing", "unexpected", "mismatched"):
            with self.subTest(defect=defect), self.target_checkpoint(defect) as path:
                with self.assertRaisesRegex(RuntimeError, "target checkpoint"):
                    load(Target, path, local_files_only=True, ignore_mismatched_sizes=True)

    def test_native_complete_target_checkpoint_loads_identical_weights(self):
        from transformers import Qwen2_5_VLForConditionalGeneration as Target
        load = self.strict_native_loader()
        with self.target_checkpoint() as path:
            restored = load(Target, path, local_files_only=True)
        for name, value in self.native.target.state_dict().items():
            self.assertTrue(self.torch.equal(value, restored.state_dict()[name]), name)

    def test_native_tied_target_checkpoint_uses_transformers_tied_key_handling(self):
        import copy
        from transformers import Qwen2_5_VLForConditionalGeneration as Target
        config = copy.deepcopy(self.native.target.config)
        config.tie_word_embeddings = True
        if self.family == "hivis":
            config.text_config.tie_word_embeddings = True
        tied = Target(config).eval()
        with tempfile.TemporaryDirectory(prefix="qwen-tiny-tied-") as path:
            tied.save_pretrained(path, safe_serialization=True)
            restored = self.strict_native_loader()(Target, path, local_files_only=True)
        self.assertIs(restored.lm_head.weight, restored.get_input_embeddings().weight)

    def test_old_qwen_checkpoint_key_conversion_remains_native_and_complete(self):
        if self.family != "hivis":
            self.skipTest("TF 4.51 already uses the original checkpoint names")
        from transformers import Qwen2_5_VLForConditionalGeneration as Target
        with self.target_checkpoint("legacy_names") as path:
            for model_class in (Target, type(self.custom.target)):
                restored = self.strict_native_loader()(model_class, path, local_files_only=True)
                for name, value in self.native.target.state_dict().items():
                    self.assertTrue(self.torch.equal(value, restored.state_dict()[name]), name)

    def test_original_wrapper_rejects_bad_target_before_loading_draft(self):
        from unittest.mock import patch
        import importlib
        module = importlib.import_module(
            "vispec.model.spec_model_ours" if self.family == "vispec" else "hivis.model.model_hivis")
        wrapper = module.SpecModel if self.family == "vispec" else module.EaModel
        draft_key = "spec_model_path" if self.family == "vispec" else "ea_model_path"
        for defect in ("missing", "unexpected", "mismatched"):
            with self.subTest(defect=defect), self.target_checkpoint(defect) as path, \
                 patch.object(module, "hf_hub_download",
                              side_effect=RuntimeError("incorrectly continued to draft checkpoint")):
                with self.assertRaisesRegex(RuntimeError, "target checkpoint"):
                    wrapper.from_pretrained(
                        base_model_path=path, **{draft_key: "unused-draft"},
                        local_files_only=True, ignore_mismatched_sizes=True)


if __name__ == "__main__":
    unittest.main()
