"""CPU regressions for Qwen upstream patches; no weights or CUDA required."""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "run with envs/qwen-vispec/bin/python")
class UpstreamPatches(unittest.TestCase):
    def build_mask(self, ids):
        import torch
        path = ROOT / "third_party/HiViS/hivis/model/utils_hivis.py"
        tree = ast.parse(path.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_mask")
        scope = {"torch": torch}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
        return scope["build_mask"](torch.tensor(ids)).tolist()

    def test_hivis_multiimage_preserves_each_original_span_rule(self):
        s, i, e = 151652, 151655, 151653
        ids = [7, s, i, i, e, 8, 9, s, i, e, 10, 11]
        try:
            mask = self.build_mask(ids)
        except RuntimeError as error:
            self.fail(f"multiple image spans must be supported: {error}")
        # The trained upstream drafter also omits the token after each vision_end.
        self.assertEqual(mask, [True, False, False, False, False, False,
                                True, False, False, False, False, True])

    def test_hivis_text_only_and_single_image(self):
        self.assertEqual(self.build_mask([7, 8, 9]), [True, True, True])
        self.assertEqual(self.build_mask([7, 151652, 151655, 151653, 8, 9]),
                         [True, False, False, False, False, True])

    def test_hivis_rejects_malformed_image_span(self):
        with self.assertRaisesRegex(ValueError, "vision"):
            self.build_mask([7, 151652, 151655, 8, 9])

    def test_vispec_two_images_with_unequal_text_segments(self):
        import torch
        sys.path.insert(0, str(ROOT / "third_party/ViSpec"))
        from vispec.model.cnets_ours import Model
        from vispec.model.configs import EConfig
        config = EConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=2, max_position_embeddings=64)
        model = Model(config, total_tokens=6, top_k=2, depth=1, num_q=2).eval()
        # The image mask is shifted internally because EAGLE uses next-token embeddings.
        image_mask = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.bool)
        hidden = torch.randn(1, 12, 16)
        with torch.inference_mode():
            try:
                output = model(hidden, input_ids=torch.arange(12)[None],
                               image_mask=image_mask, use_cache=True)[0]
            except RuntimeError as error:
                self.fail(f"unequal multi-image segments must retain aligned scatter rows: {error}")
        self.assertEqual(tuple(output.shape), (1, 12, 16))
        self.assertTrue(torch.isfinite(output).all())

    def test_vispec_rejects_incomplete_checkpoint(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import mock_open, patch
        sys.path.insert(0, str(ROOT / "third_party/ViSpec"))
        from vispec.model import spec_model_ours

        class Draft(torch.nn.Linear):
            def init_tree(self):
                pass
        head = torch.nn.Linear(2, 2)
        base = SimpleNamespace(config=SimpleNamespace(), lm_head=head, dtype=torch.float32,
                               model=SimpleNamespace(layers=[
                                   SimpleNamespace(self_attn=SimpleNamespace(q_proj=head))]))
        with patch.object(spec_model_ours, "Model", return_value=Draft(2, 2)), \
             patch.object(spec_model_ours.AutoTokenizer, "from_pretrained", return_value=None), \
             patch.object(spec_model_ours.EConfig, "from_pretrained", return_value=None), \
             patch("builtins.open", mock_open(read_data='{"bias":true}')):
            for state in ({}, None, []):
                with self.subTest(state=state):
                    with self.assertRaisesRegex(RuntimeError, "checkpoint|state_dict"):
                        spec_model_ours.SpecModel(base, "unused", "unused", 6, 1, 2, 1.0, state)


if __name__ == "__main__":
    unittest.main()
