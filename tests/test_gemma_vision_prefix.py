"""Real tiny multimodal Gemma: bidirectional image blocks across cached turns."""
import unittest

import torch
from transformers.models.gemma4_unified.configuration_gemma4_unified import (
    Gemma4UnifiedConfig, Gemma4UnifiedVisionConfig)
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForConditionalGeneration

from tests.test_gemma_cached_backend import RoundCacheTests
from sdbench.backends.gemma_memory import make_rollback_cache


class VisionPrefixTests(unittest.TestCase):
    def test_real_images_global_masks_and_restored_sliding_tails(self):
        helper = RoundCacheTests()
        text = helper.model().config
        text.use_bidirectional_attention = 'vision'
        text.sliding_window = 8
        cfg = Gemma4UnifiedConfig(text_config=text,
            vision_config=Gemma4UnifiedVisionConfig(patch_size=2, pooling_kernel_size=1,
                mm_embed_dim=16, mm_posemb_size=8, output_proj_dims=16),
            image_token_id=50, boi_token_id=51, eoi_token_id=52)
        cfg._attn_implementation = 'eager'
        model = Gemma4UnifiedForConditionalGeneration(cfg).float().eval()
        backend = helper.backend(model)
        backend._unstable_suffix_ids = [31, 32, 33, 34]
        stable, pixels = [], []
        with torch.inference_mode():
            for turn in range(4):
                stable += [3, 50, 50, 50, 4, 5]
                pixels.append(torch.randn(3, 12))
                args = helper.inputs(stable + backend._unstable_suffix_ids)
                args.update(pixel_values=torch.stack(pixels),
                    image_position_ids=torch.tensor([[[0, 0], [1, 0], [1, 1]]] * len(pixels)),
                    mm_token_type_ids=(args['input_ids'] == 50).long())
                expected = model(**args, past_key_values=make_rollback_cache(model.config, rollback_tokens=7))
                backend._begin_round(helper.request(turn))
                actual = backend._decode_target(**args, past_key_values=backend._new_cache())
                torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
                for x, y in zip(actual.hidden_states, expected.hidden_states):
                    torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
                self.assertEqual(backend.round_info['reused_images'], turn)
                n = len(stable) + 4
                backend._decode_target(input_ids=torch.tensor([[9] * 12]),
                    position_ids=torch.arange(n, n + 12)[None],
                    attention_mask=torch.ones(1, n + 12, dtype=torch.long),
                    past_key_values=backend.checkpoint.cache, use_cache=True)
                backend.checkpoint.restore()
                stable += [9] * 12


if __name__ == '__main__':
    unittest.main()
