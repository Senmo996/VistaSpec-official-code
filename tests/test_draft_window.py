"""Draft-only attention window for HiViS: masks the middle of the drafter's context, nothing else."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class DraftWindow(unittest.TestCase):
    def draft(self, layers=1):
        import torch
        d = SimpleNamespace(layers=[object()] * layers)
        d._prepare_decoder_attention_mask = lambda mask, shape, embeds, past: torch.zeros(1, 1, shape[1], shape[1] + past)
        return d

    def test_blocks_only_the_middle(self):
        import torch
        from sdbench.backends.hivis import window_draft_attention
        d = self.draft()
        window_draft_attention(d, sink=2, recent=3)
        mask = d._prepare_decoder_attention_mask(None, (1, 1), None, 9)  # 10 visible positions
        blocked = (mask[0, 0, 0] == torch.finfo(mask.dtype).min).tolist()
        self.assertEqual(blocked, [False, False, True, True, True, True, True, False, False, False])

    def test_short_context_unchanged(self):
        from sdbench.backends.hivis import window_draft_attention
        d = self.draft()
        window_draft_attention(d, sink=4, recent=8)
        self.assertTrue(bool((d._prepare_decoder_attention_mask(None, (1, 3), None, 5) == 0).all()))

    def test_multi_layer_drafter_rejected(self):
        from sdbench.backends.hivis import window_draft_attention
        with self.assertRaises(ValueError):
            window_draft_attention(self.draft(layers=2), sink=1, recent=1)


if __name__ == '__main__':
    unittest.main()
