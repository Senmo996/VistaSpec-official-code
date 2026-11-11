"""CPU checks of ReTurn position compaction (C2) for EAGLE-3 on Qwen3-VL (sdbench/backends/qwen3vl_return.py).

Run: PYTHONPATH=. envs/gemma/bin/python -m unittest tests.test_qwen3vl_return
- compact_positions of the cropped rows equals the target's own mRoPE index (transformers get_rope_index) computed on
  the cropped sequence, images included;
- the backend gives the drafter those prompt positions, and generated/tree rows continue right after them;
- without dropped rows, compaction changes nothing.
"""
import unittest

import torch

from sdbench.backends.eagle3_draft import Eagle3Draft
from sdbench.backends.hivis import turn_keep_mask
from sdbench.backends.qwen3vl_return import Qwen3VLReturnBackend, compact_positions
from tests.test_agent_crop import POLICY, prompt
from tests.test_qwen3vl_eagle3 import DRAFT, tiny_target

PAD = 151655
_MODEL = None


def rope_index(ids):
    """Target mRoPE positions [3, L] and delta, by the Hugging Face Qwen3-VL rule; every image is 4 tokens (grid 1x4x4,
    spatial merge 2)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = tiny_target().model
    t = torch.tensor([ids])
    types = (t == PAD).int()
    images = int(types.sum()) // 4
    pos, delta = _MODEL.get_rope_index(t, types, image_grid_thw=torch.tensor([[1, 4, 4]] * images) if images else None)
    return pos[:, 0], int(delta.reshape(-1)[0])


def backend(ids):
    b = Qwen3VLReturnBackend.__new__(Qwen3VLReturnBackend)
    b.torch, b.device, b._rectifier, b._rectify_context, b._compaction = torch, torch.device('cpu'), None, None, None
    b._vcr = b._gate = b._mass = None
    b.config = dict(draft_turn_policy=POLICY, draft_turn_crop=True, draft_position_compaction=True)
    b.draft = Eagle3Draft(DRAFT, torch.nn.Embedding(97, 32), total_token=12, depth=3, top_k=3, chunk=4).eval()
    b.draft.propose = lambda features, tokens: (features, tokens)  # record what the drafter would receive
    pos, delta = rope_index(ids)
    b.draft.begin(len(ids) + 32, pos, delta)
    state = dict(input_ids=torch.tensor([ids]), root=torch.tensor([[5]]), hidden=torch.randn(1, len(ids), 96))
    return b, state


class CompactPositionsTest(unittest.TestCase):
    def test_equals_rope_index_of_cropped_sequence(self):
        ids = prompt(5)
        keep = torch.tensor(turn_keep_mask(ids, **POLICY))
        self.assertFalse(bool(keep.all()))
        full, _ = rope_index(ids)
        kept_ids = [i for i, k in zip(ids, keep.tolist()) if k]
        expect, _ = rope_index(kept_ids)
        got, shift = compact_positions(full, keep)
        self.assertTrue(torch.equal(got, expect))
        self.assertLess(shift, 0)
        self.assertTrue(bool((full[:, keep] != got).any()))  # the crop leaves a gap that compaction closes

    def test_no_dropped_rows_is_identity(self):
        ids = prompt(1)
        full, _ = rope_index(ids)
        got, shift = compact_positions(full, torch.ones(len(ids), dtype=torch.bool))
        self.assertTrue(torch.equal(got, full))
        self.assertEqual(shift, 0)


class BackendTest(unittest.TestCase):
    def test_drafter_positions_follow_the_cropped_sequence(self):
        ids = prompt(5)
        b, state = backend(ids)
        with torch.no_grad():
            b._draft_tree(state, True)
        keep = turn_keep_mask(ids, **POLICY)
        kept_ids = [i for i, k in zip(ids, keep) if k]
        n = len(kept_ids)
        expect, _ = rope_index(kept_ids + [7, 8, 9])  # three generated text tokens after the prompt
        self.assertTrue(torch.equal(b.draft.prompt_positions, expect[:, :n]))
        self.assertTrue(torch.equal(b.draft.positions(0, n + 3), expect))
        self.assertEqual(b._compaction['runs'], 2)
        self.assertEqual(b.draft.crop.__func__, Eagle3Draft.crop)  # wrapper removed after the first proposal

    def test_without_dropped_turns_equals_original(self):
        ids = prompt(1)
        b, state = backend(ids)
        before = b.draft.prompt_positions.clone(), b.draft.positions(len(ids), 4)
        with torch.no_grad():
            b._draft_tree(state, True)
        self.assertTrue(torch.equal(b.draft.prompt_positions, before[0]))
        self.assertTrue(torch.equal(b.draft.positions(len(ids), 4), before[1]))


class VisualRectifierTest(unittest.TestCase):
    """C3 at inference equals the training network (scripts/method/train_visual_rectifier.py) on generated rows only."""

    def setUp(self):
        from unittest import mock
        from scripts.method.train_visual_rectifier import VisualRectifier
        from sdbench.backends.qwen3vl_eagle3 import Qwen3VLEagle3Backend
        torch.manual_seed(0)
        layers = 3
        self.net = VisualRectifier.build(32, 2 * layers, 4, True)
        with torch.no_grad():
            for p in self.net.parameters():
                p.copy_(torch.randn_like(p) * 0.5)
            self.net.mean.copy_(torch.randn(2 * layers))
            self.net.std.copy_(torch.rand(2 * layers) + 0.5)
        self.signals = {g: (torch.rand(layers) * 0.3).tolist() for g in ('hidden_image', 'hidden_text')}
        ids = prompt(5)
        b, self.state = backend(ids)
        b._vcr = {k: v.detach().float() for k, v in self.net.state_dict().items()}
        b._mass = mock.Mock()
        b._mass.collect.return_value = self.signals
        with mock.patch.object(Qwen3VLEagle3Backend, '_prefill_custom', return_value='state'):
            self.assertEqual(b._prefill_custom(dict(input_ids=torch.tensor([ids])), None), 'state')
        b._mass.arm.assert_called_once()
        self.assertEqual(b._mass.arm.call_args[0][0], len(ids) - 1)  # last prompt row
        self.b = b

    def test_generated_rows_follow_training_formula(self):
        b = self.b
        with torch.no_grad():
            b._draft_tree(self.state, True)
        self.assertEqual(b.draft.feature_transform, b._visual_transform)
        s = torch.tensor([v for g in ('hidden_image', 'hidden_text') for v in self.signals[g]], dtype=torch.float64)
        s = torch.log(s + 1e-4).float()[None]
        h = torch.randn(5, 32)
        with torch.no_grad():
            expect = h - self.net(h, s)
        kept = b.draft.kept
        self.assertTrue(torch.allclose(b._visual_transform(h, kept), expect, atol=1e-5))
        self.assertTrue(torch.allclose(b._visual_transform(h, kept + 7), expect, atol=1e-5))
        self.assertTrue(torch.equal(b._visual_transform(h, kept - 1), h))  # prompt rows stay uncorrected
        self.assertTrue(torch.equal(b._visual_transform(h, 0), h))


class AttentionMassTest(unittest.TestCase):
    def test_equals_hugging_face_attention(self):
        """Mass of a row inside a later prefill chunk, per layer and group, equals the HF eager attention weights."""
        from sdbench.backends.qwen3vl_return import Qwen3HiddenAttentionMass
        from tests.test_qwen3vl_eagle3 import bare_backend
        model = tiny_target()
        model.model.language_model.config._attn_implementation = 'eager'
        b = bare_backend(model)
        n, img = 14, [4, 5, 6, 7]
        ids = torch.randint(0, 80, (1, n))
        ids[0, img] = 90
        mask = ids == 90
        embeds = b.language.embed_tokens(ids).clone()
        embeds[mask] = torch.randn(len(img), 32)
        deep = [torch.randn(len(img), 32), torch.randn(len(img), 32)]
        pos = torch.arange(n)[None, None].expand(3, 1, n).clone()
        pos[1, 0, img] = torch.tensor([4, 4, 5, 5])
        pos[2, 0, img] = torch.tensor([4, 5, 4, 5])
        row = 11
        hidden = torch.zeros(n, dtype=torch.bool)
        hidden[[1, 2, 4, 5, 6]] = True
        groups = dict(hidden_image=mask[0] & hidden, hidden_text=~mask[0] & hidden)
        mass = Qwen3HiddenAttentionMass(b)
        with torch.no_grad():
            ref = b.language(inputs_embeds=embeds, position_ids=pos, visual_pos_masks=mask, deepstack_visual_embeds=deep,
                             output_attentions=True, return_dict=True)
            b.cache_storage = [torch.empty(2, 1, 2, 32, 8) for _ in b.language.layers]
            counts = [0] + mask[0].long().cumsum(0).tolist()
            mass.arm(row, groups)
            for begin in range(0, n, 5):
                end = min(begin + 5, n)
                vis = dict(mask=mask[0, begin:end], deepstack=[d[counts[begin]:counts[end]] for d in deep])
                b._forward(embeds[:, begin:end], pos[..., begin:end], begin, visual=vis)
            got = mass.collect()
        for layer, att in enumerate(ref.attentions):
            p = att[0, :, row].mean(0)
            for name, m in groups.items():
                self.assertAlmostEqual(got[name][layer], float(p[m].sum()), places=5)


if __name__ == '__main__':
    unittest.main()
