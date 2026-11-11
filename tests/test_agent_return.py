"""CPU checks of the ReTurn backend (sdbench/backends/agent_return.py).

PYTHONPATH=. envs/qwen-msd/bin/python -m unittest tests.test_agent_return
- compaction gives the cropped backend's trees exactly when no row is pruned or dropped (positions already contiguous);
- with past turns and images, the drafter sees contiguous positions in the first proposal, the committed rows of later
  cycles and the tree rows;
- MSD: compacted crop runs and equals the crop when nothing is dropped;
- the inference-side visual rectifier equals the training module (scripts/method/train_visual_rectifier.py) and is applied
  to generated rows only.
"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HAS_TORCH = importlib.util.find_spec('torch') is not None
from tests.test_agent_crop import POLICY, prompt, later_cycles, run_cycles, IM_START, SYSTEM, USER, ASSISTANT


def hivis_pair(torch, n, H=48):
    """Cropped (original positions) and ReTurn (compacted) HiViS backends on one random FP64 drafter; each drafter call's
    position ids are logged below the chunk wrapper (None resolved as upstream does: cache length + offset)."""
    sys.path[:0] = [str(ROOT / 'third_party/MMSpec'), str(ROOT / 'third_party/HiViS')]
    from hivis.model.cnets_hivis import Model
    from hivis.model.configs import EConfig
    import hivis.model.utils_hivis as utils
    from sdbench.backends.agent_crop import AgentRectifierCropBackend
    from sdbench.backends.agent_return import AgentReturnBackend
    from sdbench.backends.hivis import chunk_draft_prefill, turn_draft_attention
    draft = Model(EConfig(vocab_size=151660, hidden_size=H, intermediate_size=96, num_hidden_layers=1, num_attention_heads=6,
                          num_key_value_heads=2, max_position_embeddings=4 * n, qkv_bias=True),
                  total_tokens=12, depth=3, top_k=4, residual_count=4).double().eval()
    draft.init_tree()
    head = torch.nn.Linear(H, 4000, bias=False).double()
    crop, ret = AgentRectifierCropBackend.__new__(AgentRectifierCropBackend), AgentReturnBackend.__new__(AgentReturnBackend)
    for b in (crop, ret):
        b.torch, b.device, b.family, b.utils, b.head = torch, torch.device('cpu'), 'hivis', utils, head
        b.config = dict(draft_turn_policy=POLICY, cross_turn_cache=False, draft_position_compaction=True)
        b.draft = deepcopy(draft)
        b.positions = log_positions(torch, b.draft)
        chunk_draft_prefill(b.draft, 16)
        turn_draft_attention(b.draft)
    ret._vcr = ret._gate = None
    return crop, ret


def log_positions(torch, draft, offset=True):
    """offset: HiViS adds draft.add to default positions; MSD uses the cache length alone."""
    calls, original = [], draft.forward

    def forward(hidden_states, *args, position_ids=None, past_key_values=None, **kwargs):
        if position_ids is None:
            past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
            position_ids = (torch.arange(past, past + hidden_states.shape[1]) + (draft.add if offset else 0))[None]
        calls.append(position_ids.flatten().tolist())
        return original(hidden_states, *args, position_ids=position_ids, past_key_values=past_key_values, **kwargs)

    draft.forward = forward
    return calls


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class CompactionTest(unittest.TestCase):
    def test_equals_crop_without_gaps(self):
        import torch
        torch.manual_seed(0)
        ids = [IM_START, SYSTEM] + list(range(100, 109)) + [IM_START, USER] + list(range(200, 220)) + [IM_START, ASSISTANT]
        n = len(ids)
        crop, ret = hivis_pair(torch, n)
        hidden, embeds = torch.randn(1, n, 48, dtype=torch.float64), torch.randn(1, n, 48, dtype=torch.float64)
        root, cycles = torch.tensor([[7]]), later_cycles(torch, 48)
        with torch.inference_mode():
            a, _ = run_cycles(crop, ids, hidden, embeds, root, cycles)
            c, _ = run_cycles(ret, ids, hidden, embeds, root, cycles)
        self.assertEqual(crop.positions, ret.positions)
        for x, y in zip(a, c):
            for i in range(4):
                self.assertTrue(torch.equal(x[i], y[i]))

    def test_contiguous_positions_with_images_and_dropped_turns(self):
        import torch
        torch.manual_seed(1)
        ids = prompt(5)
        n = len(ids)
        crop, ret = hivis_pair(torch, n)
        hidden, embeds = torch.randn(1, n, 48, dtype=torch.float64), torch.randn(1, n, 48, dtype=torch.float64)
        with torch.inference_mode():
            for b in (crop, ret):
                run_cycles(b, ids, hidden, embeds, torch.tensor([[7]]), later_cycles(torch, 48))
        depth = ret.draft.depth
        for b, gaps in ((ret, False), (crop, True)):
            rows = b.draft.stable_kv[0][0].shape[2]  # committed drafter rows after the last cycle
            seen = {p for c in b.positions for p in c}
            if gaps:
                self.assertGreater(max(seen), rows + depth + 5, 'the crop keeps original positions (gaps)')
            else:
                self.assertEqual({p for p in seen if p < rows}, set(range(rows)))
                self.assertLessEqual(max(seen), rows + depth, 'tree rows follow the committed rows')
                self.assertEqual(b.positions[0][0], 0)
        self.assertEqual(ret.draft.add, 0)


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class MsdCompactionTest(unittest.TestCase):
    def test_msd_return_runs_and_equals_crop_without_dropped_turns(self):
        import torch
        sys.path.insert(0, str(ROOT / 'third_party/MMSpec'))
        from method.msd.cnets import Model as Draft
        from method.msd.configs import Qwen2VLConfig
        from method.msd import utils
        from sdbench.backends.agent_crop import AgentMsdCropBackend
        from sdbench.backends.agent_return import AgentMsdReturnBackend
        from sdbench.backends.agent_msd import chunk_msd_prefill
        from sdbench.backends.hivis import turn_draft_attention
        utils.temp_cache.use_msd = True
        torch.manual_seed(4)
        H = 24
        for turns in (1, 5):
            ids = prompt(turns)
            n = len(ids)
            config = Qwen2VLConfig(vocab_size=151660, hidden_size=H, intermediate_size=48, num_hidden_layers=1, num_attention_heads=3,
                                   num_key_value_heads=1, max_position_embeddings=4 * n, rope_scaling={'type': 'mrope', 'mrope_section': [1, 1, 2]},
                                   bos_token_id=151643, eos_token_id=151645, use_sliding_window=False)
            draft = Draft(config, total_tokens=12, depth=3, top_k=4).double().eval()
            draft.init_tree()
            head = torch.nn.Linear(H, 4000, bias=False).double()
            crop, ret = AgentMsdCropBackend.__new__(AgentMsdCropBackend), AgentMsdReturnBackend.__new__(AgentMsdReturnBackend)
            for b in (crop, ret):
                b.torch, b.device, b.head = torch, torch.device('cpu'), head
                b.config = dict(draft_turn_policy=POLICY)
                b.draft = deepcopy(draft)
                b.positions = log_positions(torch, b.draft, offset=False)  # innermost: positions the drafter really gets
                b._crop = None
                b._map_positions()  # as __init__: position handling below the chunked prefill
                chunk_msd_prefill(b.draft, 16)
                turn_draft_attention(b.draft)
            hidden, embeds = torch.randn(1, n, H, dtype=torch.float64), torch.randn(1, n, H, dtype=torch.float64)
            with torch.inference_mode():
                a, _ = run_cycles(crop, ids, hidden, embeds, torch.tensor([[7]]), later_cycles(torch, H))
                c, _ = run_cycles(ret, ids, hidden, embeds, torch.tensor([[7]]), later_cycles(torch, H))
            self.assertEqual(len(c), 5)
            rows = ret.draft.stable_kv[0][0].shape[2]
            seen = {p for call in ret.positions for p in call}
            self.assertEqual({p for p in seen if p < rows}, set(range(rows)))
            self.assertLessEqual(max(seen), rows + ret.draft.depth, f'turns={turns}: tree rows must follow the committed rows')
            if turns > 2:
                self.assertGreater(max(p for call in crop.positions for p in call), rows + crop.draft.depth + 5)
            if turns == 1:  # the policy keeps every row: the position map is the identity
                for x, y in zip(a, c):
                    for i in range(4):
                        self.assertTrue(torch.equal(x[i], y[i]))


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class VisualRectifierTest(unittest.TestCase):
    def test_inference_equals_training_module_and_generated_rows_only(self):
        import torch
        from scripts.method.train_visual_rectifier import VisualRectifier
        from sdbench.backends.agent_return import AgentReturnBackend, SIGNAL_GROUPS
        torch.manual_seed(3)
        H, L, r = 32, 5, 4
        net = VisualRectifier.build(H, 2 * L, r, True)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn_like(p) * 0.3)
            net.mean.copy_(torch.randn(2 * L))
            net.std.copy_(torch.rand(2 * L) + 0.5)
        signals = {g: (torch.rand(L) * 0.2).tolist() for g in SIGNAL_GROUPS}
        s = torch.tensor([v for g in SIGNAL_GROUPS for v in signals[g]], dtype=torch.float64)
        h = torch.randn(6, H)
        expected = net(h, torch.log(s + 1e-4).float()[None])
        b = AgentReturnBackend.__new__(AgentReturnBackend)
        b.torch, b.device = torch, torch.device('cpu')
        b._vcr = {k: v.float() for k, v in net.state_dict().items()}
        z = ((torch.log(s + 1e-4).float() - b._vcr['mean']) / b._vcr['std'])[None]
        b._gate = (torch.sigmoid(z @ b._vcr['gate.weight'].T + b._vcr['gate.bias']), torch.sigmoid(z @ b._vcr['gate0.weight'].T + b._vcr['gate0.bias']))
        got = b._visual_delta(h)
        self.assertLess(float((got - expected.detach()).abs().max()), 1e-5)

        class Draft:
            stable_kv = None

            def topK_genrate(self, hidden_states, input_ids, *args, **kwargs):
                self.last = hidden_states
                return 'tree'
        b.draft = Draft()
        b._wrap_visual_rectifier()
        b.draft.topK_genrate(h, None)
        self.assertTrue(torch.equal(b.draft.last, h), 'first proposal (prompt rows) must stay uncorrected')
        b.draft.stable_kv = object()
        b.draft.topK_genrate(h, None)
        self.assertLess(float((b.draft.last - (h - expected)).abs().max()), 1e-5)


if __name__ == '__main__':
    unittest.main()
