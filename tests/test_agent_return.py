"""CPU checks of the ReTurn backend (sdbench/backends/agent_return.py).

PYTHONPATH=. envs/qwen-msd/bin/python -m unittest tests.test_agent_return
- compaction gives the cropped backend's trees exactly when no row is pruned or dropped (positions already contiguous);
- with past turns and images, the drafter sees contiguous positions in the first proposal, the committed rows of later
  cycles and the tree rows;
- MSD: compacted crop runs and equals the crop when nothing is dropped;
- the inference-side visual rectifier equals the training module (scripts/method/train_visual_rectifier.py) and is applied
  to generated rows only;
- MSD + visual rectifier: the file must match drafter, positions and the visual variant; the prefill arms the attention
  signals on the last prompt row with the crop's hidden rows; trees equal those of the uncorrected MSD backend fed the
  corrected features in later cycles, and the first proposal is untouched.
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


def msd_draft(torch, n, H=24):
    sys.path.insert(0, str(ROOT / 'third_party/MMSpec'))
    from method.msd.cnets import Model as Draft
    from method.msd.configs import Qwen2VLConfig
    from method.msd import utils
    utils.temp_cache.use_msd = True
    config = Qwen2VLConfig(vocab_size=151660, hidden_size=H, intermediate_size=48, num_hidden_layers=1, num_attention_heads=3,
                           num_key_value_heads=1, max_position_embeddings=4 * n, rope_scaling={'type': 'mrope', 'mrope_section': [1, 1, 2]},
                           bos_token_id=151643, eos_token_id=151645, use_sliding_window=False)
    draft = Draft(config, total_tokens=12, depth=3, top_k=4).double().eval()
    draft.init_tree()
    return draft


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class MsdVisualRectifierTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        import torch
        from scripts.method.train_visual_rectifier import VisualRectifier
        torch.manual_seed(5)
        self.H, self.L = 24, 4
        self.net = VisualRectifier.build(self.H, 2 * self.L, 3, True)
        with torch.no_grad():
            for q in self.net.parameters():
                q.copy_(torch.randn_like(q) * 0.3)
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def saved(self, **change):
        import torch
        meta = dict(states=dict(visual=self.net.state_dict()), signal_groups=['hidden_image', 'hidden_text'], positions='compact',
                    drafter='msd', train_tasks=[], val_tasks=[])
        meta.update(change)
        f = self.path / f'v{len(list(self.path.iterdir()))}.pt'
        torch.save(meta, f)
        return str(f)

    def backend(self, draft):
        import torch
        from sdbench.backends.agent_return import AgentMsdReturnBackend
        from sdbench.backends.agent_msd import chunk_msd_prefill
        from sdbench.backends.hivis import turn_draft_attention
        b = AgentMsdReturnBackend.__new__(AgentMsdReturnBackend)
        b.torch, b.device, b.head = torch, torch.device('cpu'), self.head
        b.config = dict(draft_turn_policy=POLICY)
        b.draft = draft
        b._crop = None
        b._map_positions()
        chunk_msd_prefill(b.draft, 16)
        turn_draft_attention(b.draft)
        return b

    def test_file_checks(self):
        import torch
        from unittest import mock
        from sdbench.backends.agent_return import AgentMsdReturnBackend
        self.head = torch.nn.Linear(self.H, 4000, bias=False).double()
        b = AgentMsdReturnBackend.__new__(AgentMsdReturnBackend)
        b.torch, b.device = torch, torch.device('cpu')

        class Draft:
            stable_kv = None

            def topK_genrate(self, *a, **k):
                return 'tree'
        with mock.patch('sdbench.backends.agent_return.HiddenAttentionMass'):
            for bad in (dict(path=self.saved(drafter='hivis'), variant='visual'), dict(path=self.saved(positions='orig'), variant='visual'),
                        dict(path=self.saved(), variant='constant'), dict(path=self.saved())):
                b.draft = Draft()
                with self.assertRaises(ValueError):
                    b._setup_visual_rectifier(bad, 'msd', 'compact')
            b.draft = Draft()
            b._setup_visual_rectifier(dict(path=self.saved(), variant='visual'), 'msd', 'compact')
            self.assertIsNotNone(b._vcr)
            self.assertIsNone(b._gate)

    def test_prefill_signals_and_generated_rows_only(self):
        import torch
        from unittest import mock
        from sdbench.backends.agent_crop import AgentMsdCropBackend
        from sdbench.backends.agent_return import IMAGE_PAD, SIGNAL_GROUPS
        from sdbench.backends.hivis import turn_keep_mask
        self.head = torch.nn.Linear(self.H, 4000, bias=False).double()
        ids = prompt(5)
        n = len(ids)
        draft = msd_draft(torch, n, self.H)
        plain, rect = self.backend(deepcopy(draft)), self.backend(deepcopy(draft))
        with mock.patch('sdbench.backends.agent_return.HiddenAttentionMass'):
            rect._setup_visual_rectifier(dict(path=self.saved(), variant='visual'), 'msd', 'compact')
        armed = {}
        signals = {g: (torch.rand(self.L) * 0.2).tolist() for g in SIGNAL_GROUPS}
        rect._mass = mock.Mock(arm=lambda row, groups: armed.update(row=row, groups=groups), collect=lambda: signals)
        with mock.patch.object(AgentMsdCropBackend, '_prefill_custom', return_value='state'):
            self.assertEqual(rect._prefill_custom(dict(input_ids=torch.tensor([ids])), None), 'state')
        keep = torch.tensor(turn_keep_mask(ids, **POLICY))
        image = torch.tensor(ids) == IMAGE_PAD
        self.assertEqual(armed['row'], n - 1)
        self.assertTrue(torch.equal(armed['groups']['hidden_image'], image & ~keep))
        self.assertTrue(torch.equal(armed['groups']['hidden_text'], ~image & ~keep))
        self.assertGreater(int((image & ~keep).sum()), 0, 'the test prompt must hide past images')
        s = torch.tensor([v for g in SIGNAL_GROUPS for v in signals[g]], dtype=torch.float64)
        hidden, embeds = torch.randn(1, n, self.H, dtype=torch.float64), torch.randn(1, n, self.H, dtype=torch.float64)
        cycles = later_cycles(torch, self.H)
        corrected = []
        with torch.no_grad():
            for new_ids, new_hidden, new_root in cycles:
                delta = self.net(new_hidden.float(), torch.log(s + 1e-4).float()[None])  # the correction itself
                corrected.append((new_ids, new_hidden - delta.double(), new_root))
        with torch.inference_mode():
            a, _ = run_cycles(plain, ids, hidden, embeds, torch.tensor([[7]]), corrected)
            c, _ = run_cycles(rect, ids, hidden, embeds, torch.tensor([[7]]), cycles)
            u, _ = run_cycles(self.backend(deepcopy(draft)), ids, hidden, embeds, torch.tensor([[7]]), cycles)
        for i in range(4):
            self.assertTrue(torch.equal(a[0][i], c[0][i]), 'first proposal (prompt rows) must stay uncorrected')
        for x, y in zip(a[1:], c[1:]):
            for i in range(4):
                self.assertTrue(torch.allclose(x[i].double(), y[i].double(), atol=1e-6) if x[i].is_floating_point() else torch.equal(x[i], y[i]))
        self.assertTrue(any(not torch.equal(x[0], y[0]) for x, y in zip(u[1:], c[1:])), 'the correction must change some later tree')


if __name__ == '__main__':
    unittest.main()
