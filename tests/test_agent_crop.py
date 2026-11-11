"""CPU checks: the cropped turn-aware drafter context gives the same trees as the masked one, cycle by cycle.

HiViS and MSD (envs/qwen-msd):  PYTHONPATH=. envs/qwen-msd/bin/python -m unittest tests.test_agent_crop
Qwen3-VL EAGLE-3 (envs/gemma):  PYTHONPATH=. envs/gemma/bin/python -m unittest tests.test_agent_crop.Eagle3CropTest
Random-weight single-layer drafters in FP64 (EAGLE-3 in FP32), prompts with past turns holding image spans, chunked
prefill, then several later cycles with committed tokens; the masked runs use the unchanged project code paths.
"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec('torch') is not None
IM_START, SYSTEM, USER, ASSISTANT = 151644, 8948, 872, 77091
VSTART, PAD, VEND = 151652, 151655, 151653
POLICY = dict(observations=2, replies=2)


def prompt(turns, text=7, image=4):
    ids = [IM_START, SYSTEM] + [100 + i for i in range(9)]
    def user(k):
        return [IM_START, USER] + [200 + k] * text + [VSTART] + [PAD] * image + [VEND] + [210 + k] * 2
    for k in range(turns):
        ids += user(k) + [IM_START, ASSISTANT] + [300 + k] * text
    return ids + user(turns) + [IM_START, ASSISTANT]


def later_cycles(torch, size, steps=(3, 1, 4, 2)):
    g = torch.Generator().manual_seed(5)
    return [(torch.randint(0, 4000, (1, m), generator=g), torch.randn(1, m, size, generator=g, dtype=torch.float64),
             torch.randint(0, 4000, (1, 1), generator=g)) for m in steps]


def record(draft):
    """Keep the last row of every drafter call: equal trees alone can hide a wrong row (near-tie scores)."""
    outputs, original = [], draft.forward

    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        outputs.append(result[0][:, -1].clone())
        return result

    draft.forward = forward
    return outputs


def assert_same_outputs(test, a, b, tol=1e-12):
    test.assertEqual(len(a), len(b))
    for x, y in zip(a, b):
        test.assertLess(float((x - y).abs().max()), tol, [float((p - q).abs().max()) for p, q in zip(a, b)])


def run_cycles(backend, ids, hidden, embeds, root, cycles):
    torch = backend.torch
    state = dict(input_ids=torch.tensor([ids]), draft_input_ids=torch.tensor([ids]), hidden=hidden, embeds=embeds, root=root)
    trees = [backend._draft_tree(state, True)]
    for new_ids, new_hidden, new_root in cycles:
        state['input_ids'] = torch.cat((state['input_ids'], new_ids), dim=1)
        state['hidden'], state['root'] = new_hidden, new_root
        trees.append(backend._draft_tree(state, False))
    return trees, state


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class HivisCropTest(unittest.TestCase):
    def test_crop_equals_mask(self):
        import torch
        sys.path[:0] = [str(ROOT / 'third_party/MMSpec'), str(ROOT / 'third_party/HiViS')]
        from hivis.model.cnets_hivis import Model
        from hivis.model.configs import EConfig
        import hivis.model.utils_hivis as utils
        from sdbench.backends.agent_crop import AgentRectifierCropBackend
        from sdbench.backends.hivis import HivisBackend, chunk_draft_prefill, turn_draft_attention
        torch.manual_seed(0)
        H = 48
        for turns in (1, 5):
            ids = prompt(turns)
            n = len(ids)
            draft = Model(EConfig(vocab_size=151660, hidden_size=H, intermediate_size=96, num_hidden_layers=1, num_attention_heads=6,
                                  num_key_value_heads=2, max_position_embeddings=4 * n, qkv_bias=True),
                          total_tokens=12, depth=3, top_k=4, residual_count=4).double().eval()
            draft.init_tree()
            head = torch.nn.Linear(H, 4000, bias=False).double()
            masked, cropped = HivisBackend.__new__(HivisBackend), AgentRectifierCropBackend.__new__(AgentRectifierCropBackend)
            for b in (masked, cropped):
                b.torch, b.device, b.family, b.utils, b.head = torch, torch.device('cpu'), 'hivis', utils, head
                b.config = dict(draft_turn_policy=POLICY, cross_turn_cache=False)
                b.draft = deepcopy(draft)
                chunk_draft_prefill(b.draft, 16)
                turn_draft_attention(b.draft)  # installed by HivisBackend for every policy run; inactive when cropping
            out_masked, out_cropped = record(masked.draft), record(cropped.draft)
            hidden, embeds = torch.randn(1, n, H, dtype=torch.float64), torch.randn(1, n, H, dtype=torch.float64)
            root, cycles = torch.tensor([[7]]), later_cycles(torch, H)
            with torch.inference_mode():
                a, sa = run_cycles(masked, ids, hidden, embeds, root, cycles)
                c, sc = run_cycles(cropped, ids, hidden, embeds, root, cycles)
            self.assertEqual(len(a), 5)
            for x, y in zip(a, c):
                for i in range(4):
                    self.assertTrue(torch.equal(x[i], y[i]), f'turns={turns} part={i}')
            assert_same_outputs(self, out_masked, out_cropped)
            if turns > 2:
                self.assertLess(cropped.draft.stable_kv[0][0].shape[2], masked.draft.stable_kv[0][0].shape[2])
            self.assertEqual(sc['draft_turn_visible']['context'], 'crop')


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class MsdCropTest(unittest.TestCase):
    def test_crop_equals_mask(self):
        import torch
        sys.path.insert(0, str(ROOT / 'third_party/MMSpec'))
        from method.msd.cnets import Model as Draft
        from method.msd.configs import Qwen2VLConfig
        from method.msd import utils
        from sdbench.backends.agent_crop import AgentMsdCropBackend
        from sdbench.backends.agent_msd import AgentMsdBackend, chunk_msd_prefill
        from sdbench.backends.hivis import turn_draft_attention
        utils.temp_cache.use_msd = True
        torch.manual_seed(1)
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
            masked, cropped = AgentMsdBackend.__new__(AgentMsdBackend), AgentMsdCropBackend.__new__(AgentMsdCropBackend)
            for b in (masked, cropped):
                b.torch, b.device, b.head = torch, torch.device('cpu'), head
                b.config = dict(draft_turn_policy=POLICY)
                b.draft = deepcopy(draft)
            chunk_msd_prefill(masked.draft, 16)
            turn_draft_attention(masked.draft)
            # as AgentMsdCropBackend.__init__ leaves it: position map below the chunked prefill
            cropped._crop = None
            cropped._map_positions()
            chunk_msd_prefill(cropped.draft, 16)
            turn_draft_attention(cropped.draft)
            out_masked, out_cropped = record(masked.draft), record(cropped.draft)
            hidden, embeds = torch.randn(1, n, H, dtype=torch.float64), torch.randn(1, n, H, dtype=torch.float64)
            root, cycles = torch.tensor([[7]]), later_cycles(torch, H)
            with torch.inference_mode():
                a, _ = run_cycles(masked, ids, hidden, embeds, root, cycles)
                c, _ = run_cycles(cropped, ids, hidden, embeds, root, cycles)
            for x, y in zip(a, c):
                for i in range(4):
                    self.assertTrue(torch.equal(x[i], y[i]), f'turns={turns} part={i}')
            # upstream MSD attention takes its softmax in float32: dropping zero-weight columns changes rounding there
            assert_same_outputs(self, out_masked, out_cropped, tol=1e-6)
            if turns > 2:
                self.assertLess(cropped.draft.stable_kv[0][0].shape[2], masked.draft.stable_kv[0][0].shape[2])


def _transformers_at_least(version):
    try:
        import transformers
        return tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= version
    except Exception:
        return False


@unittest.skipUnless(HAS_TORCH and _transformers_at_least((4, 57)), 'Qwen3-VL backend needs envs/gemma')
class Eagle3CropTest(unittest.TestCase):
    def test_crop_equals_column_bias_with_rectifier(self):
        import torch
        from sdbench.backends.eagle3_draft import Eagle3Draft
        from sdbench.backends.qwen3vl_eagle3 import Qwen3VLEagle3Backend
        torch.manual_seed(2)
        c = dict(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=48, rms_norm_eps=1e-6,
                 num_hidden_layers=1, vocab_size=151660, draft_vocab_size=40, rope_theta=5e6,
                 rope_scaling=dict(mrope_interleaved=True, mrope_section=[2, 1, 1], rope_type='default'))
        embed = torch.nn.Embedding(151660, 32)
        draft = Eagle3Draft(c, embed, total_token=12, depth=3, top_k=4, chunk=16).eval()
        rect = dict(down=torch.randn(4, 32) * 0.1, up=torch.randn(32, 4) * 0.1, scale=torch.randn(2, 32) * 0.1,
                    bias=torch.randn(2, 32) * 0.1, scope='generated', gain=1.0)
        for turns in (1, 5):
            ids = prompt(turns)
            n = len(ids)
            pos = torch.arange(n)[None].expand(3, -1).clone()
            pos[1:, 20:24] -= 2  # image-like rows on the spatial axes
            runs = []
            for crop in (False, True):
                b = Qwen3VLEagle3Backend.__new__(Qwen3VLEagle3Backend)
                b.torch, b.device = torch, torch.device('cpu')
                b.config = dict(draft_turn_policy=POLICY, draft_turn_crop=crop)
                b.draft = deepcopy(draft)
                b._rectifier, b._rectify_context = rect, (1, 3, None)
                b.draft.begin(4 * n, pos, delta=-3)
                hidden = torch.randn(1, n, 96, generator=torch.Generator().manual_seed(9))
                cycles = [(t, torch.randn(1, m.shape[1], 96, generator=torch.Generator().manual_seed(k)), r)
                          for k, (t, m, r) in enumerate(later_cycles(torch, 1))]
                with torch.no_grad():
                    trees, _ = run_cycles(b, ids, hidden, None, torch.tensor([[7]]), cycles)
                runs.append((trees, b.draft.length))
            (a, la), (k, lk) = runs
            for x, y in zip(a, k):
                self.assertTrue(torch.equal(x[0], y[0]), f'turns={turns}')
                self.assertTrue(torch.equal(x[1], y[1]))
            if turns > 2:
                self.assertLess(lk, la)


if __name__ == '__main__':
    unittest.main()


class RectifierGateTest(unittest.TestCase):
    def test_gate_switches_rectifier_per_benchmark(self):
        from types import SimpleNamespace
        from sdbench.backends.agent_crop import _gated_generate, _split_gate

        class Parent:
            def _generate(self, request, start):
                self.seen = self._rectifier
                return {'metadata': {'execution': {}}}, []

        b = Parent()
        b.config, b._rectifier, b._context = {'draft_rectifier_benchmarks': ['balrog', 'crafter']}, 'R', ('stale',)
        game = {'benchmark': 'balrog-stage2', 'task_id': 'crafter-s1'}
        desk = {'benchmark': 'osworld', 'task_id': 'x'}
        r, _ = _gated_generate(b, Parent, game, 0)
        self.assertEqual(b.seen, 'R')
        self.assertTrue(r['metadata']['execution']['draft_rectifier_gate']['applied'])
        r, _ = _gated_generate(b, Parent, desk, 0)
        self.assertIsNone(b.seen)
        self.assertIsNone(b._context)
        self.assertEqual(b._rectifier, 'R')  # restored for the next request
        self.assertFalse(r['metadata']['execution']['draft_rectifier_gate']['applied'])
        self.assertEqual(r['metadata']['execution']['draft_turn_context'], 'crop')
        with self.assertRaises(ValueError):
            _split_gate({'draft_rectifier_benchmarks': ['balrog']})  # gate without a rectifier
        cfg, gate = _split_gate({'draft_rectifier_benchmarks': ['osworld'], 'draft_feature_rectifier': {'path': 'p'}})
        self.assertEqual(gate, ['osworld'])
        self.assertNotIn('draft_rectifier_benchmarks', cfg)
