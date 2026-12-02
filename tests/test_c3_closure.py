"""CPU regression tests for C3 evidentiary closure components (Exps 1, 2, 3).

Run with:
  env CUDA_VISIBLE_DEVICES='' PYTHONPATH=. envs/qwen-msd/bin/python -B -m unittest tests.test_c3_closure -v
"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HAS_TORCH = importlib.util.find_spec('torch') is not None

from scripts.method.run_c3_closure import BENCHES, filter_lobo_items
from tests.test_agent_crop import ASSISTANT, IM_START, POLICY, SYSTEM, USER, later_cycles, prompt, run_cycles
from tests.test_agent_return import log_positions


class LoboFilterTest(unittest.TestCase):
    def test_lobo_filter_strictly_excludes_benchmark_and_tasks(self):
        fake_items = []
        for b in BENCHES:
            for idx in range(3):
                fake_items.append({'benchmark': b, 'task_id': f'{b}-train-{idx}', 'split': 'train'})
            for idx in range(2):
                fake_items.append({'benchmark': b, 'task_id': f'{b}-val-{idx}', 'split': 'val'})

        for exclude in BENCHES:
            for rtype in ('smoke', 'formal'):
                tr, va, ho = filter_lobo_items(fake_items, exclude, run_type=rtype)
                self.assertTrue(all(x['benchmark'] != exclude for x in tr))
                self.assertTrue(all(x['benchmark'] != exclude for x in va))
                self.assertTrue(all(x['benchmark'] == exclude and x['split'] == 'val' for x in ho))
                seen_ids = {x['task_id'] for x in tr + va}
                held_ids = {x['task_id'] for x in ho}
                self.assertFalse(seen_ids & held_ids)
                if rtype == 'smoke':
                    self.assertEqual(len(tr), 3)
                    self.assertEqual(len(va), 3)
                    self.assertEqual(len(ho), 1)
                else:
                    self.assertEqual(len(tr), 9)
                    self.assertEqual(len(va), 6)
                    self.assertEqual(len(ho), 2)


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class AgentReturnMseBackendTest(unittest.TestCase):
    def test_config_validation_and_worker_registry(self):
        from sdbench import worker
        from sdbench.backends.agent_return_mse import AgentReturnMseBackend

        with self.assertRaises(ValueError):
            AgentReturnMseBackend({'backend': 'qwen-agent-return-mse', 'draft_position_compaction': False})
        with self.assertRaises(ValueError):
            AgentReturnMseBackend({
                'backend': 'qwen-agent-return-mse',
                'draft_position_compaction': True,
                'draft_feature_rectifier': {'path': 'dummy.pt', 'scope': 'all'},
            })
        with self.assertRaises(ValueError):
            AgentReturnMseBackend({
                'backend': 'qwen-agent-return-mse',
                'draft_position_compaction': True,
                'draft_feature_rectifier': {'path': 'dummy.pt', 'scope': 'generated'},
                'draft_visual_rectifier': {'path': 'vcr.pt', 'variant': 'visual'},
            })
        # Verify worker registry routes qwen-agent-return-mse to AgentReturnMseBackend
        with unittest.mock.patch('sdbench.backends.agent_return_mse.AgentReturnMseBackend', return_value='ok_mse') as m:
            got = worker.build_backend({'backend': 'qwen-agent-return-mse'})
            self.assertEqual(got, 'ok_mse')
            m.assert_called_once()

    def test_compacted_positions_and_mse_rectifier_generated_rows_only(self):
        import math
        import torch
        sys.path[:0] = [str(ROOT / 'third_party/MMSpec'), str(ROOT / 'third_party/HiViS')]
        from hivis.model.cnets_hivis import Model
        from hivis.model.configs import EConfig
        import hivis.model.utils_hivis as utils
        from sdbench.backends.agent_return import AgentReturnBackend, IMAGE_PAD
        from sdbench.backends.agent_return_mse import AgentReturnMseBackend
        from sdbench.backends.hivis import chunk_draft_prefill, turn_draft_attention, turn_keep_mask

        torch.manual_seed(7)
        H, rnk = 48, 6
        ids = prompt(5)
        n = len(ids)
        draft = Model(
            EConfig(
                vocab_size=151660, hidden_size=H, intermediate_size=96, num_hidden_layers=1,
                num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=4 * n, qkv_bias=True,
            ),
            total_tokens=12, depth=3, top_k=4, residual_count=4,
        ).double().eval()
        draft.init_tree()
        head = torch.nn.Linear(H, 4000, bias=False).double()

        plain = AgentReturnBackend.__new__(AgentReturnBackend)
        mse = AgentReturnMseBackend.__new__(AgentReturnMseBackend)
        for b in (plain, mse):
            b.torch, b.device, b.family, b.utils, b.head = torch, torch.device('cpu'), 'hivis', utils, head
            b.config = dict(draft_turn_policy=POLICY, cross_turn_cache=False, draft_position_compaction=True)
            b.draft = deepcopy(draft)
            b.positions = log_positions(torch, b.draft)
            chunk_draft_prefill(b.draft, 16)
            turn_draft_attention(b.draft)
            b._vcr = b._gate = b._signals = b._mass = None
        plain._rectifier = plain._context = None

        down = torch.randn(rnk, H, dtype=torch.float32) * 0.3
        up = torch.randn(H, rnk, dtype=torch.float32) * 0.3
        scale = torch.randn(2, H, dtype=torch.float32) * 0.2
        bias = torch.randn(2, H, dtype=torch.float32) * 0.2
        mse._rectifier = dict(
            down=down, up=up, scale=scale, bias=bias,
            benchmarks=['balrog', 'sokoban'], scope='generated', gain=1.0,
        )
        mse._wrap_drafter()
        past_imgs = 4
        bench_idx = 1  # sokoban
        mse._context = (bench_idx, past_imgs)

        hidden = torch.randn(1, n, H, dtype=torch.float64)
        embeds = torch.randn(1, n, H, dtype=torch.float64)
        cycles = later_cycles(torch, H)
        manual_cycles = []
        for new_ids, new_h, new_root in cycles:
            normed = torch.nn.functional.layer_norm(new_h.float(), (H,))
            d = ((normed @ down.T) @ up.T + math.log1p(past_imgs) * scale[bench_idx] + bias[bench_idx]).double()
            manual_cycles.append((new_ids, new_h - d, new_root))

        uncorr = AgentReturnBackend.__new__(AgentReturnBackend)
        uncorr.torch, uncorr.device, uncorr.family, uncorr.utils, uncorr.head = torch, torch.device('cpu'), 'hivis', utils, head
        uncorr.config = dict(draft_turn_policy=POLICY, cross_turn_cache=False, draft_position_compaction=True)
        uncorr.draft = deepcopy(draft)
        chunk_draft_prefill(uncorr.draft, 16)
        turn_draft_attention(uncorr.draft)
        uncorr._vcr = uncorr._gate = uncorr._signals = uncorr._mass = uncorr._rectifier = uncorr._context = None

        with torch.inference_mode():
            ref_trees, _ = run_cycles(plain, ids, hidden, embeds, torch.tensor([[7]]), manual_cycles)
            mse_trees, _ = run_cycles(mse, ids, hidden, embeds, torch.tensor([[7]]), cycles)
            raw_trees, _ = run_cycles(uncorr, ids, hidden, embeds, torch.tensor([[7]]), cycles)

        # Prompt proposal (cycle 0) must stay untouched
        for i in range(4):
            self.assertTrue(torch.equal(ref_trees[0][i], mse_trees[0][i]))
        # Generated cycles (1..4) must match manual delta subtraction
        for x, y in zip(ref_trees[1:], mse_trees[1:]):
            for i in range(4):
                if x[i].is_floating_point():
                    self.assertTrue(torch.allclose(x[i].double(), y[i].double(), atol=1e-6))
                else:
                    self.assertTrue(torch.equal(x[i], y[i]))
        self.assertTrue(any(not torch.equal(x[0], y[0]) for x, y in zip(raw_trees[1:], mse_trees[1:])))

        # Positions seen by MSE backend must be compacted (0 .. committed_rows - 1)
        rows = mse.draft.stable_kv[0][0].shape[2]
        seen = {p for c in mse.positions for p in c}
        self.assertEqual({p for p in seen if p < rows}, set(range(rows)))
        self.assertEqual(mse.draft.add, 0)

        # Single-turn prompt must have zero hidden image and zero hidden text rows
        single_ids = [IM_START, SYSTEM, 101, 102, IM_START, USER, IMAGE_PAD, IMAGE_PAD, 201, 202, IM_START, ASSISTANT]
        keep_single = torch.tensor(turn_keep_mask(single_ids, **POLICY))
        img_single = torch.tensor(single_ids) == IMAGE_PAD
        self.assertEqual(int((img_single & ~keep_single).sum()), 0)
        self.assertEqual(int((~img_single & ~keep_single).sum()), 0)

    def test_consolidate_multi_digit_shards_for_summarize_trajectory(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.method.run_c3_closure import consolidate_shard_measurements

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            res = out / 'results'
            res.mkdir()
            (res / 'shard00-measurements.jsonl').write_text(
                json.dumps({'benchmark': 'balrog', 'key': 'balrog/t0', 'turn': 4, 'variant': 'return_mse'}) + '\n'
            )
            (res / 'shard15-measurements.jsonl').write_text(
                json.dumps({'benchmark': 'crafter', 'key': 'crafter/t1', 'turn': 8, 'variant': 'return_lobo'}) + '\n'
            )
            (res / 'shard25-measurements.jsonl').write_text(
                json.dumps({'benchmark': 'osworld', 'key': 'osworld/t2', 'turn': 2, 'variant': 'return_depth1'}) + '\n'
            )
            consolidate_shard_measurements(out)
            g_files = sorted(p.name for p in res.glob('group?-measurements.jsonl'))
            self.assertEqual(g_files, ['group0-measurements.jsonl', 'group2-measurements.jsonl', 'group3-measurements.jsonl'])
            loaded = [json.loads(ln)['key'] for p in sorted(res.glob('group?-measurements.jsonl')) for ln in p.open()]
            self.assertEqual(loaded, ['balrog/t0', 'crafter/t1', 'osworld/t2'])


if __name__ == '__main__':
    unittest.main()
