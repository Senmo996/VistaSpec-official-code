"""CPU regression tests for Qwen3.5 Sokoban component breakdown and K-window sweep (Exp 4).

Run with:
  env CUDA_VISIBLE_DEVICES='' PYTHONPATH=. envs/qwen35/bin/python -B -m unittest tests.test_qwen35_sokoban_ablation -v
"""
import unittest
from unittest.mock import patch

import torch

from scripts.method.qwen35_sokoban_ablation import (
    AblationReTurn,
    MultiHorizonQueryMass,
    VARIANT_SPECS,
    keep_rows_k,
    repeat_distance_info,
)
from tests.test_qwen35_return import Tiny


class TinyAblation(Tiny, AblationReTurn):
    def __init__(self):
        Tiny.__init__(self)
        self.multi_mass = MultiHorizonQueryMass()
        self.union_layers = sorted({i for d in self.drafts.values() for i in d.target_layer_ids})
        self.layer_columns = {m: [self.union_layers.index(i) for i in d.target_layer_ids] for m, d in self.drafts.items()}


class TestQwen35SokobanAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        cls.backend = TinyAblation()

    def test_keep_rows_k_horizons(self):
        b = self.backend
        # System (3 toks) + 10 past turns (each user 4 toks + assistant 3 toks = 7 toks) + current user (5 toks)
        sys_seg = [3, 6, 20]
        turn_seg = [3, 4, 44, 22, 3, 5, 19]
        cur_seg = [3, 4, 44, 3, 5]
        ids = torch.tensor(sys_seg + turn_seg * 10 + cur_seg)
        for k, expected_dropped_turns in ((2, 8), (4, 6), (8, 2), (16, 0)):
            keep = keep_rows_k(ids, b.turn_start, b.roles, k)
            self.assertTrue(bool(keep[:3].all()))
            self.assertTrue(bool(keep[-5:].all()))
            dropped = int((~keep).sum())
            self.assertEqual(dropped, expected_dropped_turns * len(turn_seg))

    def test_zero_dropped_matches_native_baselines_exactly(self):
        b = self.backend
        # Only 2 past turns: keep_k >= 2 drops 0 prompt rows
        ids = [3, 6, 20] + [3, 4, 44, 22, 3, 5, 19] * 2 + [3, 4, 44, 21, 3, 5]
        req = dict(ids=ids, generation={'max_new_tokens': 14})
        specs = [
            {'name': f'{m}_{tag}', 'method': m, 'keep_k': 2, 'compact_positions': comp, 'use_c3': False}
            for m in ('eagle3', 'dflash', 'mmflash')
            for tag, comp in (('c1', False), ('c12', True))
        ]
        with patch('scripts.method.qwen35_baselines.sync'), patch('scripts.method.qwen35_sokoban_ablation.sync'):
            ar = b.generate('ar', req, 'tiny')
            shared = b.run_shared_variants(specs, req, 'tiny')
            for m in ('eagle3', 'dflash', 'mmflash'):
                native = b.generate(m, req, 'tiny')
                self.assertEqual((native['tokens'], native['stop_reason']), (ar['tokens'], ar['stop_reason']))
                for tag, comp in (('c1', False), ('c12', True)):
                    got_sh = shared[f'{m}_{tag}']
                    got_cold = b.run_single_variant(m, req, 'tiny', keep_k=2, compact_positions=comp, use_c3=False)
                    self.assertEqual(got_sh['dropped_prompt_rows'], 0)
                    self.assertEqual(got_sh['corrected_generated_rows'], 0)
                    for field in ('tokens', 'stop_reason', 'accepted', 'verification_cycles', 'rejected_cycles'):
                        self.assertEqual(got_sh[field], native[field], f'{m}_{tag} shared != native on {field}')
                        self.assertEqual(got_cold[field], native[field], f'{m}_{tag} cold != native on {field}')

    def test_long_prompt_all_24_variants_lossless_and_shared_equals_cold(self):
        b = self.backend
        # 6 past turns (>512 tokens total to exercise multi-chunk prefill & second-chunk gate)
        ids = [3, 6, 20] + [3, 4, 44, 22, 3, 5, 19] * 6 + [3, 4, 44] + [19] * 505 + [3, 5]
        req = dict(ids=ids, generation={'max_new_tokens': 12})
        with patch('scripts.method.qwen35_baselines.sync'), patch('scripts.method.qwen35_sokoban_ablation.sync'):
            ar = b.generate('ar', req, 'tiny')
            shared = b.run_shared_variants(VARIANT_SPECS, req, 'tiny')
            self.assertEqual(len(shared), 24)
            for spec in VARIANT_SPECS:
                got = shared[spec['name']]
                self.assertEqual(
                    (got['tokens'], got['stop_reason']),
                    (ar['tokens'], ar['stop_reason']),
                    f"Lossless mismatch on {spec['name']}",
                )
                if spec['keep_k'] in (2, 4):
                    self.assertGreater(got['dropped_prompt_rows'], 0)
                else:
                    self.assertEqual(got['dropped_prompt_rows'], 0)
                if spec['use_c3']:
                    self.assertGreater(got['corrected_generated_rows'], 0)
                else:
                    self.assertEqual(got['corrected_generated_rows'], 0)

            # Spot-check cold single-variant exact equality across all 3 drafters & C1/C2/C3/K combinations
            for spec in VARIANT_SPECS:
                if spec['keep_k'] in (2, 4, 8):
                    cold = b.run_single_variant(
                        spec['method'],
                        req,
                        'tiny',
                        keep_k=spec['keep_k'],
                        compact_positions=spec['compact_positions'],
                        use_c3=spec['use_c3'],
                    )
                    got = shared[spec['name']]
                    for field in (
                        'tokens', 'stop_reason', 'accepted', 'verification_cycles',
                        'rejected_cycles', 'dropped_prompt_rows', 'corrected_generated_rows',
                    ):
                        self.assertEqual(cold[field], got[field], f"Cold != shared on {spec['name']}.{field}")

    def test_repeat_distance_bucketing(self):
        req = {
            'messages': [
                {'role': 'system', 'content': 'rules'},
                {'role': 'user', 'content': 'u0'},
                {'role': 'assistant', 'content': 'move up'},     # dist 4
                {'role': 'user', 'content': 'u1'},
                {'role': 'assistant', 'content': 'move left'},   # dist 3
                {'role': 'user', 'content': 'u2'},
                {'role': 'assistant', 'content': 'move down'},   # dist 2
                {'role': 'user', 'content': 'u3'},
                {'role': 'assistant', 'content': 'move right'},  # dist 1
                {'role': 'user', 'content': 'u4'},
            ]
        }
        self.assertEqual(repeat_distance_info(req, 'move right'), (1, 'within_2'))
        self.assertEqual(repeat_distance_info(req, 'move down'), (2, 'within_2'))
        self.assertEqual(repeat_distance_info(req, 'move left'), (3, 'dist_3_to_8'))
        self.assertEqual(repeat_distance_info(req, 'move up'), (4, 'dist_3_to_8'))
        self.assertEqual(repeat_distance_info(req, 'brand new plan'), (None, 'no_exact_match'))


if __name__ == '__main__':
    unittest.main()
