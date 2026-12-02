"""Guards for whole-trajectory statistics and development/evaluation separation."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from scripts.method.gemma_formal import (ROOT, active_project_gpus, allocation_groups, candidates,
                                         content_request, summarize_records, validate_recovery_records)


class FormalGemmaTests(unittest.TestCase):
    def test_recovery_gate_requires_complete_finite_long_request_evidence(self):
        rows = []
        for name, methods in [('balrog-failed', ['dflash']), ('sokoban-failed', ['dflash']),
                              ('crafter-failed', ['ar', 'eagle3', 'eagle3_c3', 'dflash', 'dflash_c3']),
                              ('near-limit-synthetic', ['ar', 'eagle3', 'eagle3_c3', 'dflash', 'dflash_c3'])]:
            for method in methods:
                rows.append(dict(name=name, method=method, peak_allocated_bytes=[100, 80],
                    response=dict(status='ok', output_token_ids=[1], timings=dict(decode_seconds=1.0),
                                  metadata=dict(input_token_count=57000 if name == 'near-limit-synthetic' else 45000))))
        self.assertEqual(validate_recovery_records(rows)['records'], 12)
        with self.assertRaisesRegex(ValueError, 'incomplete or duplicate'):
            validate_recovery_records(rows[:-1])
        with self.assertRaisesRegex(ValueError, 'incomplete or duplicate'):
            validate_recovery_records(rows[:-1] + [rows[0]])
        invalid = deepcopy(rows); invalid[-1]['response']['timings']['decode_seconds'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            validate_recovery_records(invalid)
        invalid = deepcopy(rows); invalid[-1]['response']['metadata']['input_token_count'] = 40000
        with self.assertRaisesRegex(ValueError, 'Capacity probe'):
            validate_recovery_records(invalid)

    def test_split_target_is_shared_and_placement_changes_rejected(self):
        from sdbench.backends.gemma import GemmaBackend
        b = GemmaBackend.__new__(GemmaBackend)
        b.config = dict(method='eagle3', target_split_layer=24, draft_path='e3')
        b.target, b.placement, b._loaded_drafts = object(), object(), {}
        b.dtype_name = 'bfloat16'; b.torch = SimpleNamespace(bfloat16='bf16')
        b._load_proposer = lambda config, dtype: (config['method'], dtype)
        other = b.sibling(dict(b.config, method='dflash', draft_path='df'))
        self.assertIs(other.target, b.target)
        self.assertIs(other.placement, b.placement)
        self.assertIs(other._loaded_drafts, b._loaded_drafts)
        self.assertEqual(other.proposer, ('dflash', 'bf16'))
        with self.assertRaises(ValueError):
            b.sibling(dict(b.config, target_split_layer=20))

    def test_resume_requires_same_history_generation_and_image_bytes(self):
        q = dict(request_id='task/turn-1', benchmark='balrog', task_id='task', turn_id=1,
                 messages=[dict(role='user', content=[dict(type='image', path='old.png'), dict(type='text', text='same')]),
                           dict(role='assistant', content='previous reply'), dict(role='user', content='next')],
                 generation=dict(max_new_tokens=8192, temperature=0.))
        moved = deepcopy(q); moved['messages'][0]['content'][0]['path'] = 'new.png'
        with patch('scripts.method.gemma_formal.digest', return_value='same-pixels'):
            self.assertEqual(content_request(q), content_request(moved))
            changed = deepcopy(moved); changed['messages'][1]['content'] = 'wrong old reply'
            self.assertNotEqual(content_request(q), content_request(changed))
            changed = deepcopy(moved); changed['generation']['max_new_tokens'] = 1024
            self.assertNotEqual(content_request(q), content_request(changed))
        with patch('scripts.method.gemma_formal.digest', side_effect=lambda p: p):
            self.assertNotEqual(content_request(q), content_request(moved))

    def test_pairs_wait_for_both_devices(self):
        r = dict(gpus_per_job=2, gpu_pair_candidates=[[2, 3], [0, 1]])
        self.assertEqual(allocation_groups(r, [2, 4]), [])
        self.assertEqual(allocation_groups(r, [2, 3, 4]), [[2, 3]])
        self.assertEqual(allocation_groups(r, [2, 3, 0, 1, 4]), [[2, 3], [0, 1]])

    def test_model_switch_keeps_gpu_reserved_when_memory_is_zero(self):
        ps = f'python scripts/method/run_method_screen.py execute --run-dir {ROOT}/outputs/active-run\n'
        with patch('scripts.method.gemma_formal.subprocess.check_output', return_value=ps), \
             patch('scripts.method.gemma_formal.read', return_value={'gpu_pairs': [['GPU-A', 'GPU-B']]}):
            busy = active_project_gpus({2: dict(uuid='GPU-A', memory=0), 3: dict(uuid='GPU-B', memory=0)})
        self.assertEqual(busy, {2, 3})

    def test_weighted_time_ratio_and_output_length_normalization(self):
        requests = [dict(task_id='a', turn=0, weight=1), dict(task_id='b', turn=0, weight=3)]
        records = []
        for task, ar_seconds, draft_seconds, accepted, cycles, tokens in [
                ('a', 8, 4, 2, 2, [1, 2]), ('b', 20, 5, 12, 3, [1, 2, 3, 4])]:
            for m, seconds in [('ar', ar_seconds), ('eagle3', draft_seconds)]:
                records.append(dict(task_id=task, turn=0, method=m, timings=dict(decode_seconds=seconds, prefill_seconds=2),
                                    tokens=tokens if m == 'ar' else tokens[:2], stop_reason='eos',
                                    accepted=accepted if m == 'eagle3' else 0,
                                    verification_cycles=cycles if m == 'eagle3' else 0))
        t = summarize_records(requests, records, ('ar', 'eagle3'))['eagle3']
        self.assertAlmostEqual(t['decode_speedup'], 68 / 19)
        self.assertAlmostEqual(t['accepted_length'], 38 / 11)
        self.assertAlmostEqual(t['per_token_decode_speedup'], (68 / 14) / (19 / 8))
        self.assertEqual(t['equal_to_ar'], 1)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            summarize_records(requests, records[:-1], ('ar', 'eagle3'))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize_records(requests, records + [records[0]], ('ar', 'eagle3'))

    def test_all_four_queues_exclude_development_tasks(self):
        for bench in ('balrog', 'sokoban', 'crafter', 'osworld'):
            selected, excluded, _ = candidates(bench)
            ids = [s['task_id'] for s in selected]
            self.assertGreaterEqual(len(ids), 50, bench)
            self.assertLessEqual(len(ids), 100, bench)
            self.assertEqual(len(ids), len(set(ids)), bench)
            self.assertFalse(set(ids) & set(excluded), bench)


if __name__ == '__main__':
    unittest.main()
