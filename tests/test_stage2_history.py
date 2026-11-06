"""Guard paired-input identity, no-future leakage and weighted timing statistics."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.multimodal_transfer.stage2_history import COUNT_KEYS, aggregate, compare_measurements, conditions, metric_matrix


class HistoryReplayContracts(unittest.TestCase):
    def request(self):
        return dict(request_id='task/turn-001', benchmark='balrog-stage2', task_id='task', turn_id=1,
            messages=[{'role': 'system', 'content': 'Public rules'},
                      {'role': 'user', 'content': [{'type': 'text', 'text': 'Goal: public goal'}, {'type': 'image', 'path': '/old.png'}]},
                      {'role': 'assistant', 'content': 'Earlier explanation'},
                      {'role': 'user', 'content': [{'type': 'text', 'text': 'Goal: public goal\nCurrent observation'}, {'type': 'image', 'path': '/current.png'}]}],
            generation=dict(max_new_tokens=8192, temperature=0.0))

    def test_history_ablation_preserves_current_information_and_not_future(self):
        request = self.request()
        original = deepcopy(request)
        pair = conditions(request, 'public goal')
        self.assertEqual(request, original)
        self.assertEqual(pair['full_history']['messages'], original['messages'])
        self.assertEqual(pair['no_history']['messages'], [original['messages'][0], original['messages'][-1]])
        request['messages'].append({'role': 'assistant', 'content': 'FUTURE ANSWER'})
        self.assertNotIn('FUTURE ANSWER', str(pair))
        self.assertEqual(pair['no_history']['generation']['max_new_tokens'], 8192)

    def test_first_turn_has_identical_condition_inputs(self):
        request = self.request()
        request['messages'] = [request['messages'][0], request['messages'][-1]]
        request['turn_id'] = 0
        pair = conditions(request, 'public goal')
        self.assertEqual(pair['full_history']['messages'], pair['no_history']['messages'])
        self.assertNotEqual(pair['full_history']['request_id'], pair['no_history']['request_id'])

    def test_replay_rejects_post_answer_prefix_or_missing_goal(self):
        request = self.request()
        with self.assertRaises(ValueError):
            conditions(request, 'a different goal')
        request['messages'].append({'role': 'assistant', 'content': 'Current answer'})
        with self.assertRaises(ValueError):
            conditions(request, 'public goal')

    def test_equal_tokens_do_not_hide_different_conditions_or_stopping(self):
        row = dict(request_id='task/full_history', request_fingerprint='same', comparison_fingerprint='same',
            lane=0, condition='full_history', method='ar', output_token_ids=[10, 20], output_tokens=2, stop_reason='eos')
        candidate = dict(row, method='hivis')
        self.assertTrue(compare_measurements(row, candidate)['matched'])
        for changed in ({'lane': 1}, {'comparison_fingerprint': 'different-image'}, {'request_fingerprint': 'different-prompt'},
                        {'stop_reason': 'length'}, {'output_token_ids': [10, 21]}, {'output_token_ids': [10]}):
            self.assertFalse(compare_measurements(row, dict(candidate, **changed))['matched'])

    def test_aggregate_uses_counts_and_total_time_not_mean_ratios(self):
        rows = []
        for tokens, seconds, accepted, proposed in [(10, 1., 1, 2), (90, 9., 8, 10)]:
            rows.append(dict(task_id='same-task', output_tokens=tokens, prefill_seconds=seconds / 2,
                decode_seconds=seconds / 2, model_seconds=seconds, total_seconds=seconds * 2,
                protocol_valid=True, stop_reason='eos', **dict.fromkeys(COUNT_KEYS, 0)))
            rows[-1].update(accepted_committed=accepted, proposed_path_token_count=proposed,
                            cycle_count=2, verification_cycle_count=2, committed_token_count=tokens)
        result = aggregate(rows)
        self.assertEqual(result['tasks'], 1)
        self.assertAlmostEqual(result['acceptance_rate'], .75)
        self.assertAlmostEqual(result['mean_accepted_length'], 2.25)
        self.assertAlmostEqual(result['model_tokens_per_second'], 10.)
        self.assertAlmostEqual(result['prefill_fraction'], .5)

    def test_two_method_matrix_keeps_ar_baseline_and_empty_failure_cohorts(self):
        base = dict(task_id='task', output_tokens=10, prefill_seconds=1., decode_seconds=4.,
                    model_seconds=5., total_seconds=6., protocol_valid=True, stop_reason='eos',
                    condition='full_history', **dict.fromkeys(COUNT_KEYS, 0))
        rows = [dict(base, method='ar'), dict(base, method='hivis', decode_seconds=2., model_seconds=3.)]
        matrix = metric_matrix(rows, ('full_history',), ('ar', 'hivis'))['full_history']
        self.assertEqual(set(matrix), {'ar', 'hivis'})
        self.assertEqual(matrix['ar']['decode_speedup_vs_ar'], 1.)
        self.assertEqual(matrix['hivis']['decode_speedup_vs_ar'], 2.)
        empty = metric_matrix([], ('full_history',), ('ar', 'hivis'))['full_history']
        self.assertEqual(empty['hivis']['responses'], 0)
        self.assertIsNone(empty['hivis']['decode_speedup_vs_ar'])


if __name__ == '__main__':
    unittest.main()
