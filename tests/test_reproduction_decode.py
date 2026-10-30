"""CPU checks for the portable, bounded GPU-check setup."""
import copy
from pathlib import Path
import unittest

from scripts.reproduction.check_reproduction_decode import build_requests, build_matrix, receipt, validate_plan


class ReproductionDecodeTests(unittest.TestCase):
    def test_fixture_requests_are_bounded_and_paths_are_relocated(self):
        root = Path(__file__).resolve().parents[1]
        requests = build_requests(root)
        self.assertEqual(len(requests), 3)
        self.assertEqual(len({r['request_id'] for r in requests}), 3)
        for request in requests:
            self.assertEqual(request['generation']['max_new_tokens'], 32)
            self.assertEqual(request['generation']['temperature'], 0)
            self.assertEqual(request['generation']['repetition_penalty'], 1)
            for message in request['messages']:
                if isinstance(message['content'], list):
                    for block in message['content']:
                        if block['type'] == 'image':
                            self.assertTrue(Path(block['path']).is_relative_to(root))
                            self.assertTrue(Path(block['path']).is_file())
        self.assertEqual(sum(b.get('type') == 'image' for m in requests[-1]['messages']
                             if isinstance(m['content'], list) for b in m['content']), 2)

    def test_matrix_uses_protocol_workers_without_mutating_them(self):
        workers = {m: {'method': m, 'enable_thinking': True} for m in ('ar', 'eagle3', 'dflash')}
        before = copy.deepcopy(workers)
        result = build_matrix(workers, 'outputs/logs/eval/smoke/example')
        self.assertEqual(workers, before)
        self.assertEqual(result[1]['reference'], 'ar')
        self.assertEqual(result[2]['reference'], 'ar')
        self.assertEqual(result[0]['config'], before['ar'])
        self.assertTrue(all(w['min_free_mib'] == 65000 for w in result))

    def test_receipt_rejects_failed_or_partial_matrix(self):
        evidence = {'source_hashes': {'a': 'b'}, 'protocol_hashes': {'c': 'd'}}
        success = {'exit_code': 0, 'comparison': {'passed': True, 'worker_count': 3,
                   'request_count': 3, 'comparisons': [dict(matched=True) for _ in range(6)]}}
        self.assertTrue(receipt(success, evidence, 'GPU-example', 'manifest')['check_passed'])
        for edit in ({'exit_code': 1}, {'comparison': {'passed': True}}):
            self.assertFalse(receipt({**success, **edit}, evidence, 'GPU-example', 'manifest')['check_passed'])

    def test_prepared_check_cannot_substitute_ar_or_remove_images(self):
        root = Path(__file__).resolve().parents[1]
        workers = {m: {'method': m} for m in ('ar', 'eagle3', 'dflash')}
        plan = {'workers': build_matrix(workers, 'example'),
                'budget': {'total_seconds': 3600, 'worker_seconds': 900, 'gpu_wait_seconds': 600,
                           'automatic_retries': 0, 'requests_per_method': 3, 'max_new_tokens': 32}}
        requests = build_requests(root)
        validate_plan(plan, requests, workers, root)
        changed = copy.deepcopy(plan)
        changed['workers'][1]['config']['method'] = 'ar'
        with self.assertRaises(ValueError):
            validate_plan(changed, requests, workers, root)
        requests[1]['messages'][0]['content'] = 'no image'
        with self.assertRaises(ValueError):
            validate_plan(plan, requests, workers, root)


if __name__ == '__main__':
    unittest.main()
