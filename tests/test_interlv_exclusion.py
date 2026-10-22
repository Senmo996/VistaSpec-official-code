"""Synthetic missing-image policy checks; never inspect real benchmark inputs."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

from sdbench import interlv_data as data
from sdbench import interlv_retrieval as retrieval


class ExclusionTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / 'outputs/tmp/smoke'
        self.temp = tempfile.TemporaryDirectory(prefix='interlv-exclusion-', dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / 'images'; self.images.mkdir()
        Image.new('RGB', (4, 4), 'blue').save(self.images / 'present.png')
        self.rows = [dict(id=str(i), qid=qid, text=f'public synthetic entity {i}',
                         image_path=f'data/image/{name}', local_image_path=f'data/image/{name}')
                     for i, (qid, name) in enumerate([('Q1', 'present.png'), ('Q5628230', 'missing.png')])]

    def test_question_filter_uses_entity_or_exact_reference_but_never_answer(self):
        self.assertTrue(hasattr(data, 'missing_image_question_filter'))
        rows = [dict(id=i, question='synthetic unrelated question', answer='SECRET Q5628230 H. Fowler Mear', entity_qid='Q1')
                for i in range(1, 6)]
        rows[1]['entity_qid'] = 'Q5628230'
        rows[2]['question'] = 'Synthetic question about H._Fowler_Mear.'
        rows[3]['question'] = 'Synthetic question about Q5628230.'
        rows[4]['question'] = 'Synthetic question about Fowler Mearson.'
        result = data.missing_image_question_filter(rows)
        self.assertEqual(result['eligible_ids'], [1, 5])
        self.assertEqual([item['id'] for item in result['excluded']], [2, 3, 4])
        self.assertNotIn('SECRET', json.dumps(result))
        changed = copy.deepcopy(rows)
        for row in changed: row['answer'] = 'other secret'
        self.assertEqual(data.missing_image_question_filter(changed), result)

    def test_default_gate_stays_strict_and_only_exact_missing_image_is_allowed(self):
        with self.assertRaises(data.AssetReadinessError):
            data.validate_assets(self.rows, image_root=self.images)
        report = data.validate_assets(self.rows, image_root=self.images, excluded_missing_qids=['Q5628230'])
        self.assertEqual(report['missing'], 1)
        self.assertFalse(report['ready_for_index'])
        self.assertTrue(report['ready_for_subset_index'])
        self.assertEqual(report['excluded_missing_images'], [{'row_index': 1, 'qid': 'Q5628230'}])
        for exclusions in (['Q1'], ['unknown'], ['Q5628230', 'Q5628230'], 'Q5628230'):
            with self.subTest(exclusions=exclusions), self.assertRaises(ValueError):
                data.validate_assets(self.rows, image_root=self.images, excluded_missing_qids=exclusions)
        (self.images / 'present.png').unlink()
        with self.assertRaises(ValueError):
            data.validate_assets(self.rows, image_root=self.images, excluded_missing_qids=['Q5628230'])

    def test_exclusion_never_hides_corrupt_or_restored_images(self):
        (self.images / 'missing.png').write_bytes(b'broken image')
        with self.assertRaises(ValueError):
            data.validate_assets(self.rows, image_root=self.images, excluded_missing_qids=['Q5628230'])
        Image.new('RGB', (4, 4)).save(self.images / 'missing.png')
        with self.assertRaises(ValueError):
            data.validate_assets(self.rows, image_root=self.images, excluded_missing_qids=['Q5628230'])

    def test_policy_validation_rejects_unapproved_or_inconsistent_scope(self):
        self.assertTrue(hasattr(data, 'validate_image_exclusion_policy'))
        rows = [dict(id=i, question='synthetic unrelated', answer='secret', entity_qid='Q1') for i in range(1, 226)]
        policy = {'schema_version': 1, 'excluded_missing_qids': ['Q5628230'],
                  'kb_sha256': data.KB_SHA256, 'level2_original_sha256': data.LEVEL2_ORIGINAL_SHA256,
                  'question_filter': data.missing_image_question_filter(rows)}
        self.assertEqual(data.validate_image_exclusion_policy(policy, development_id=169), ['Q5628230'])
        for field, value in [('excluded_missing_qids', ['Q1']), ('kb_sha256', 'bad'), ('schema_version', 2)]:
            changed = copy.deepcopy(policy); changed[field] = value
            with self.assertRaises(ValueError): data.validate_image_exclusion_policy(changed)
        changed = copy.deepcopy(policy); changed['question_filter']['eligible_ids'].remove(169)
        changed['question_filter']['excluded'].append({'id': 169, 'reasons': ['annotated_entity_qid']})
        with self.assertRaises(ValueError): data.validate_image_exclusion_policy(changed, development_id=169)

    def test_subset_index_preserves_text_and_excludes_missing_image_candidates(self):
        import numpy as np
        kb = self.root / 'kb.jsonl'; kb.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        embedder = Mock(metadata={'dimension': 2, 'source': 'synthetic'})
        embedder.encode.side_effect = lambda items: np.tile([1., 0.], (len(items), 1))
        destination = self.root / 'index'
        manifest = retrieval.build_index(kb, self.images, destination, embedder=embedder,
                                         excluded_missing_qids=['Q5628230'])
        self.assertEqual(manifest['row_count'], 2)
        self.assertEqual(manifest['excluded_missing_qids'], ['Q5628230'])
        index = retrieval.LocalIndex(destination, kb_file=kb, image_root=self.images, embedder=embedder)
        self.assertEqual([r['row_index'] for r in index.text_search('synthetic')], [0, 1])
        self.assertEqual([r['row_index'] for r in index.text_to_image_search('synthetic')], [0])
        self.assertIsNone(index.image_path(1))
        tool = retrieval.ToolExecutor(index)
        result = tool({'action': 'local_text_search', 'query': 'synthetic'}, 10)
        self.assertEqual(result['terminal_reason'], 'asset_dependency_excluded')
        self.assertEqual(tool.stats['excluded_dependency_rows'], [1])
        self.assertEqual(tool.stats['new_image_feedbacks'], 0)

    def test_terminal_resource_exclusion_stops_before_another_model_call(self):
        from sdbench.agent import run_agent
        client = Mock(request_timeout=10)
        client.send.return_value = {'response': {'output_token_ids': [1],
            'output_text': '{"action":"local_text_search","query":"synthetic"}', 'timings': {'worker_seconds': .1}}}
        initial = {'request_id': 'synthetic', 'benchmark': 'fixture', 'task_id': 'fixture', 'turn_id': 0,
                   'messages': [{'role': 'user', 'content': 'synthetic question'}],
                   'generation': {'max_new_tokens': 4, 'temperature': 0.0}}
        tool = Mock(return_value={'content': 'Unavailable image dependency', 'exit_code': 1,
                                  'terminal_reason': 'asset_dependency_excluded'})
        summary = run_agent(client, initial, tool, 'synthetic instructions', directory=self.root / 'trajectory',
                            max_turns=3, max_seconds=10)
        self.assertEqual(summary['termination'], 'asset_dependency_excluded')
        self.assertEqual(client.send.call_count, 1)
        self.assertEqual(summary['tool_errors'], 1)

    def test_source_manifest_mismatch_prevents_model_load_and_index_creation(self):
        kb = self.root / 'kb.jsonl'; kb.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        assets = data.validate_assets(self.rows, image_root=self.images, excluded_missing_qids=['Q5628230'])
        provenance = {'kb_sha256': hashlib.sha256(kb.read_bytes()).hexdigest(), 'audit': assets,
                      'official_accuracy_eligible': False}
        path = self.root / 'manifest.json'
        assets['verified_images'][0]['sha256'] = '0' * 64
        path.write_text(json.dumps(provenance))
        factory = Mock(side_effect=AssertionError('must reject before loading'))
        with self.assertRaisesRegex(ValueError, 'provenance'):
            retrieval.build_index(kb, self.images, self.root / 'index', embedder_factory=factory,
                                  excluded_missing_qids=['Q5628230'], asset_manifest=path)
        factory.assert_not_called()
        self.assertFalse((self.root / 'index').exists())


if __name__ == '__main__':
    unittest.main()
