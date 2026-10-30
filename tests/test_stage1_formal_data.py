"""Synthetic checks for frozen formal inputs; never inspect real test contents."""
import copy
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import stat
import tempfile
import unittest

from sdbench.contracts import validate_request
from sdbench.interlv_data import missing_image_question_filter

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'scripts/stage1/prepare_stage1_formal_data.py'


class Stage1FormalDataTests(unittest.TestCase):
    def module(self):
        self.assertTrue(MODULE.exists(), 'formal data preparer is missing')
        spec = importlib.util.spec_from_file_location('stage1_formal_data_test', MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def swe_rows():
        return [dict(instance_id=f'fixture__repo-{i}', problem_statement=f'synthetic issue {i}',
                     repo='fixture/repo', base_commit='a' * 40, version='1.0',
                     environment_setup_commit='b' * 40, image=f'fixture/image:{i}',
                     patch='SECRET_PATCH', test_patch='SECRET_TEST',
                     hints_text='SECRET_HINT', difficulty='SECRET_DIFFICULTY',
                     eval_script='SECRET_EVAL', FAIL_TO_PASS=['SECRET_FAIL'],
                     PASS_TO_PASS=['SECRET_PASS']) for i in range(3)]

    @staticmethod
    def interlv_rows():
        return [dict(id=i, question=f'synthetic question {i}', answer='SECRET_ANSWER',
                     entity_qid=f'fixture-qid-{i}') for i in range(1, 226)]

    def test_swe_request_has_only_problem_and_generation_contract(self):
        result = self.module().build_swe_export(self.swe_rows(), expected_count=3)
        self.assertEqual(len(result['requests']), 3)
        for request in result['requests']:
            self.assertEqual(validate_request(request), request)
            self.assertEqual(request['benchmark'], 'swe-bench-verified')
            self.assertEqual(request['turn_id'], 0)
            self.assertEqual(request['generation']['max_new_tokens'], 32768)
            self.assertEqual(request['generation']['temperature'], 0.0)
            self.assertEqual(len(request['messages']), 1)
            self.assertEqual(set(request['messages'][0]), {'role', 'content'})
            self.assertTrue(request['messages'][0]['content'].startswith('synthetic issue'))
        public = json.dumps({k: v for k, v in result.items() if k != 'scoring'})
        self.assertNotIn('SECRET', public)
        self.assertEqual(set(result['tasks'][0]), {'instance_id', 'repo', 'base_commit',
                         'version', 'environment_setup_commit', 'image'})
        self.assertIn('SECRET_PATCH', json.dumps(result['scoring']))

    def test_swe_order_uses_ids_only_and_repo_counts_are_exact(self):
        module = self.module()
        rows = self.swe_rows()
        expected = module.build_swe_export(rows, expected_count=3)
        changed = list(reversed(copy.deepcopy(rows)))
        for row in changed:
            row['difficulty'] = 'changed private value'
        actual = module.build_swe_export(changed, expected_count=3)
        self.assertEqual(expected['requests'], actual['requests'])
        self.assertEqual(actual['repo_counts'], {'fixture/repo': 3})
        self.assertEqual(actual['repo_version_counts'], [{'repo': 'fixture/repo', 'version': '1.0', 'count': 3}])

    def test_swe_rejects_duplicates_counts_missing_fields_and_dev_overlap(self):
        module = self.module()
        for mutation in ('duplicate', 'missing', 'empty', 'commit', 'count', 'overlap'):
            rows = self.swe_rows()
            if mutation == 'duplicate': rows[1]['instance_id'] = rows[0]['instance_id']
            if mutation == 'missing': del rows[0]['repo']
            if mutation == 'empty': rows[0]['problem_statement'] = ''
            if mutation == 'commit': rows[0]['base_commit'] = 'invalid'
            kwargs = {'expected_count': 4 if mutation == 'count' else 3}
            if mutation == 'overlap': kwargs['development_ids'] = [rows[0]['instance_id']]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                module.build_swe_export(rows, **kwargs)

    def test_interlv_reserves_development_and_never_exports_qid_or_answer(self):
        rows = self.interlv_rows()
        result = self.module().build_interlv_export(rows)
        self.assertEqual(len(result['requests']), 224)
        self.assertNotIn('169', [r['task_id'] for r in result['requests']])
        self.assertEqual([t['id'] for t in result['tasks']], [i for i in range(1, 226) if i != 169])
        self.assertTrue(all(set(t) == {'id'} for t in result['tasks']))
        public = json.dumps({k: v for k, v in result.items() if k != 'scoring'})
        self.assertNotIn('SECRET_ANSWER', public)
        self.assertNotIn('fixture-qid-', public)
        self.assertEqual(result['selection']['development_excluded_ids'], [169])
        self.assertEqual(result['selection']['runtime_rule'], 'terminate_on_excluded_entity_text_hit')

    def test_interlv_applies_authorized_rule_without_answer_selection(self):
        module = self.module()
        rows = self.interlv_rows()
        rows[1]['entity_qid'] = 'Q5628230'
        rows[2]['question'] = 'synthetic reference Q5628230'
        rows[3]['answer'] = 'Q5628230 H. Fowler Mear'
        result = module.build_interlv_export(rows)
        selected = [t['id'] for t in result['tasks']]
        self.assertNotIn(2, selected)
        self.assertNotIn(3, selected)
        self.assertIn(4, selected)
        self.assertEqual(len(selected), 222)
        changed = copy.deepcopy(rows)
        for row in changed: row['answer'] = 'different synthetic answer'
        self.assertEqual(result['requests'], module.build_interlv_export(changed)['requests'])

    def test_interlv_rejects_unexpected_ids_and_policy_disagreement(self):
        module = self.module()
        rows = self.interlv_rows()
        with self.assertRaises(ValueError): module.build_interlv_export(rows[:-1])
        rows[-1]['id'] = 226
        with self.assertRaises(ValueError): module.build_interlv_export(rows)
        rows = self.interlv_rows()
        expected = missing_image_question_filter(rows)
        expected['eligible_ids'].pop()
        with self.assertRaises(ValueError): module.build_interlv_export(rows, expected_filter=expected)

    def test_exports_private_scoring_and_refuses_overwrite(self):
        module = self.module()
        base = ROOT / 'outputs/tmp/smoke'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-formal-data-unit-'), dir=base) as temp:
            destination = Path(temp) / 'export'
            payload = module.build_swe_export(self.swe_rows(), expected_count=3)
            manifest = module.write_export(destination, payload, source={'revision': 'synthetic'}, dataset='synthetic')
            self.assertEqual(manifest['task_count'], 3)
            self.assertEqual(stat.S_IMODE((destination / 'private').stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((destination / 'private/scoring.jsonl').stat().st_mode), 0o400)
            for name in ('requests.jsonl', 'tasks.jsonl', 'private/scoring.jsonl'):
                self.assertEqual(manifest['files'][name]['sha256'], module.sha256(destination / name))
            self.assertTrue((destination / 'README.md').is_file())
            self.assertTrue((destination / 'private/README.md').is_file())
            with self.assertRaises(FileExistsError):
                module.write_export(destination, payload, source={'revision': 'synthetic'}, dataset='synthetic')

    def test_private_original_snapshot_is_independent_read_only_and_preserves_origin(self):
        module = self.module()
        base = ROOT / 'outputs/tmp/smoke'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-interlv-source-unit-'), dir=base) as temp:
            root = Path(temp)
            original = root / 'mutable-original.json'
            original.write_text(json.dumps(self.interlv_rows()))
            original.chmod(0o600)
            expected_bytes = original.read_bytes()
            source = module.freeze_private_source(original, root / 'source-v2',
                                                   expected_sha256=module.sha256(original))
            frozen = ROOT / source['path']
            self.assertEqual(frozen.read_bytes(), expected_bytes)
            self.assertEqual(stat.S_IMODE(frozen.stat().st_mode), 0o400)
            self.assertEqual(stat.S_IMODE(frozen.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(original.stat().st_mode), 0o600)
            self.assertNotEqual((frozen.stat().st_dev, frozen.stat().st_ino),
                                (original.stat().st_dev, original.stat().st_ino))
            self.assertEqual(source['mode'], '0400')
            original.write_text('changed mutable origin')
            self.assertEqual(frozen.read_bytes(), expected_bytes)
            self.assertEqual(source['sha256'], module.sha256(frozen))

    def test_source_freeze_rejects_wrong_hash_and_existing_destination(self):
        module = self.module()
        base = ROOT / 'outputs/tmp/smoke'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-interlv-source-unit-'), dir=base) as temp:
            root = Path(temp)
            original = root / 'original.json'
            original.write_text('synthetic source')
            destination = root / 'source-v2'
            with self.assertRaises(ValueError):
                module.freeze_private_source(original, destination, expected_sha256='0' * 64)
            self.assertFalse(destination.exists())
            module.freeze_private_source(original, destination, expected_sha256=module.sha256(original))
            before = {str(p): p.read_bytes() for p in destination.rglob('*') if p.is_file()}
            with self.assertRaises(FileExistsError):
                module.freeze_private_source(original, destination, expected_sha256=module.sha256(original))
            self.assertEqual(before, {str(p): p.read_bytes() for p in destination.rglob('*') if p.is_file()})

    def test_interlv_writer_rejects_writable_or_missing_original_before_export(self):
        module = self.module()
        base = ROOT / 'outputs/tmp/smoke'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-interlv-source-unit-'), dir=base) as temp:
            root = Path(temp)
            private = root / 'private'
            private.mkdir(mode=0o700)
            original = private / 'original.json'
            original.write_text(json.dumps(self.interlv_rows()))
            original.chmod(0o600)
            record = {'path': str(original.relative_to(ROOT)), 'sha256': module.sha256(original), 'mode': '0400'}
            payload = module.build_interlv_export(self.interlv_rows())
            dataset = 'hbhalpha/InterLV-Search-Bench-Level2'
            destination = root / 'export'
            for source in ({}, {'original': record}):
                with self.assertRaises(ValueError):
                    module.write_export(destination, payload, source=source, dataset=dataset)
                self.assertFalse(destination.exists())
            original.chmod(0o400)
            manifest = module.write_export(destination, payload, source={'original': record}, dataset=dataset)
            self.assertEqual(manifest['task_count'], 224)
            self.assertEqual(manifest['source']['original']['sha256'], module.sha256(original))
            original.chmod(0o600)
            original.write_text('different source')
            original.chmod(0o400)
            with self.assertRaises(ValueError):
                module.write_export(root / 'changed-export', payload, source={'original': record}, dataset=dataset)


if __name__ == '__main__':
    unittest.main()
