"""Synthetic-only driver boundaries; never load benchmark inputs or GPU models."""
import hashlib
import inspect
import json
import os
import signal
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import unittest
import tempfile
from contextlib import contextmanager, ExitStack, redirect_stdout
import io


@contextmanager
def raises(kind, match=None):
    with unittest.TestCase().assertRaisesRegex(kind, match or ".*"):
        yield


def driver():
    from scripts.stage1 import run_interlv_agent_smoke
    return run_interlv_agent_smoke


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path



def image(path, digest):
    return {'type': 'image', 'path': str(path), 'sha256': digest}



class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)


    def prepared_fixture(self):
        d = driver()
        root = self.tmp_path
        initial = {'request_id': 'interlv-level2:dev:initial', 'benchmark': 'interlv-level2',
                   'task_id': 'dev', 'turn_id': 0,
                   'messages': [{'role': 'user', 'content': 'SYNTHETIC PRIVATE QUESTION'}],
                   'generation': {'max_new_tokens': 512, 'temperature': 0.0, 'repetition_penalty': 1.0}}
        payload = json.dumps({'id': 169, 'question': 'SYNTHETIC PRIVATE QUESTION'}) + '\n'
        dev = root / 'dataset/private/dev_inputs.jsonl'
        dev.parent.mkdir(parents=True)
        dev.write_text(payload)
        kb = root / 'kb.jsonl'; kb.write_text('synthetic KB')
        kb_hash = d.sha256(kb)
        put(root / 'dataset/manifest.json', {
            'schema_version': 1, 'upstream_revision': d.UPSTREAM_REVISION,
            'counts': {'level2': 225, 'dev': 1, 'holdout': 224},
            'split': {'dev_ids': [169], 'holdout_ids': [i for i in range(1, 226) if i != 169]},
            'inputs': {'kb_sha256': kb_hash, 'level2_encrypted_sha256': d.LEVEL2_SHA256},
            'outputs': {'dev_inputs.jsonl': {'sha256': d.sha256(dev)},
                        'level2.original.json': {'sha256': d.ORIGINAL_SHA256}}})
        config = {'backend': 'qwen-vispec', 'method': 'ar', 'dtype': 'float32',
                  'max_context_tokens': 8192, 'target_path': 'models/Qwen2.5-VL-7B-Instruct'}
        source = put(root / d.CONFIG_SOURCE, config)
        for path in (d.WORKER_PYTHON, d.CONTROLLER_PYTHON):
            put(root / path, {})
        (root / 'models/Qwen2.5-VL-7B-Instruct').mkdir(parents=True)
        (root / d.EMBEDDING_MODEL).mkdir(parents=True)
        assets = {'kb_rows': 14943, 'declared_images': 12373, 'original_blank': 2570,
                  'present': 12373, 'missing': 0, 'corrupt': 0, 'ready_for_index': True,
                  'verified_images': [{'row_index': i, 'sha256': 'a' * 64} for i in range(12373)]}
        files = {}
        for name in d.INDEX_FILES:
            path = put(root / 'index' / name, {'synthetic': name})
            files[name] = d.sha256(path)
        put(root / 'index/manifest.json', {'ready': True, 'row_count': 14943,
            'kb_sha256': kb_hash, 'assets': assets, 'files': files})
        (root / 'assets/images').mkdir(parents=True)
        put(root / 'assets/manifest.json', {'kb_sha256': kb_hash,
            'official_accuracy_eligible': False, 'audit': assets})
        put(root / 'source.py', {'synthetic': True})
        stack = ExitStack()
        self.addCleanup(stack.close)
        for key, value in [('KB_SHA256', kb_hash), ('DEV_SHA256', d.sha256(dev)),
                           ('CONFIG_SOURCE_SHA256', d.sha256(source)), ('CODE_PATHS', ('source.py',))]:
            stack.enter_context(patch.object(d, key, value))
        return dict(dataset='dataset', index_dir='index', kb_file='kb.jsonl', image_root='assets/images', root=root)

    def additional_fixture(self):
        d = driver()
        options = self.prepared_fixture()
        previous = d.prepare(**options)
        d.reserve_execution(self.tmp_path, previous.name)
        reservation = self.tmp_path / d.TOPIC / 'level2-execution-reservation.json'
        summary = put(previous / 'summary.json', {'status': 'failed', 'exit_code': 1})
        authorization = put(self.tmp_path / d.TOPIC / 'level2-additional-trajectory-authorization.json', {
            'approved': True, 'additional_trajectories': 1,
            'previous_run_tag': previous.name,
            'previous_run_sha256': d.sha256(previous / 'run.json'),
            'previous_reservation_sha256': d.sha256(reservation),
            'previous_summary_sha256': d.sha256(summary),
        })
        return options, authorization, reservation

    def native_fixture(self):
        d = driver()
        options = self.prepared_fixture()
        source = put(self.tmp_path / d.GEMMA_CONFIG_SOURCE, {
            'backend': 'gemma', 'method': 'ar', 'dtype': 'float32',
            'vision_dtype': 'bfloat16', 'max_context_tokens': 8192,
            'target_path': 'models/gemma-4-12B-it'})
        put(self.tmp_path / d.GEMMA_WORKER_PYTHON, {})
        (self.tmp_path / 'models/gemma-4-12B-it').mkdir(parents=True)
        changed = patch.object(d, 'GEMMA_CONFIG_SOURCE_SHA256', d.sha256(source))
        changed.start()
        self.addCleanup(changed.stop)
        return options

    def test_native_tools_freezes_flags_prompt_policy_and_revalidates(self):
        d = driver()
        self.assertIn('gemma_native_tools', inspect.signature(d.prepare).parameters)
        options = self.native_fixture()
        source = self.tmp_path / d.GEMMA_CONFIG_SOURCE
        original = source.read_bytes()
        for invalid in (1, 'true', None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                d.prepare(**options, gemma_thinking=True, gemma_native_tools=invalid)
        with self.assertRaises(ValueError):
            d.prepare(**options, gemma_native_tools=True)
        directory = d.prepare(**options, gemma_thinking=True, gemma_native_tools=True)
        run = json.loads((directory / 'run.json').read_text())
        self.assertIs(run['gemma_native_tools'], True)
        self.assertIs(run['config_snapshot']['native_tool_protocol'], True)
        self.assertIn('native function call', run['tool_instructions'])
        self.assertNotIn('exactly one JSON', run['tool_instructions'])
        self.assertIn('tool_state', run['tool_instructions'])
        self.assertNotIn('local_image_search', run['tool_instructions'])
        self.assertNotEqual(run['action_parsing_policy'], d.ACTION_PARSING_POLICY)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(d._revalidate(self.tmp_path, directory, run)['task_id'], 'dev')
        for key, replacement in (('gemma_native_tools', False), ('gemma_native_tools', 1),
                                 ('gemma_thinking', False), ('tool_instructions', 'changed'),
                                 ('action_parsing_policy', {'name': 'changed'})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                d._revalidate(self.tmp_path, directory, {**run, key: replacement})

    def test_native_tools_has_exactly_one_separate_reservation(self):
        d = driver()
        self.assertIn('gemma_native_tools', inspect.signature(d.reserve_execution).parameters)
        self.prepared_fixture()
        prior = {}
        for filename in ('level2-execution-reservation.json', 'level2-additional-execution-reservation.json',
                         'level2-gemma-thinking-execution-reservation.json'):
            path = put(self.tmp_path / d.TOPIC / filename, {'previous': filename})
            prior[path] = path.read_bytes()
        path = d.reserve_execution(self.tmp_path, 'native-tools', gemma_thinking=True, gemma_native_tools=True)
        self.assertTrue(path.endswith('/level2-gemma-native-tools-execution-reservation.json'))
        self.assertEqual(json.loads((self.tmp_path / path).read_text())['max_agent_trajectories'], 1)
        for name, content in prior.items(): self.assertEqual(name.read_bytes(), content)
        with self.assertRaises(FileExistsError):
            d.reserve_execution(self.tmp_path, 'duplicate', gemma_thinking=True, gemma_native_tools=True)
        with self.assertRaisesRegex(ValueError, 'additional'):
            d.reserve_execution(self.tmp_path, 'invalid', gemma_thinking=True, gemma_native_tools=True,
                                additional_authorization={'unused': True})
        for thinking, native in ((False, True), (True, 1)):
            with self.assertRaises(ValueError):
                d.reserve_execution(self.tmp_path, 'invalid', gemma_thinking=thinking, gemma_native_tools=native)

    def test_native_tools_cli_implies_thinking_and_requires_prepare(self):
        d = driver()
        from scripts.stage1 import run_interlv_timeout_retry as retry
        with patch.object(retry, 'prepare', return_value=d.ROOT / 'fixture') as prepare, redirect_stdout(io.StringIO()):
            self.assertEqual(d.main(['--prepare', '--gemma-native-tools', '--index-dir', 'index',
                                    '--kb-file', 'kb', '--image-root', 'images']), 0)
        self.assertIs(prepare.call_args.kwargs['gemma_thinking'], True)
        self.assertIs(prepare.call_args.kwargs['gemma_native_tools'], True)
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            d.main(['--run', 'missing', '--gemma-native-tools'])

    def test_native_tools_driver_supplies_dynamic_state_schemas_and_warmup(self):
        d = driver()
        self.assertIn('gemma_native_tools', inspect.signature(d.prepare).parameters)
        directory = d.prepare(**self.native_fixture(), gemma_thinking=True, gemma_native_tools=True)
        requests, schemas = [], []
        state = {'allowed_actions': ['local_text_search', 'local_text_to_image_search', 'finish']}
        executor = SimpleNamespace(stats={}, tool_state=lambda: state)
        class Client:
            worker_session, returncode = 'fixture', 0
            def __init__(self, **kwargs): self.request_timeout = kwargs['request_timeout']
            def __enter__(self): return self
            def send(self, request):
                self.request_warmup_timeout = self.request_timeout
                requests.append(request)
                return {}
            def close(self, **kwargs): return 0
        def agent(*args, **kwargs):
            self.assertEqual(args[0].request_timeout, 120)
            self.assertIs(kwargs['native_tool_protocol'], True)
            schemas.append(kwargs['tool_schema_provider']())
            state['allowed_actions'].insert(2, 'local_image_search')
            schemas.append(kwargs['tool_schema_provider']())
            return {'termination': 'turn_limit'}
        environment = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': d.GPU_UUID}
        embedder = SimpleNamespace(metadata={'fixture': True})
        with patch.object(d, 'net_namespace', return_value='net:[synthetic-offline]'), \
                patch.dict(os.environ, environment), redirect_stdout(io.StringIO()), \
                patch('scripts.decode.run_decode_matrix.wait_gpu', return_value=70000), \
                patch.object(d, 'validate_index_before_loading', return_value=SimpleNamespace(embedder=embedder)), \
                patch('sdbench.interlv_retrieval.QwenEmbedder', return_value=embedder), \
                patch('sdbench.interlv_retrieval.ToolExecutor'), \
                patch.object(d, 'StatefulInterLVTools', return_value=executor), \
                patch.dict('sys.modules', {'transformers': SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: object()))}), \
                patch.object(d, 'run_agent', side_effect=agent):
            d.run_prepared(directory, root=self.tmp_path, client_factory=Client)
        self.assertEqual(len(schemas), 2)
        self.assertEqual(requests[0]['generation']['max_new_tokens'], 0)
        self.assertEqual(requests[0]['tools'], schemas[0])
        self.assertNotIn('local_image_search', [s['function']['name'] for s in schemas[0]])
        self.assertIn('local_image_search', [s['function']['name'] for s in schemas[1]])

    def test_prepare_freezes_large_output_and_context_without_changing_source(self):
        d = driver()
        options = self.prepared_fixture()
        source = self.tmp_path / d.CONFIG_SOURCE
        original = source.read_bytes()
        directory = d.prepare(**options)
        run = json.loads((directory / 'run.json').read_text())
        initial = json.loads((directory / 'initial-request.json').read_text())
        self.assertEqual(run['budget']['max_new_tokens'], 32768)
        self.assertEqual(initial['generation']['max_new_tokens'], 32768)
        self.assertEqual(run['config_snapshot']['max_context_tokens'], 65536)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(d._revalidate(self.tmp_path, directory, run), initial)

    def test_gemma_thinking_preparation_freezes_target_and_preserves_sources(self):
        d = driver()
        self.assertTrue(hasattr(d, 'GEMMA_CONFIG_SOURCE'), 'Gemma thinking profile must exist')
        options = self.prepared_fixture()
        source = put(self.tmp_path / d.GEMMA_CONFIG_SOURCE, {
            'backend': 'gemma', 'method': 'ar', 'dtype': 'float32',
            'vision_dtype': 'bfloat16', 'max_context_tokens': 8192,
            'target_path': 'models/gemma-4-12B-it'})
        original = source.read_bytes()
        put(self.tmp_path / d.GEMMA_WORKER_PYTHON, {})
        (self.tmp_path / 'models/gemma-4-12B-it').mkdir(parents=True)
        with patch.object(d, 'GEMMA_CONFIG_SOURCE_SHA256', d.sha256(source)):
            directory = d.prepare(**options, gemma_thinking=True)
            run = json.loads((directory / 'run.json').read_text())
            self.assertEqual(run['worker_python'], 'envs/gemma/bin/python')
            self.assertEqual(run['config_source'], d.GEMMA_CONFIG_SOURCE)
            self.assertIs(run['config_snapshot']['enable_thinking'], True)
            self.assertEqual(run['config_snapshot']['max_context_tokens'], 65536)
            self.assertEqual(run['budget']['task_seconds'], 1200)
            self.assertIn('final response', run['tool_instructions'])
            self.assertIs(run['gemma_thinking'], True)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(d._revalidate(self.tmp_path, directory, run),
                             json.loads((directory / 'initial-request.json').read_text()))
            run['gemma_thinking'] = False
            with self.assertRaises(ValueError):
                d._revalidate(self.tmp_path, directory, run)

    def test_gemma_thinking_has_one_separate_reservation_and_no_legacy_extra(self):
        d = driver()
        self.assertTrue(hasattr(d, 'GEMMA_CONFIG_SOURCE'), 'Gemma thinking profile must exist')
        self.prepared_fixture()
        legacy = d.reserve_execution(self.tmp_path, 'legacy-qwen')
        original = (self.tmp_path / legacy).read_bytes()
        path = d.reserve_execution(self.tmp_path, 'gemma-thinking', gemma_thinking=True)
        self.assertNotEqual(path, legacy)
        self.assertEqual((self.tmp_path / legacy).read_bytes(), original)
        with self.assertRaises(FileExistsError):
            d.reserve_execution(self.tmp_path, 'second-gemma', gemma_thinking=True)
        with self.assertRaisesRegex(ValueError, 'additional'):
            d.reserve_execution(self.tmp_path, 'invalid', gemma_thinking=True,
                                additional_authorization={'unused': True})

    def test_additional_attempt_preserves_original_and_allows_only_one(self):
        d = driver()
        self.assertTrue(callable(getattr(d, 'additional_authorization_snapshot', None)))
        options, authorization, reservation = self.additional_fixture()
        original = reservation.read_bytes()
        snapshot = d.additional_authorization_snapshot(self.tmp_path)
        d.reserve_execution(self.tmp_path, 'additional-attempt', additional_authorization=snapshot)
        self.assertEqual(reservation.read_bytes(), original)
        extra = self.tmp_path / d.TOPIC / 'level2-additional-execution-reservation.json'
        self.assertEqual(json.loads(extra.read_text())['run_tag'], 'additional-attempt')
        with raises(FileExistsError):
            d.reserve_execution(self.tmp_path, 'third-attempt', additional_authorization=snapshot)
        with raises(FileExistsError):
            d.reserve_execution(self.tmp_path, 'default-second-attempt')

    def test_additional_authorization_must_bind_old_failed_run_and_single_credit(self):
        d = driver()
        self.assertTrue(callable(getattr(d, 'additional_authorization_snapshot', None)))
        options, authorization, reservation = self.additional_fixture()
        original = json.loads(authorization.read_text())
        for field, invalid in [('approved', False), ('additional_trajectories', 2),
                               ('additional_trajectories', True), ('previous_run_tag', 'other'),
                               ('previous_run_sha256', '0' * 64),
                               ('previous_reservation_sha256', '0' * 64),
                               ('previous_summary_sha256', '0' * 64)]:
            put(authorization, {**original, field: invalid})
            with raises(ValueError):
                d.additional_authorization_snapshot(self.tmp_path)
        put(authorization, original)
        put(self.tmp_path / d.TOPIC / original['previous_run_tag'] / 'summary.json', {'status': 'running'})
        with raises(ValueError):
            d.additional_authorization_snapshot(self.tmp_path)

    def test_additional_prepare_binds_prompt_authorization_and_does_not_reserve(self):
        d = driver()
        self.assertTrue(callable(getattr(d, 'additional_authorization_snapshot', None)))
        options, authorization, reservation = self.additional_fixture()
        directory = d.prepare(**options, additional_trajectory=True)
        run = json.loads((directory / 'run.json').read_text())
        self.assertEqual(run['additional_authorization']['sha256'], d.sha256(authorization))
        self.assertNotIn('local_image_search', run['tool_instructions'])
        self.assertNotIn('kb_1', run['tool_instructions'])
        self.assertFalse((self.tmp_path / d.TOPIC / 'level2-additional-execution-reservation.json').exists())
        self.assertEqual(d._revalidate(self.tmp_path, directory, run)['task_id'], 'dev')
        changed = {**run, 'tool_instructions': 'changed instructions'}
        with raises(ValueError):
            d._revalidate(self.tmp_path, directory, changed)
        put(authorization, {**json.loads(authorization.read_text()), 'note': 'changed'})
        with raises(ValueError):
            d._revalidate(self.tmp_path, directory, run)

    def test_additional_attempt_rejects_different_valid_index(self):
        d = driver()
        options, authorization, reservation = self.additional_fixture()
        replacement = self.tmp_path / 'other-index'
        shutil.copytree(self.tmp_path / 'index', replacement)
        (replacement / 'text_vectors.npy').write_text('different valid fixture vectors')
        manifest = json.loads((replacement / 'manifest.json').read_text())
        manifest['files']['text_vectors.npy'] = d.sha256(replacement / 'text_vectors.npy')
        put(replacement / 'manifest.json', manifest)
        with raises(ValueError, 'scope'):
            d.prepare(**{**options, 'index_dir': 'other-index'}, additional_trajectory=True)
        directory = d.prepare(**options, additional_trajectory=True)
        run = json.loads((directory / 'run.json').read_text())
        for field, replacement_value in [('index_dir', 'other-index'),
                                          ('input_sha256', {'different': '0' * 64}),
                                          ('initial_sha256', '0' * 64),
                                          ('config_snapshot', {})]:
            with raises(ValueError, 'scope'):
                d._revalidate(self.tmp_path, directory, {**run, field: replacement_value})

    def test_prepare_privacy_namespace_launcher_and_no_reservation(self):
        d = driver()
        options = self.prepared_fixture()
        output = io.StringIO()
        with redirect_stdout(output):
            directory = d.prepare(**options)
        assert output.getvalue() == ''
        for path in directory.iterdir():
            assert path.stat().st_mode & 0o777 == 0o600
        assert directory.stat().st_mode & 0o777 == 0o700
        run = json.loads((directory / 'run.json').read_text())
        assert 'SYNTHETIC PRIVATE QUESTION' not in (directory / 'run.json').read_text()
        assert not (self.tmp_path / d.TOPIC / 'level2-execution-reservation.json').exists()
        launch = (directory / 'launch.sh').read_text()
        assert 'unshare --user --map-root-user --net' in launch
        assert 'HF_HUB_OFFLINE=1' in launch and 'timeout' in launch and 'launch_job.sh' in launch
        assert run['config_snapshot'] == {
            **json.loads((self.tmp_path / d.CONFIG_SOURCE).read_text()),
            'max_pixels': 131072,
            'max_context_tokens': 65536,
        }
        assert len(run['input_sha256']) == 9

    def test_prepare_refuses_incomplete_images_and_config_drift(self):
        d = driver()
        options = self.prepared_fixture()
        asset_path = self.tmp_path / 'assets/manifest.json'
        asset = json.loads(asset_path.read_text())
        asset['audit']['missing'] = 1
        put(asset_path, asset)
        with raises(ValueError, 'asset provenance'):
            d.prepare(**options)
        source = self.tmp_path / d.CONFIG_SOURCE
        config = json.loads(source.read_text()); config['dtype'] = 'bfloat16'
        put(source, config)
        with raises(ValueError, 'configuration hash'):
            d.config_snapshot(self.tmp_path)

    def test_prepare_accepts_only_bound_single_image_exclusion_and_eligible_dev(self):
        from sdbench import interlv_data as data
        d = driver()
        options = self.prepared_fixture()
        rows = [dict(id=i, question='synthetic unrelated', answer='secret', entity_qid='Q1') for i in range(1, 226)]
        policy = {'schema_version': 1, 'excluded_missing_qids': ['Q5628230'],
                  'kb_sha256': d.KB_SHA256, 'level2_original_sha256': data.LEVEL2_ORIGINAL_SHA256,
                  'question_filter': data.missing_image_question_filter(rows)}
        index_path = self.tmp_path / 'index/manifest.json'
        asset_path = self.tmp_path / 'assets/manifest.json'
        index = json.loads(index_path.read_text()); assets = index['assets']
        assets.update(present=12372, missing=1, ready_for_index=False, ready_for_subset_index=True,
                      excluded_missing_images=[{'row_index': 10405, 'qid': 'Q5628230'}])
        assets['verified_images'] = [item for item in assets['verified_images'] if item['row_index'] != 10405]
        index.update(image_exclusion_policy=policy, excluded_missing_qids=['Q5628230'])
        put(index_path, index)
        provenance = json.loads(asset_path.read_text()); provenance.update(audit=assets, image_exclusion_policy=policy)
        put(asset_path, provenance)
        index['asset_manifest_sha256'] = d.sha256(asset_path)
        put(index_path, index)
        with patch.object(data, 'KB_SHA256', d.KB_SHA256):
            directory = d.prepare(**options)
            run = json.loads((directory / 'run.json').read_text())
            assert run['image_exclusion_policy'] == policy
            assert d._revalidate(self.tmp_path, directory, run)['task_id'] == 'dev'
            policy['question_filter']['eligible_ids'].remove(169)
            policy['question_filter']['excluded'].append({'id': 169, 'reasons': ['annotated_entity_qid']})
            put(index_path, index); put(asset_path, provenance)
            with raises(ValueError, 'development task is excluded'):
                d.index_snapshot(self.tmp_path, 'index', 'kb.jsonl', 'assets/images', 'assets/manifest.json')

    def test_prepare_rejects_unbound_exclusion_list(self):
        d = driver()
        options = self.prepared_fixture()
        path = self.tmp_path / 'index/manifest.json'
        manifest = json.loads(path.read_text()); manifest['excluded_missing_qids'] = ['Q5628230']
        put(path, manifest)
        with raises(ValueError, 'exclusion policies'):
            d.prepare(**options)

    def test_revalidate_refuses_changed_snapshot_and_source(self):
        d = driver()
        directory = d.prepare(**self.prepared_fixture())
        run = json.loads((directory / 'run.json').read_text())
        assert d._revalidate(self.tmp_path, directory, run)['task_id'] == 'dev'
        config = json.loads((directory / 'ar.config.json').read_text())
        config['max_pixels'] = 262144
        put(directory / 'ar.config.json', config)
        with raises(ValueError, 'AR configuration'):
            d._revalidate(self.tmp_path, directory, run)
        put(directory / 'ar.config.json', run['config_snapshot'])
        (self.tmp_path / 'source.py').write_text('changed code')
        with raises(ValueError, 'content changed'):
            d._revalidate(self.tmp_path, directory, run)

    def test_scoring_and_original_paths_are_denied_before_file_access(self):
        d = driver()
        for name in ('private/scoring.jsonl', 'private/level2.original.json'):
            with raises(ValueError, 'scoring/original'):
                d.local(self.tmp_path, name)

    def test_gpu_wait_failure_preserves_summary_and_consumes_single_budget(self):
        d = driver()
        directory = d.prepare(**self.prepared_fixture())
        environment = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': d.GPU_UUID}
        with patch.object(d, 'net_namespace', return_value='net:[synthetic-offline]'), patch.dict(os.environ, environment), \
                patch('scripts.decode.run_decode_matrix.wait_gpu', side_effect=TimeoutError('PRIVATE detail must not print')), \
                patch.object(d, 'validate_index_before_loading'), redirect_stdout(io.StringIO()) as output:
            code = d.run_prepared(directory, root=self.tmp_path)
        assert code == 1
        assert 'PRIVATE' not in output.getvalue()
        summary = json.loads((directory / 'summary.json').read_text())
        assert summary['failure'] == {'stage': 'gpu_wait', 'type': 'TimeoutError'}
        assert summary['worker']['state'] == 'not_started'
        assert summary['quality_evaluated'] is False
        assert (self.tmp_path / d.TOPIC / 'level2-execution-reservation.json').is_file()
        with raises(FileExistsError):
            d.reserve_execution(self.tmp_path, 'forbidden-second-trajectory')

    def test_asset_parent_manifest_hash_is_bound(self):
        d = driver()
        options = self.prepared_fixture()
        parent = put(self.tmp_path / 'assets/parent.json', {'synthetic': 'earlier image provenance'})
        asset_path = self.tmp_path / 'assets/manifest.json'
        asset = json.loads(asset_path.read_text())
        asset.update(parent_manifest='assets/parent.json', parent_manifest_sha256=d.sha256(parent))
        put(asset_path, asset)
        directory = d.prepare(**options)
        run = json.loads((directory / 'run.json').read_text())
        assert run['input_sha256']['assets/parent.json'] == d.sha256(parent)
        parent.write_text('changed prior provenance')
        with raises(ValueError, 'parent manifest'):
            d.index_snapshot(self.tmp_path, 'index', 'kb.jsonl', 'assets/images', 'assets/manifest.json')

    def test_approved_shared_resource_symlinks_allowed_but_arbitrary_links_denied(self):
        d = driver()
        self.prepared_fixture()
        with tempfile.TemporaryDirectory() as other:
            external = Path(other)
            for i, relative in enumerate((d.WORKER_PYTHON, d.CONTROLLER_PYTHON,
                    'models/Qwen2.5-VL-7B-Instruct', d.EMBEDDING_MODEL)):
                path = self.tmp_path / relative
                if path.is_dir(): path.rmdir()
                else: path.unlink()
                target = external / str(i)
                if relative.endswith('python'): target.write_text('synthetic interpreter')
                else: target.mkdir()
                path.symlink_to(target)
            assert d.config_snapshot(self.tmp_path)['dtype'] == 'float32'
            arbitrary = self.tmp_path / 'unexpected-link'
            arbitrary.symlink_to(external)
            with raises(ValueError, 'inside project'):
                d.local(self.tmp_path, arbitrary)
            with raises(ValueError, 'approved resource'):
                d.approved_resource(self.tmp_path, arbitrary)

    def test_revalidate_binds_all_input_paths_to_private_snapshot(self):
        d = driver()
        directory = d.prepare(**self.prepared_fixture())
        run = json.loads((directory / 'run.json').read_text())
        for key in ('index_dir', 'kb_file', 'image_root', 'asset_manifest', 'dataset'):
            changed = {**run, key: 'changed-input-path'}
            with raises(ValueError, 'input paths'):
                d._revalidate(self.tmp_path, directory, changed)

    def test_full_index_validation_rejects_corrupt_images_before_model_load(self):
        d = driver()
        from sdbench.interlv_retrieval import build_index
        from tests.test_interlv_retrieval import FakeEmbedder
        from PIL import Image
        root = self.tmp_path
        images = root / 'images'; images.mkdir()
        Image.new('RGB', (16, 16), 'red').save(images / 'a.png')
        kb = root / 'kb.jsonl'
        kb.write_text(json.dumps({'id': 'synthetic', 'qid': 'Q1', 'text': 'synthetic text',
            'image_path': 'data/image/a.png', 'local_image_path': 'data/image/a.png'}) + '\n')
        build_index(kb, images, root / 'index', embedder=FakeEmbedder())
        run = {'index_dir': 'index', 'kb_file': 'kb.jsonl', 'image_root': 'images'}
        checked = d.validate_index_before_loading(root, run)
        assert len(checked.rows) == 1
        assert not hasattr(checked.embedder, 'encode')  # Metadata-only, no Torch/model.
        (images / 'a.png').write_bytes(b'corrupt image')
        with patch('sdbench.interlv_retrieval.QwenEmbedder') as model, raises(ValueError, 'not ready'):
            d.validate_index_before_loading(root, run)
        model.assert_not_called()

    def test_task_hard_alarm_tightens_to_task_and_remaining_overall_budget(self):
        d = driver()
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0)
        with patch.object(d.time, 'monotonic', return_value=100.0):
            signal.setitimer(signal.ITIMER_REAL, 1790)
            assert d.arm_task_deadline(1890.0) == 1200.0
            remaining, interval = signal.getitimer(signal.ITIMER_REAL)
            assert 1199 < remaining <= 1200 and interval == 0
            assert d.arm_task_deadline(145.0) == 45.0
            remaining, interval = signal.getitimer(signal.ITIMER_REAL)
            assert 44 < remaining <= 45 and interval == 0
            with raises(d.DriverDeadline):
                d.arm_task_deadline(99.0)

    def test_jsonl_and_development_question_preserve_unicode_separators(self):
        d = driver()
        options = self.prepared_fixture()
        question = 'synthetic\u0085question\u2028with\u2029separators'
        private = self.tmp_path / 'dataset/private/dev_inputs.jsonl'
        payload = json.dumps({'id': 169, 'question': question}, ensure_ascii=False) + '\n'
        private.write_text(payload)
        manifest_path = self.tmp_path / 'dataset/manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['outputs']['dev_inputs.jsonl']['sha256'] = d.sha256(private)
        put(manifest_path, manifest)
        with patch.object(d, 'DEV_SHA256', d.sha256(private)):
            initial, _ = d.load_development(self.tmp_path, options['dataset'])
        assert initial['messages'][0]['content'] == question
        records = [{'content': question}, {'second': True}]
        jsonl = self.tmp_path / 'events.jsonl'
        jsonl.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
        assert d._jsonl(jsonl) == records

    def test_driver_exists(self):
        assert callable(driver().prepare)


    def test_dev_loader_answer_denial_and_no_scoring_read(self):
        tmp_path = self.tmp_path
        d = driver()
        data = tmp_path / 'dataset'
        private = data / 'private'
        private.mkdir(parents=True)
        payload = json.dumps({'id': 169, 'question': 'SYNTHETIC PRIVATE QUESTION'}) + '\n'
        (private / 'dev_inputs.jsonl').write_text(payload)
        manifest = {'schema_version': 1, 'upstream_revision': d.UPSTREAM_REVISION,
                    'counts': {'level2': 225, 'dev': 1, 'holdout': 224},
                    'split': {'dev_ids': [169], 'holdout_ids': [i for i in range(1, 226) if i != 169]},
                    'inputs': {'kb_sha256': d.KB_SHA256, 'level2_encrypted_sha256': d.LEVEL2_SHA256},
                    'outputs': {'dev_inputs.jsonl': {'sha256': hashlib.sha256(payload.encode()).hexdigest()},
                                'level2.original.json': {'sha256': d.ORIGINAL_SHA256}}}
        put(data / 'manifest.json', manifest)
        with patch.object(d, 'DEV_SHA256', hashlib.sha256(payload.encode()).hexdigest()):
            initial, evidence = d.load_development(tmp_path, data)
            assert initial['messages'] == [{'role': 'user', 'content': 'SYNTHETIC PRIVATE QUESTION'}]
            assert len(evidence) == 2  # No original/scoring content was needed.
            (private / 'dev_inputs.jsonl').write_text(json.dumps({'id': 169, 'question': 'q', 'answer': 'secret'}))
            bad = hashlib.sha256((private / 'dev_inputs.jsonl').read_bytes()).hexdigest()
            manifest['outputs']['dev_inputs.jsonl']['sha256'] = bad
            put(data / 'manifest.json', manifest)
            with patch.object(d, 'DEV_SHA256', bad), raises(ValueError, match='schema'):
                d.load_development(tmp_path, data)


    def test_budget_is_one_execution_globally_and_failure_stays_consumed(self):
        tmp_path = self.tmp_path
        d = driver()
        d.reserve_execution(tmp_path, 'one')
        with raises(FileExistsError):
            d.reserve_execution(tmp_path, 'two')
        record = json.loads((tmp_path / d.TOPIC / 'level2-execution-reservation.json').read_text())
        assert record['run_tag'] == 'one'
        assert record['max_agent_trajectories'] == 1
        assert (tmp_path / d.TOPIC / 'level2-execution-reservation.json').stat().st_mode & 0o777 == 0o600


    def test_no_namespace_refuses_before_gpu_and_saves_failure(self):
        tmp_path = self.tmp_path
        d = driver()
        tag = '20261021-000000-interlv-agent-qwen-ar-12345678'
        run_dir = tmp_path / d.TOPIC / tag
        run = {'run_tag': tag, 'run_type': 'smoke', 'parent_network_namespace': d.net_namespace(),
               **d.log_paths(tag, 'launch')}
        put(run_dir / 'run.json', run)
        code = d.run_prepared(run_dir, root=tmp_path)
        assert code != 0
        summary = json.loads((run_dir / 'summary.json').read_text())
        assert summary['failure']['stage'] == 'network_namespace'
        assert summary['worker']['state'] == 'not_started'
        assert not (tmp_path / d.TOPIC / 'level2-execution-reservation.json').exists()
        assert json.loads((tmp_path / run['worker_status']).read_text())['exit_code'] is None


    def test_evidence_requires_actual_later_model_request_and_distinct_tool_rounds(self):
        tmp_path = self.tmp_path
        d = driver()
        a, b = tmp_path / 'a', tmp_path / 'b'
        a.write_bytes(b'a'); b.write_bytes(b'b')
        ha, hb = d.sha256(a), d.sha256(b)
        ia, ib = image(a, ha), image(b, hb)
        observations = [
            {'kind': 'model', 'request_id': '0'},
            {'kind': 'tool', 'request_id': '0', 'observation': {'content': [ia], 'exit_code': 0}},
            {'kind': 'model', 'request_id': '1'},
            {'kind': 'tool', 'request_id': '1', 'observation': {'content': [ib], 'exit_code': 0}},
            {'kind': 'model', 'request_id': '2'}]
        requests = [{'request_id': '0', 'messages': []},
                    {'request_id': '1', 'messages': [{'role': 'tool', 'content': [ia]}]},
                    {'request_id': '2', 'messages': [{'role': 'tool', 'content': [ia]}, {'role': 'tool', 'content': [ib]}]}]
        evidence = d.visual_evidence(requests, observations)
        assert evidence['new_image_tool_rounds'] == 2
        assert evidence['new_image_followup_model_uses'] == 2
        evidence = d.visual_evidence([requests[0]], observations)
        assert evidence['new_image_followup_model_uses'] == 0
        same_round = [observations[0], {'kind': 'tool', 'request_id': '0', 'observation': {'content': [ia, ib]}}, observations[2]]
        assert d.visual_evidence(requests, same_round)['new_image_tool_rounds'] == 1


    def test_acceptance_rejects_fabricated_stats_and_parse_failures(self):
        d = driver()
        agent = {'model_turns': 3, 'parse_errors': 0, 'tool_errors': 0, 'termination': 'turn_limit'}
        evidence = {'new_image_tool_rounds': 2, 'new_image_followup_model_uses': 2, 'successful_tool_calls': 2}
        assert d.acceptance(agent, evidence, warmup_ok=True, worker_exit_code=0)
        assert not d.acceptance(agent, {**evidence, 'new_image_followup_model_uses': 0}, warmup_ok=True, worker_exit_code=0)
        assert not d.acceptance({**agent, 'parse_errors': 1}, evidence, warmup_ok=True, worker_exit_code=0)

    def test_prepared_tool_protocol_and_acceptance_policy_are_bound(self):
        d = driver()
        directory = d.prepare(**self.prepared_fixture())
        run = json.loads((directory / 'run.json').read_text())
        self.assertEqual(run.get('tool_protocol'), 'interlv-stateful-tools-v1')
        self.assertEqual(run.get('acceptance_policy'), 'decode-with-recovered-actions-v1')
        for field in ('tool_protocol', 'acceptance_policy'):
            with raises(ValueError):
                d._revalidate(self.tmp_path, directory, {**run, field: 'modified-policy'})

    def test_legacy_additional_authorization_cannot_fund_new_protocol(self):
        d = driver()
        options, authorization, reservation = self.additional_fixture()
        receipt = json.loads(authorization.read_text())
        previous = self.tmp_path / d.TOPIC / receipt['previous_run_tag'] / 'run.json'
        legacy = json.loads(previous.read_text())
        for key in ('tool_protocol', 'acceptance_policy'):
            legacy.pop(key)
        put(previous, legacy)
        put(authorization, {**receipt, 'previous_run_sha256': d.sha256(previous)})
        with raises(ValueError, 'scope'):
            d.prepare(**options, additional_trajectory=True)

    def test_execution_faults_do_not_pass_after_later_success(self):
        d = driver()
        agent = {'model_turns': 4, 'parse_errors': 0, 'tool_errors': 1, 'termination': 'turn_limit'}
        events = [
            {'kind': 'tool', 'request_id': '0', 'observation': {'error_type': 'MemoryError',
             'content': 'Tool error: MemoryError: resource failure'}},
            {'kind': 'tool', 'request_id': '1', 'observation': {'exit_code': 0}},
        ]
        evidence = {**d.visual_evidence([], events), 'new_image_tool_rounds': 2,
                    'new_image_followup_model_uses': 2, 'successful_tool_calls': 2}
        self.assertFalse(d.acceptance(agent, evidence, warmup_ok=True, worker_exit_code=0))

    def test_recovered_action_errors_pass_but_missing_or_unrecovered_evidence_fails(self):
        d = driver()
        agent = {'model_turns': 4, 'parse_errors': 0, 'tool_errors': 1, 'termination': 'turn_limit'}
        events = [
            {'kind': 'tool', 'request_id': '0', 'observation': {'error_type': 'ValueError',
             'content': 'Tool error: ValueError: image search requires a previously returned image handle'}},
            {'kind': 'tool', 'request_id': '1', 'observation': {'exit_code': 0}},
        ]
        evidence = {**d.visual_evidence([], events), 'new_image_tool_rounds': 2,
                    'new_image_followup_model_uses': 2, 'successful_tool_calls': 2}
        self.assertTrue(d.acceptance(agent, evidence, warmup_ok=True, worker_exit_code=0))
        self.assertFalse(d.acceptance(agent, {**evidence, 'unrecovered_tool_errors': 1},
                                      warmup_ok=True, worker_exit_code=0))
        missing = {k: v for k, v in evidence.items() if 'recover' not in k and 'observed' not in k}
        self.assertFalse(d.acceptance(agent, missing, warmup_ok=True, worker_exit_code=0))
        self.assertFalse(d.acceptance(agent, evidence, warmup_ok=True, worker_exit_code=1))
        self.assertFalse(d.acceptance({**agent, 'termination': 'model_error'}, evidence,
                                      warmup_ok=True, worker_exit_code=0))


if __name__ == "__main__":
    unittest.main()
