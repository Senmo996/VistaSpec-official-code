"""Portable preparation safety checks; no GPU, downloads, or model imports."""
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / 'scripts/reproduction/reproduce_balrog.py'
        if not path.exists():
            return
        spec = importlib.util.spec_from_file_location('portable_balrog_test', path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def setUp(self):
        self.assertTrue(hasattr(self, 'module'), 'portable BALROG entry is missing')
        parent = ROOT / 'outputs/tmp/smoke'
        parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent, prefix='portable-balrog-unit-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def config(self):
        return {'generation': {'max_new_tokens': 8192, 'temperature': 0.0,
                               'repetition_penalty': 1.0},
                'max_turns': 64, 'request_seconds': None, 'trajectory_seconds': None,
                'automatic_retries': 0,
                'warmup': {'messages': [{'role': 'user', 'content': [
                    {'type': 'image', 'path': 'repro/balrog/gradient.png'}]}]}}

    def test_new_gpu_deadline_and_warmup_do_not_mutate_protocol(self):
        original = self.config()
        before = json.loads(json.dumps(original))
        now = datetime(2030, 1, 2, 3, 4, tzinfo=timezone.utc)
        actual = self.module.materialize_config(original, root=self.root,
            gpu_uuid='GPU-explicit', budget_hours=2.5, started=now)
        self.assertEqual(original, before)
        self.assertEqual(actual['absolute_deadline'], '2030-01-02T05:34:00+00:00')
        self.assertEqual(actual['gpu_uuid'], 'GPU-explicit')
        image = actual['warmup']['messages'][0]['content'][0]
        self.assertEqual(image['path'], str(self.root / 'repro/balrog/gradient.png'))
        self.assertEqual(actual['generation'], before['generation'])

    def test_invalid_budget_is_rejected(self):
        for hours in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(hours=hours), self.assertRaises(ValueError):
                self.module.materialize_config(self.config(), root=self.root,
                    gpu_uuid='GPU-explicit', budget_hours=hours)

    def test_default_budget_has_no_wall_deadline_and_preserves_task_limits(self):
        original = self.config()
        original['absolute_deadline'] = '2000-01-01T00:00:00+00:00'
        before = json.loads(json.dumps(original))
        config = self.module.materialize_config(original, root=self.root, gpu_uuid='GPU-explicit')
        self.assertIsNone(config['absolute_deadline'])
        self.assertEqual(config['generation'], before['generation'])
        self.assertEqual(config['max_turns'], 64)
        self.assertEqual(config['automatic_retries'], 0)
        self.assertEqual(original, before)

    def test_warmup_cannot_escape_repository(self):
        value = self.config()
        value['warmup']['messages'][0]['content'][0]['path'] = '../outside.png'
        with self.assertRaises(ValueError):
            self.module.materialize_config(value, root=self.root,
                gpu_uuid='GPU-explicit', budget_hours=1)

    def test_stale_and_incomplete_validation_rejected(self):
        evidence = {'source_hashes': {'sdbench/a.py': 'aaa'},
                    'protocol_hashes': {'repro/balrog/samples.jsonl': 'bbb'},
                    'controller_environment': {'python': '3.10', 'packages': ['p==1']}}
        summary = dict(evidence, run_type='smoke', check_passed=True, exit_code=0,
                       samples_checked=100, max_steps=64)
        self.module.validate_validation(summary, evidence)
        for name, changed in [('source_hashes', {}), ('protocol_hashes', {}),
                              ('controller_environment', {}), ('samples_checked', 99),
                              ('check_passed', False), ('exit_code', 1)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.module.validate_validation(dict(summary, **{name: changed}), evidence)

    def test_gpu_resolution_uses_explicit_index_or_uuid(self):
        output = '0, GPU-one, Test GPU, 81920\n3, GPU-three, Test GPU, 81920\n'
        with patch.object(self.module.subprocess, 'check_output', return_value=output) as query:
            self.assertEqual(self.module.resolve_gpu('3')['uuid'], 'GPU-three')
            self.assertEqual(self.module.resolve_gpu('GPU-one')['index'], 0)
            with self.assertRaises(ValueError):
                self.module.resolve_gpu('7')
        self.assertEqual(query.call_args.args[0][0], 'nvidia-smi')

    def test_gpu_validation_rejects_other_device_or_stale_hashes(self):
        current = {'source_hashes': {'a': 'hash'}, 'protocol_hashes': {'b': 'hash'},
                   'worker_environment': {'python_version': 'test', 'packages': ['worker==1']}}
        summary = dict(current, run_type='smoke', check_passed=True, exit_code=0,
                       gpu_uuid='GPU-new', model_manifest_sha256='manifest',
                       models_full_sha256_verified=True)
        self.module.validate_gpu_validation(summary, current, 'GPU-new', 'manifest')
        for changed in ({'gpu_uuid': 'GPU-old'}, {'model_manifest_sha256': 'old'},
                        {'source_hashes': {}}, {'protocol_hashes': {}}, {'exit_code': 1},
                        {'models_full_sha256_verified': False},
                        {'worker_environment': {'packages': ['worker==2']}}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.module.validate_gpu_validation(dict(summary, **changed), current,
                                                    'GPU-new', 'manifest')

    def test_missing_worker_environment_does_not_require_an_install(self):
        with patch.object(self.module.subprocess, 'check_output') as query:
            self.assertIsNone(self.module.worker_environment(self.root))
            query.assert_not_called()

    def test_worker_environment_uses_worker_interpreter_without_torch_import(self):
        python = self.root / 'envs/gemma/bin/python'
        python.parent.mkdir(parents=True)
        python.write_text('placeholder')
        record = {'python_version': 'worker version', 'packages': ['torch==pinned']}
        with patch.object(self.module.subprocess, 'check_output', return_value=json.dumps(record)) as query:
            self.assertEqual(self.module.worker_environment(self.root), record)
        command = query.call_args.args[0]
        self.assertEqual(command[:3], [str(python), '-B', '-c'])
        self.assertNotIn('import torch', command[3])

    def test_formal_creation_preserves_protocol_and_refuses_overwrite(self):
        import shutil
        source = ROOT / 'repro/balrog'
        if not source.exists():
            self.skipTest('export protocol is not available yet')
        shutil.copytree(source, self.root / 'repro/balrog')
        (self.root / 'models').mkdir()
        manifest = self.root / 'models/manifest.json'
        manifest.write_text('{}')
        worker_python = self.root / 'envs/gemma/bin/python'
        worker_python.parent.mkdir(parents=True)
        worker_python.write_text('placeholder')
        current = {'source_hashes': {'sdbench/runtime.py': 'hash'},
                   'protocol_hashes': {'repro/balrog/samples.jsonl': 'hash'},
                   'controller_environment': {'python': 'test', 'packages': ['synthetic==1']},
                   'worker_environment': {'python': 'test-worker', 'packages': ['synthetic-worker==1']}}
        validation = self.root / 'validation.json'
        validation.write_text(json.dumps(dict(current, run_type='smoke', check_passed=True,
                                             exit_code=0, samples_checked=100, max_steps=64)))
        gpu_validation = self.root / 'gpu-validation.json'
        gpu_validation.write_text(json.dumps(dict(current, run_type='smoke', check_passed=True,
            exit_code=0, gpu_uuid='GPU-synthetic', models_full_sha256_verified=True,
            model_manifest_sha256=self.module.sha256(manifest))))
        original = {str(p.relative_to(self.root)): p.read_bytes()
                    for p in (self.root / 'repro').rglob('*') if p.is_file()}
        with patch.object(self.module, 'evidence', return_value=current), \
                patch.object(self.module, 'repository_versions', return_value={'DeepSpec': 'fixed'}), \
                patch.object(self.module, 'model_readiness', return_value={'models': []}), \
                patch.object(self.module, 'resolve_gpu', return_value={
                    'uuid': 'GPU-synthetic', 'index': 5, 'memory_mib': 81920}):
            kwargs = dict(gpu='5', budget_hours=1, validation=validation,
                          gpu_validation=gpu_validation, run_tag='20300102-030405-frozen-run',
                          root=self.root)
            out = self.module.prepare_formal(**kwargs)
            with self.assertRaises(FileExistsError):
                self.module.prepare_formal(**kwargs)
        self.assertEqual(json.loads((out / 'config.json').read_text())['gpu_uuid'], 'GPU-synthetic')
        self.assertEqual((out / 'samples.jsonl').read_bytes(), (source / 'samples.jsonl').read_bytes())
        run = json.loads((out / 'run.json').read_text())
        self.assertEqual(run['matrix']['episodes'], 300)
        self.assertIn('gpu', run['validation'])
        self.assertEqual(run['worker_environment'], current['worker_environment'])
        self.assertIn('scripts/reproduction/reproduce_balrog.py', run['command'])
        self.assertIn('execute', run['command'])
        self.assertFalse((out / 'started.json').exists())
        self.assertFalse((self.root / 'configs').exists())
        for relative, before in original.items():
            self.assertEqual((self.root / relative).read_bytes(), before)
        (out / 'started.json').write_text('{}')
        with patch.object(self.module.subprocess, 'run') as tmux:
            with self.assertRaises(ValueError):
                self.module.launch_run(out, root=self.root)
            tmux.assert_not_called()

    def test_environment_drift_rejected_before_tmux_or_execution(self):
        out = self.root / 'outputs/experiments/formal/balrog-reproduction/20300102-030405-frozen'
        out.mkdir(parents=True)
        config = {'absolute_deadline': '2099-01-01T00:00:00+00:00'}
        run = {'run_type': 'formal', 'source_hashes': {},
               'controller_environment': {'version': 'same'},
               'worker_environment': {'version': 'old'}}
        (out / 'run.json').write_text(json.dumps(run))
        (out / 'config.json').write_text(json.dumps(config))
        (out / 'seal.json').write_text('{}')
        with patch.object(self.module, 'controller_environment', return_value={'version': 'same'}), \
                patch.object(self.module, 'worker_environment', return_value={'version': 'new'}), \
                patch.object(self.module.subprocess, 'run') as tmux:
            with self.assertRaisesRegex(ValueError, 'worker environment'):
                self.module.launch_run(out, root=self.root)
            with self.assertRaisesRegex(ValueError, 'worker environment'):
                self.module.execute_run(out, root=self.root)
            tmux.assert_not_called()

    def test_run_tags_reject_traversal(self):
        self.assertEqual(self.module.valid_run_tag('20300102-030405-reproduction'),
                         '20300102-030405-reproduction')
        for tag in ('../old', 'old', '20300102-030405-../../old'):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.module.valid_run_tag(tag)

    def test_model_readiness_rejects_missing_or_wrong_revision(self):
        model = self.root / 'models/target'
        model.mkdir(parents=True)
        (model / 'config.json').write_text('{}')
        (model / 'weight.bin').write_bytes(b'1234')
        record = {'name': 'target', 'revision': 'pinned', 'local_path': 'models/target',
                  'status': 'verified', 'files': [
                      {'path': 'config.json', 'size': 2,
                       'sha256': self.module.sha256(model / 'config.json')},
                      {'path': 'weight.bin', 'size': 4,
                       'sha256': self.module.sha256(model / 'weight.bin')} ]}
        manifest = self.root / 'models/manifest.json'
        manifest.write_text(json.dumps({'models': [record]}))
        workers = {'ar': {'target_path': 'models/target', 'target_revision': 'pinned'}}
        result = self.module.model_readiness(self.root, workers)
        self.assertEqual(len(result['models']), 1)
        workers['ar']['target_revision'] = 'wrong'
        with self.assertRaises(ValueError):
            self.module.model_readiness(self.root, workers)
        workers['ar']['target_revision'] = 'pinned'
        (model / 'weight.bin').unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.module.model_readiness(self.root, workers)


if __name__ == '__main__':
    unittest.main()
