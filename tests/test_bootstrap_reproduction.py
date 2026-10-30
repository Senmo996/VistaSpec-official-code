"""Finite bootstrap safety checks; local temporary Git repositories, no network/GPU."""
import hashlib
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.reproduction import bootstrap_reproduction as bootstrap


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        parent = Path(os.environ.get('BOOTSTRAP_TEST_TMP', bootstrap.ROOT / 'outputs/tmp/debug'))
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.root), *args], text=True).strip()

    def repository(self):
        self.git('init', '-q')
        self.git('config', 'user.email', 'bootstrap-test@example.invalid')
        self.git('config', 'user.name', 'Bootstrap test')
        (self.root / 'file.txt').write_text('original\n')
        self.git('add', 'file.txt')
        self.git('commit', '-qm', 'fixture')
        return self.git('rev-parse', 'HEAD')

    def test_selection_requires_all_primary_pins(self):
        records = [{'name': name} for name in bootstrap.PRIMARY_SOURCES] + [{'name': 'other'}]
        self.assertEqual({x['name'] for x in bootstrap.select_records(records, bootstrap.PRIMARY_SOURCES)},
                         set(bootstrap.PRIMARY_SOURCES))
        self.assertEqual(len(bootstrap.select_records(records, bootstrap.PRIMARY_SOURCES, all_resources=True)), 5)
        with self.assertRaises(ValueError):
            bootstrap.select_records(records[1:], bootstrap.PRIMARY_SOURCES)

    def test_model_path_relocates_old_absolute_prefix(self):
        record = {'name': 'gemma', 'local_path': '/old/server/project/models/gemma'}
        self.assertEqual(bootstrap.resource_path(self.root, 'models', record), self.root / 'models/gemma')
        for path in ('models/../secret', '/old/server/other/gemma'):
            with self.assertRaises(ValueError):
                bootstrap.resource_path(self.root, 'models', {**record, 'local_path': path})
        with self.assertRaises(ValueError):
            bootstrap.resource_path(self.root, 'models', {'name': '../escape'})

    def test_existing_environment_is_never_adopted_or_modified(self):
        environment = self.root / 'envs/gemma'
        environment.mkdir(parents=True)
        sentinel = environment / 'do-not-touch'
        sentinel.write_text('active')
        with patch.object(bootstrap, 'run_command') as command:
            with self.assertRaisesRegex(ValueError, 'owned'):
                bootstrap.ensure_environment(self.root, 'gemma', 'python3.12', 'uv')
        command.assert_not_called()
        self.assertEqual(sentinel.read_text(), 'active')
        self.assertEqual(list(environment.iterdir()), [sentinel])

    def test_exact_checkout_passes_wrong_pin_and_dirty_worktree_fail(self):
        commit = self.repository()
        bootstrap.check_checkout(self.root, commit)
        with self.assertRaisesRegex(ValueError, 'commit'):
            bootstrap.check_checkout(self.root, '0' * 40)
        (self.root / 'file.txt').write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'changes'):
            bootstrap.check_checkout(self.root, commit)

    def test_verified_cuda_wheels_preserve_the_environment_lock_digest(self):
        environment = self.root / 'envs/gemma'
        (environment / 'bin').mkdir(parents=True)
        (environment / 'bin/python').write_text('fixture')
        lock = self.root / 'repro/locks/gemma.txt'
        lock.parent.mkdir(parents=True)
        lock.write_text('torch==2.9.1+cu128\ntorchvision==0.24.1+cu128\n')
        bootstrap.write_marker(environment, 'environment', 'gemma', ready=False)
        wheelhouse = self.root / 'wheels'
        wheelhouse.mkdir()
        (wheelhouse / 'fixture.whl').write_bytes(b'pinned-wheel')
        wheels = {'fixture.whl': hashlib.sha256(b'pinned-wheel').hexdigest()}
        def run(argv, **kwargs):
            return '3.12\n' if '-c' in argv else ''
        with patch.dict(os.environ, REPRO_DIRECT_PYPI='1', REPRO_TORCH_WHEELHOUSE=str(wheelhouse)), \
             patch.object(bootstrap, 'CUDA_WHEELS', wheels), patch.object(bootstrap, 'run_command', side_effect=run):
            bootstrap.ensure_environment(self.root, 'gemma', 'fixture-python', 'uv')
        marker = bootstrap.ownership(environment, 'environment', 'gemma')
        self.assertTrue(marker['ready'])
        self.assertEqual(marker['lock_sha256'], hashlib.sha256(lock.read_bytes()).hexdigest())

    def test_expected_patch_is_idempotent_but_extra_changes_rejected(self):
        commit = self.repository()
        (self.root / 'file.txt').write_text('patched\n')
        expected = subprocess.check_output(['git', '-C', str(self.root), 'diff', '--binary', 'HEAD'])
        bootstrap.check_checkout(self.root, commit, expected_patch=expected)
        (self.root / 'untracked.txt').write_text('extra')
        with self.assertRaisesRegex(ValueError, 'untracked'):
            bootstrap.check_checkout(self.root, commit, expected_patch=expected)

    def test_model_hash_and_path_validation(self):
        model = self.root / 'model'
        model.mkdir()
        (model / 'config.json').write_bytes(b'{}')
        files = [{'path': 'config.json', 'size': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}]
        bootstrap.verify_model(model, files)
        (model / 'config.json').write_bytes(b'[]')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            bootstrap.verify_model(model, files)
        with self.assertRaises(ValueError):
            bootstrap.verify_model(model, [{**files[0], 'path': '../escape'}])

    def test_download_refuses_incomplete_unowned_model(self):
        directory = self.root / 'models/gemma'
        directory.mkdir(parents=True)
        record = {'name': 'gemma', 'repo_id': 'example/gemma', 'revision': '1' * 40,
                  'files': [{'path': 'model.safetensors', 'size': 1, 'sha256': '0' * 64}]}
        with patch.object(bootstrap, 'run_command') as command:
            with self.assertRaisesRegex(ValueError, 'owned'):
                bootstrap.ensure_model(self.root, record)
        command.assert_not_called()
        self.assertEqual(list(directory.iterdir()), [])

    def test_cu128_and_editable_install_commands_are_explicit(self):
        commands = bootstrap.install_commands(self.root, 'gemma', 'uv')
        joined = '\n'.join(' '.join(c) for c in commands)
        self.assertIn('https://download.pytorch.org/whl/cu128', joined)
        self.assertIn('--no-deps', joined)
        self.assertIn('pip==24.3.1', joined)
        commands = bootstrap.install_commands(self.root, 'balrog-games', 'uv')
        joined = '\n'.join(' '.join(c) for c in commands)
        self.assertIn('Minigrid-BALROG', joined)
        self.assertIn('baba-is-ai', joined)
        for command in commands:
            for value in command:
                if value.startswith('/'):
                    self.assertTrue(Path(value).is_relative_to(self.root))

    def test_verification_report_refuses_overwrite(self):
        report = self.root / 'verified.json'
        bootstrap.write_report(report, {'model_verification': 'skipped'})
        with self.assertRaises(FileExistsError):
            bootstrap.write_report(report, {'model_verification': 'passed'})
        self.assertEqual(json.loads(report.read_text())['model_verification'], 'skipped')

    def test_verified_source_patch_is_applied_once(self):
        commit = self.repository()
        (self.root / 'file.txt').write_text('project fix\n')
        patch_text = subprocess.check_output(['git', '-C', str(self.root), 'diff', '--binary', 'HEAD'])
        self.git('checkout', '--', 'file.txt')
        project = self.root / 'destination'
        checkout = project / 'third_party/ViSpec'
        checkout.parent.mkdir(parents=True)
        # Move the small local fixture into its final path; no remote fetch.
        checkout.mkdir()
        (self.root / '.git').rename(checkout / '.git')
        (self.root / 'file.txt').rename(checkout / 'file.txt')
        subprocess.check_call(['git', '-C', str(checkout), 'remote', 'add', 'origin', 'https://example.invalid/ViSpec.git'])
        patches = project / 'repro/patches'
        patches.mkdir(parents=True)
        (patches / 'ViSpec.patch').write_bytes(patch_text)
        record = {'name': 'ViSpec', 'commit': commit, 'url': 'https://example.invalid/ViSpec.git'}
        bootstrap.ensure_source(project, record)
        bootstrap.ensure_source(project, record)
        self.assertEqual((checkout / 'file.txt').read_text(), 'project fix\n')

    def test_failed_setup_is_archived_with_real_status_and_index(self):
        def failure():
            raise ValueError('fixture failure')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(bootstrap.recorded_operation(self.root, 'fixture', failure), 1)
        summaries = list((self.root / 'outputs/experiments/smoke/reproduction-bootstrap').glob('*/summary.json'))
        self.assertEqual(len(summaries), 1)
        self.assertEqual(json.loads(summaries[0].read_text())['exit_code'], 1)
        self.assertIn(summaries[0].parent.name, (self.root / 'outputs/README.md').read_text())
        for folder in ('outputs/experiments', 'outputs/experiments/smoke',
                       'outputs/experiments/smoke/reproduction-bootstrap', 'outputs/logs/other'):
            self.assertTrue((self.root / folder / 'README.md').is_file())


if __name__ == '__main__':
    unittest.main()
