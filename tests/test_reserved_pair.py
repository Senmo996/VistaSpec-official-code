"""The reservation must gate only one group and preserve the recovery command."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.reproduction import run_balrog_reserved_pair as adapter
from scripts.reproduction import check_gemma_official_sampling as sampling
import signal
from datetime import timedelta
from types import SimpleNamespace


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ['BALROG_TEST_TMP'])
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.status = self.out / 'diagnostic.status'
        self.reservation = self.out / 'reservation.json'
        adapter.base.write_json(self.reservation, {'group_index': 0, 'release_status': str(self.status)})
        self.run = {'reservation': str(self.reservation),
                    'reservation_sha256': adapter.base.sha256(self.reservation),
                    'reservation_adapter_sha256': adapter.base.sha256(adapter.SELF)}

    def test_other_three_groups_do_not_wait(self):
        with patch.object(adapter.parallel, 'verify', return_value=self.run), patch.object(adapter.time, 'sleep') as sleep:
            for index in (1, 2, 3):
                adapter.gate(self.out, index)
            sleep.assert_not_called()
        self.assertFalse((self.out / 'reservation-released.json').exists())

    def test_reserved_group_releases_after_failed_diagnostic_is_reaped(self):
        def finish(_):
            self.status.write_text('exit_code=1\nfinished_at=2026-10-23T11:00:00+08:00\n')
        with patch.object(adapter.parallel, 'verify', return_value=self.run), patch.object(adapter.time, 'sleep', side_effect=finish) as sleep:
            adapter.gate(self.out, 0)
            sleep.assert_called_once()
        receipt = json.loads((self.out / 'reservation-released.json').read_text())
        self.assertIn('exit_code=1', receipt['diagnostic_status'])

    def test_changed_reservation_rejected(self):
        self.reservation.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Reservation changed'):
            adapter.check_adapter(self.run)

    def test_recovery_routing_preserves_protocol_arguments(self):
        route = adapter.SupervisorCommands(str(self.reservation))
        original = ['python', '-B', 'scripts/reproduction/reproduce_balrog_parallel.py', 'formal', '--continue-from', 'source', '--launch']
        with patch.object(adapter.subprocess, 'run') as run:
            route.run(original, timeout=300)
            expected = [*original]
            expected[2] = str(adapter.SELF)
            expected += ['--reservation', str(self.reservation)]
            run.assert_called_once_with(expected, timeout=300)
        check = ['python', '-B', 'scripts/reproduction/check_balrog_recovery.py', '--source-run', 'source']
        with patch.object(adapter.subprocess, 'run') as run:
            route.run(check)
            run.assert_called_once_with(check)

    def test_sampling_refuses_reused_process_identity(self):
        saved = {'pid': 123, 'argv': ['expected'], 'start_ticks': '10'}
        with patch.object(sampling, 'identity', return_value={**saved, 'start_ticks': '11'}), patch.object(sampling.os, 'kill') as kill:
            with self.assertRaisesRegex(ValueError, 'identity changed'):
                sampling.signal_owned(saved, signal.SIGSTOP)
            kill.assert_not_called()

    def test_sampling_verifies_controller_and_worker_in_their_actual_environments(self):
        run = {'source_hashes': {}, 'protocol_hashes': {}, 'controller_environment': 'python3.10-games', 'worker_environment': 'python3.12-gemma'}
        sampling.verify_evidence(run, run, worker=False)
        current = {**run, 'controller_environment': run['worker_environment']}
        sampling.verify_evidence(run, current, worker=True)
        with self.assertRaisesRegex(ValueError, 'Executing interpreter'):
            sampling.verify_evidence(run, current, worker=False)
        with self.assertRaisesRegex(ValueError, 'Executing interpreter'):
            sampling.verify_evidence(run, run, worker=True)

    def test_official_sampling_accepts_unspecified_default_penalty(self):
        official = {'do_sample': True, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}
        loaded = SimpleNamespace(**official, repetition_penalty=None)
        configured = sampling.sampling_config(loaded, official, 8192)
        self.assertEqual(configured.repetition_penalty, 1.0)
        self.assertEqual(configured.max_new_tokens, 8192)
        self.assertIsNone(loaded.repetition_penalty)
        loaded.repetition_penalty = 1.2
        with self.assertRaisesRegex(ValueError, 'non-default repetition penalty'):
            sampling.sampling_config(loaded, official, 8192)

    def test_sampling_refuses_unowned_process_group(self):
        saved = {'pid': 123, 'argv': ['expected'], 'start_ticks': '10'}
        with patch.object(sampling, 'identity', return_value=saved), patch.object(sampling.os, 'getpgid', return_value=456), patch.object(sampling.os, 'killpg') as kill:
            with self.assertRaisesRegex(ValueError, 'process group'):
                sampling.signal_owned(saved, signal.SIGTERM, process_group=True)
            kill.assert_not_called()

    def test_sampling_restores_reservation_controller_after_setup_failure(self):
        source = self.out / 'source'
        source.mkdir()
        sampling.base.write_json(source / 'run.json', {'logs': {'status': str(source / 'absent.status')}})
        sampling.base.write_json(source / 'live.json', {'stage': 'generating', 'forward_calls': 300})
        run = {'run_tag': 'unit', 'run_type': 'debug', 'source_run': str(source),
               'source_controller': {'pid': 123}, 'source_worker': {'pid': 456}, 'gpu_uuids': ['fake'],
               'logs': {'wait': str(self.out / 'wait.log')},
               'budget': {'deadline': (sampling.base.now() + timedelta(minutes=1)).isoformat()}}
        sampling.base.write_json(self.out / 'run.json', run)
        original = Path.read_text
        def read_text(path, *args, **kwargs):
            return 'Name: test\nState:\tT (stopped)\n' if str(path) == '/proc/123/status' else original(path, *args, **kwargs)
        with patch.object(sampling, 'verify', return_value=(run, self.out)), patch.object(sampling, 'signal_owned', return_value=True) as send, patch.object(Path, 'read_text', read_text), patch('scripts.decode.run_decode_matrix.wait_gpu', side_effect=RuntimeError('simulated GPU setup failure')):
            self.assertEqual(sampling.execute(self.out), 1)
        calls = [(c.args[0]['pid'], c.args[1]) for c in send.call_args_list]
        self.assertEqual(calls, [(123, signal.SIGSTOP), (456, signal.SIGTERM), (123, signal.SIGCONT)])
        self.assertTrue(json.loads((self.out / 'reservation-return.json').read_text())['resumed_old_controller'])
        self.assertFalse(json.loads((self.out / 'summary.json').read_text())['check_passed'])


if __name__ == '__main__':
    unittest.main()
