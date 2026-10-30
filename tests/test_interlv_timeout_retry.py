"""CPU-only whole-trajectory retry tests using synthetic development input."""
from copy import deepcopy
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import unittest

from tests import test_interlv_agent_driver as fixtures
driver, put = fixtures.driver, fixtures.put


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


class RetryTests(unittest.TestCase):
    setUp = fixtures.DriverTests.setUp
    prepared_fixture = fixtures.DriverTests.prepared_fixture
    native_fixture = fixtures.DriverTests.native_fixture

    def prepare_group(self):
        from scripts.stage1 import run_interlv_timeout_retry as retry
        return retry, retry.prepare(**self.native_fixture())

    def executor(self, outcomes, seen):
        d = driver()
        def execute(directory, remaining):
            run = json.loads((directory / 'run.json').read_text())
            initial = d._revalidate(self.tmp_path, directory, run)
            d.reserve_execution(self.tmp_path, run['run_tag'], gemma_thinking=True,
                                gemma_native_tools=True, retry_group=run['retry_group'])
            seen.append(directory)
            self.assertEqual(initial['turn_id'], 0)
            self.assertEqual(len(initial['messages']), 1)
            self.assertEqual(run['budget']['worker_request_seconds'], 120)
            self.assertGreater(remaining, 0)
            outcome = outcomes[len(seen)-1]
            summary = {'run_tag': directory.name, 'run_type': 'smoke',
                       'status': 'passed' if outcome == 'passed' else 'failed',
                       'exit_code': 0 if outcome == 'passed' else 1,
                       'warmup_ok': True, 'failure': None, 'driver_wall_seconds': 12.5,
                       'worker': {'state': 'exited', 'exit_code': 0 if outcome == 'passed' else -15},
                       'agent': {'termination': 'finished' if outcome == 'passed' else 'model_error'}}
            if outcome != 'passed':
                summary['agent']['error_type'] = outcome
            put(directory / 'summary.json', summary)
            (self.tmp_path / run['status_file']).write_text(
                f"exit_code={summary['exit_code']}\nfinished_at=2026-10-22T00:00:00+08:00\n")
            return summary['exit_code']
        return execute

    def test_timeout_budget_is_120_but_load_has_separate_600_seconds(self):
        d = driver()
        self.assertEqual(d.BUDGET['worker_request_seconds'], 120)
        self.assertEqual(d.BUDGET['worker_load_seconds'], 600)

    def test_timeout_then_success_selects_success_preserves_failure_and_stops(self):
        retry, group = self.prepare_group()
        seen = []
        with redirect_stdout(io.StringIO()):
            code = retry.run_prepared(group, root=self.tmp_path,
                execute_attempt=self.executor(['WorkerTimeoutError', 'passed'], seen))
        self.assertEqual(code, 0)
        summary = json.loads((group / 'summary.json').read_text())
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0], seen[1])
        self.assertEqual(summary['selected_run'], str(seen[1].relative_to(self.tmp_path)))
        self.assertEqual(summary['retries_used'], 1)
        self.assertEqual(summary['all_attempt_wall_seconds'], 25.0)
        self.assertEqual(json.loads((seen[0]/'summary.json').read_text())['status'], 'failed')
        self.assertEqual(json.loads((seen[1]/'summary.json').read_text())['status'], 'passed')
        first = (seen[0] / 'initial-request.json').read_bytes()
        self.assertEqual(first, (seen[1] / 'initial-request.json').read_bytes())
        self.assertEqual(len(summary['attempts']), 2)

    def test_all_timeouts_stop_after_initial_plus_three_retries(self):
        retry, group = self.prepare_group()
        seen = []
        with redirect_stdout(io.StringIO()):
            code = retry.run_prepared(group, root=self.tmp_path,
                execute_attempt=self.executor(['WorkerTimeoutError'] * 4, seen))
        self.assertEqual(code, 1)
        summary = json.loads((group / 'summary.json').read_text())
        self.assertEqual(len(seen), 4)
        self.assertEqual(summary['retries_used'], 3)
        self.assertIsNone(summary['selected_run'])
        self.assertEqual(summary['stop_reason'], 'retry_limit')
        self.assertEqual(len({p.name for p in seen}), 4)

    def test_non_timeout_failure_is_not_retried(self):
        retry, group = self.prepare_group()
        seen = []
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path,
                execute_attempt=self.executor(['WorkerResponseError'], seen)), 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(json.loads((group / 'summary.json').read_text())['stop_reason'], 'non_timeout_failure')

    def test_first_success_needs_no_retry_and_cannot_execute_same_group_twice(self):
        retry, group = self.prepare_group()
        seen = []
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path,
                execute_attempt=self.executor(['passed'], seen)), 0)
            with self.assertRaises((ValueError, FileExistsError)):
                retry.run_prepared(group, root=self.tmp_path, execute_attempt=lambda *a: self.fail('rerun'))
        self.assertEqual(len(seen), 1)

    def test_preparation_reserves_nothing_and_uses_current_native_cli(self):
        from scripts.stage1 import run_interlv_timeout_retry as retry
        d = driver()
        with patch.object(retry, 'prepare', return_value=d.ROOT/'fixture') as prepare, redirect_stdout(io.StringIO()):
            self.assertEqual(d.main(['--prepare', '--gemma-native-tools', '--index-dir', 'index',
                                    '--kb-file', 'kb', '--image-root', 'images']), 0)
        self.assertTrue(prepare.called)

    def test_policy_or_source_drift_refuses_before_execution(self):
        retry, group = self.prepare_group()
        run = json.loads((group/'run.json').read_text())
        run['retry_policy']['max_retries'] = 4
        put(group/'run.json', run)
        seen = []
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path,
                execute_attempt=self.executor(['passed'], seen)), 1)
        self.assertEqual(seen, [])

    def test_source_drift_refuses_before_reserving_group(self):
        retry, group = self.prepare_group()
        (self.tmp_path/'source.py').write_text('changed')
        with redirect_stdout(io.StringIO()):
            code = retry.run_prepared(group, root=self.tmp_path,
                execute_attempt=lambda *a: self.fail('must not launch'))
        self.assertEqual(code, 1)
        self.assertFalse((self.tmp_path/retry.RESERVATION).exists())

    def test_cancel_during_attempt_records_started_attempt_and_never_retries(self):
        retry, group = self.prepare_group()
        seen = []
        def cancel(directory, remaining):
            seen.append(directory)
            raise InterruptedError('cancelled')
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path, execute_attempt=cancel), 124)
        summary = json.loads((group/'summary.json').read_text())
        self.assertEqual(len(seen), 1)
        self.assertEqual(summary['attempt_count'], 1)
        self.assertEqual(summary['completed_attempt_count'], 0)
        self.assertIsNone(summary['selected_run'])
        self.assertEqual(summary['stop_reason'], 'interrupted')
        self.assertIsNone(summary['all_attempt_wall_seconds'])

    def test_cancel_after_attempt_status_keeps_completed_attempt_cost(self):
        retry, group = self.prepare_group()
        seen = []
        execute = self.executor(['WorkerTimeoutError'], seen)
        def cancel_after_exit(directory, remaining):
            execute(directory, remaining)
            raise InterruptedError('cancelled during cleanup')
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path, execute_attempt=cancel_after_exit), 124)
        summary = json.loads((group/'summary.json').read_text())
        self.assertEqual(summary['attempt_count'], 1)
        self.assertEqual(summary['completed_attempt_count'], 1)
        self.assertEqual(summary['all_attempt_wall_seconds'], 12.5)
        self.assertIsNone(summary['selected_run'])

    def test_concurrent_controller_cannot_write_active_group_summary(self):
        retry, group = self.prepare_group()
        execute = self.executor(['passed'], [])
        def reentrant(directory, remaining):
            with self.assertRaises(FileExistsError):
                retry.run_prepared(group, root=self.tmp_path, execute_attempt=lambda *a: self.fail('duplicate'))
            self.assertFalse((group/'summary.json').exists())
            return execute(directory, remaining)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path, execute_attempt=reentrant), 0)

    def test_alarm_during_cleanup_is_deferred_until_child_is_reaped(self):
        from scripts.decode import run_decode_matrix as matrix
        process = subprocess.Popen(['sleep', '15'], start_new_session=True)
        old = signal.signal(signal.SIGALRM, matrix.interrupted)
        cleanup = matrix.stop_process
        record = {}
        def alarm_then_cleanup(child):
            os.kill(os.getpid(), signal.SIGALRM)
            cleanup(child)
        try:
            with patch.object(matrix, 'stop_process', side_effect=alarm_then_cleanup):
                with self.assertRaises(InterruptedError):
                    matrix.finalize_worker(process, record, self.tmp_path/'cleanup.json')
            self.assertIsNotNone(process.poll())
            self.assertEqual(record['pending_stop_signal'], signal.SIGALRM)
            self.assertNotIn('cleanup_error', record)
        finally:
            signal.signal(signal.SIGALRM, old)
            cleanup(process)

    def test_summary_status_disagreement_never_selects_success(self):
        retry, group = self.prepare_group()
        seen = []
        execute = self.executor(['passed'], seen)
        def mismatch(directory, remaining):
            execute(directory, remaining)
            return 1
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path, execute_attempt=mismatch), 1)
        self.assertIsNone(json.loads((group/'summary.json').read_text())['selected_run'])

    def test_loading_timeout_never_retries(self):
        retry, group = self.prepare_group()
        seen = []
        execute = self.executor(['WorkerTimeoutError'], seen)
        def loading_failure(directory, remaining):
            code = execute(directory, remaining)
            summary = json.loads((directory/'summary.json').read_text())
            summary.update(warmup_ok=False, failure={'stage': 'warmup', 'type': 'WorkerTimeoutError'})
            put(directory/'summary.json', summary)
            return code
        with redirect_stdout(io.StringIO()):
            self.assertEqual(retry.run_prepared(group, root=self.tmp_path, execute_attempt=loading_failure), 1)
        self.assertEqual(len(seen), 1)

    def test_attempt_claim_requires_group_and_cannot_be_consumed_twice(self):
        retry, group = self.prepare_group()
        run = json.loads((group/'run.json').read_text())
        first = self.tmp_path/run['first_attempt']
        child = json.loads((first/'run.json').read_text())
        with self.assertRaises(FileNotFoundError):
            retry.reserve_attempt(self.tmp_path, first.name, child['retry_group'])
        put(self.tmp_path/retry.RESERVATION,
            {'run_dir':str(group.relative_to(self.tmp_path)), 'run_sha256':driver().sha256(group/'run.json')})
        retry.reserve_attempt(self.tmp_path, first.name, child['retry_group'])
        with self.assertRaises(FileExistsError):
            retry.reserve_attempt(self.tmp_path, first.name, child['retry_group'])

    def test_real_subprocess_attempt_waits_for_exit_and_records_cleanup(self):
        retry, group = self.prepare_group()
        run = json.loads((group/'run.json').read_text())
        first = self.tmp_path/run['first_attempt']
        put(self.tmp_path/retry.RESERVATION,
            {'run_dir':str(group.relative_to(self.tmp_path)), 'run_sha256':driver().sha256(group/'run.json')})
        (first/'launch.sh').write_text('#!/usr/bin/env bash\nexit 7\n')
        self.assertEqual(retry.execute(first, 3, root=self.tmp_path), 7)
        status = json.loads((group/'results/process-01.json').read_text())
        self.assertEqual(status['exit_code'], 7)
        self.assertIn('finished_at', status)

    def test_launcher_keeps_timeout_in_owned_group_and_cancel_cleans_child(self):
        retry, group = self.prepare_group()
        run = json.loads((group/'run.json').read_text())
        first = self.tmp_path/run['first_attempt']
        child = json.loads((first/'run.json').read_text())
        self.assertIn('--foreground', child['command'])
        put(self.tmp_path/retry.RESERVATION,
            {'run_dir':str(group.relative_to(self.tmp_path)), 'run_sha256':driver().sha256(group/'run.json')})
        (first/'launch.sh').write_text(
            '#!/usr/bin/env bash\nexec timeout --foreground --kill-after=1s 15s bash -c '
            "'echo $$ > child.pid; exec sleep 15'\n")
        try:
            with self.assertRaises(subprocess.TimeoutExpired):
                retry.execute(first, 0.3, root=self.tmp_path)
            pid = int((self.tmp_path/'child.pid').read_text())
            for _ in range(30):
                proc = Path(f'/proc/{pid}/stat')
                if not proc.exists() or proc.read_text().split()[2] == 'Z':
                    break
                time.sleep(0.01)
            else:
                self.fail('nested child survived cancelled attempt')
            status = json.loads((group/'results/process-01.json').read_text())
            self.assertIsInstance(status['exit_code'], int)
        finally:
            if (self.tmp_path/'child.pid').exists():
                try: os.kill(int((self.tmp_path/'child.pid').read_text()), signal.SIGKILL)
                except ProcessLookupError: pass

    def test_pid_namespace_cancel_reaps_worker_in_a_separate_session(self):
        retry, group = self.prepare_group()
        first = self.tmp_path/json.loads((group/'run.json').read_text())['first_attempt']
        child = json.loads((first/'run.json').read_text())
        for flag in ('--pid', '--fork', '--kill-child=KILL', '--mount-proc'):
            self.assertIn(flag, child['command'])
        namespace = ['unshare', '--user', '--map-root-user', '--net', '--pid', '--fork',
                     '--kill-child=KILL', '--mount-proc']
        result = subprocess.run(namespace+[sys.executable, '-c', 'import sys; sys.exit(7)'], timeout=3)
        self.assertEqual(result.returncode, 7)
        put(self.tmp_path/retry.RESERVATION,
            {'run_dir':str(group.relative_to(self.tmp_path)), 'run_sha256':driver().sha256(group/'run.json')})
        script = self.tmp_path/'detached.py'
        script.write_text('import subprocess,sys,time,signal\n'
            'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
            'subprocess.Popen([sys.executable,"-c","import time; time.sleep(15)",'
            '"retry-detached-worker"],start_new_session=True)\n'
            'time.sleep(15)\n')
        import shlex
        command = ['timeout', '--foreground', '--kill-after=1s', '15s',
                   'unshare', '--user', '--map-root-user', '--net', '--pid', '--fork',
                   '--kill-child=KILL', '--mount-proc', sys.executable, str(script)]
        (first/'launch.sh').write_text('#!/usr/bin/env bash\n'+shlex.join(command)+'\n')
        original_finalize = retry.finalize_worker
        descendants, worker_pids = [], []
        def capture_then_finalize(process, record, path):
            queue = [process.pid]
            while queue:
                parent = queue.pop()
                children = Path(f'/proc/{parent}/task/{parent}/children')
                if children.exists():
                    pids = [int(pid) for pid in children.read_text().split()]
                    descendants.extend(pids); queue.extend(pids)
            for pid in descendants:
                cmdline = Path(f'/proc/{pid}/cmdline')
                if cmdline.exists() and b'retry-detached-worker' in cmdline.read_bytes():
                    worker_pids.append(pid)
            return original_finalize(process, record, path)
        try:
            with patch.object(retry, 'finalize_worker', side_effect=capture_then_finalize):
                with self.assertRaises(subprocess.TimeoutExpired):
                    retry.execute(first, 0.5, root=self.tmp_path)
            self.assertTrue(worker_pids, 'nested session worker actually started')
            for _ in range(100):
                remaining = [pid for pid in descendants if alive(pid)]
                if not remaining: break
                time.sleep(0.01)
            self.assertFalse(remaining, 'cancel left an active descendant')
        finally:
            for pid in descendants:
                try: os.kill(pid, signal.SIGKILL)
                except ProcessLookupError: pass

    def test_false_timeout_signals_are_not_retryable(self):
        from scripts.stage1 import run_interlv_timeout_retry as retry
        base = {'status': 'failed', 'exit_code': 1, 'warmup_ok': True, 'failure': None,
                'worker': {'state': 'exited', 'exit_code': -15},
                'agent': {'termination': 'model_error', 'error_type': 'WorkerTimeoutError'}}
        self.assertTrue(retry.retryable_timeout(base))
        changes = [dict(warmup_ok=False), dict(failure={'stage': 'warmup', 'type': 'WorkerTimeoutError'}),
                   dict(worker={'state': 'exited', 'exit_code': -15, 'cleanup_error': 'TimeoutError'}),
                   dict(agent={'termination': 'model_error', 'error_type': 'ValueError'}),
                   dict(status='passed'), dict(worker={'state': 'started', 'exit_code': None})]
        for changed in changes:
            with self.subTest(changed=changed):
                self.assertFalse(retry.retryable_timeout({**deepcopy(base), **changed}))


if __name__ == '__main__':
    unittest.main()
