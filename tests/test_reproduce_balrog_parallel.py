import json
from datetime import timedelta
import tempfile
from pathlib import Path
import unittest
import signal
from types import SimpleNamespace
from unittest.mock import patch

from scripts.reproduction import reproduce_balrog_parallel as parallel
from sdbench.balrog_formal import GAMES, summarize_run


class ParallelProtocolTests(unittest.TestCase):
    def test_supervisor_continues_after_oom_and_stops_persistent_fresh_failure(self):
        from scripts.reproduction import run_balrog_auto_recovery as recovery
        for persistent, unlimited in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(persistent=persistent, unlimited=unlimited), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out = root / 'supervisor'
                out.mkdir()
                proof = {key: {} for key in ('source_hashes', 'protocol_hashes', 'controller_environment', 'worker_environment')}
                run = {'run_tag': 'supervisor', 'source_run': str(root / 'original'),
                       'cpu_summary': 'cpu', 'gpu_summary': 'gpu', 'capacity_summary': 'capacity',
                       'budget': {'deadline': None if unlimited else (parallel.base.now() + timedelta(hours=1)).isoformat(), 'max_automatic_restarts': 3},
                       'remove_time_limit': unlimited,
                       'logs': {'launcher': str(root / 'supervisor.launcher.log')}, **proof}
                (out / 'run.json').write_text(json.dumps(run))
                launches, state_sources = [], []
                def command(argv, *, stdout, **kwargs):
                    if argv[2].endswith('check_balrog_recovery.py'):
                        state_sources.append(argv[argv.index('--source-run') + 1])
                        result = root / ('state-' + str(len(state_sources)))
                    else:
                        self.assertEqual('--no-time-limit' in argv, unlimited)
                        result = root / ('formal-' + str(len(launches)))
                        source = argv[argv.index('--continue-from') + 1]
                        self.assertEqual(source, str(root / 'original') if not launches else str(launches[-1]))
                        launches.append(result)
                        result.mkdir()
                        failed = len(launches) == 1 or persistent
                        status = result / 'exit.status'
                        status.write_text('exit_code=' + str(int(failed)))
                        (result / 'run.json').write_text(json.dumps({'logs': {'status': str(status)},
                            'workers': {'dflash': {'target_split_layer': 16}}, 'tmux_session': 'fixture'}))
                        (result / 'summary.json').write_text(json.dumps({'exit_code': int(failed),
                            'completed_episodes': 200 if failed else 300}))
                        if failed:
                            workers = result / 'results/workers'
                            workers.mkdir(parents=True)
                            (workers / 'block.jsonl').write_text(json.dumps({'response': {'status': 'error',
                                'method': 'dflash', 'error': {'message': 'CUDA out of memory.'},
                                'metadata': {'comparison': {'input_token_ids_sha256': 'same-input'}}}}) + '\n')
                    stdout.write(json.dumps({'run_dir': str(result)}) + '\n')
                    return SimpleNamespace(returncode=0)
                with patch.object(recovery.base, 'evidence', return_value=proof), patch.object(recovery.subprocess, 'run', side_effect=command):
                    code = recovery.execute(out)
                summary = json.loads((out / 'summary.json').read_text())
                self.assertEqual(code, int(persistent))
                self.assertEqual(len(launches), 2)
                self.assertEqual(state_sources, [str(root / 'original'), str(launches[0])])
                self.assertEqual(summary['auto_restarts_used'], 1)
                self.assertEqual(len(summary['attempts']), 2)
                if persistent:
                    self.assertIn('same input', summary['error']['message'])

    def test_automatic_recovery_only_retries_new_cuda_oom_within_bound(self):
        from scripts.reproduction.run_balrog_auto_recovery import automatic_retry_reason
        self.assertIsNone(automatic_retry_reason('input-a', None, 0, 3))
        self.assertIsNone(automatic_retry_reason('input-b', 'input-a', 2, 3))
        self.assertIsNotNone(automatic_retry_reason(None, None, 0, 3))
        self.assertIn('same input', automatic_retry_reason('input-a', 'input-a', 1, 3))
        self.assertIn('budget', automatic_retry_reason('input-b', 'input-a', 3, 3))

    def test_claim_jobs_cover_each_task_method_once(self):
        samples = [{'task_id': str(i), 'game': GAMES[i % 5]} for i in range(100)]
        jobs = parallel.jobs_for(samples)
        identities = [(job['method'], task) for job in jobs for task in job['task_ids']]
        self.assertEqual(len(jobs), 15)
        self.assertEqual(len(identities), 300)
        self.assertEqual(len(set(identities)), 300)
        self.assertEqual([job['method'] for job in jobs[3:6]], ['eagle3', 'dflash', 'ar'])
        self.assertTrue(all(len(job['task_ids']) == 20 for job in jobs))

    def test_remaining_jobs_spread_tail_without_repeating_completed_work(self):
        samples = [{'task_id': str(i), 'game': GAMES[i % 5]} for i in range(100)]
        jobs = parallel.jobs_for(samples)
        before = json.loads(json.dumps(jobs))
        completed = {method + '/' + str(i) for method, n in [('ar', 86), ('eagle3', 100), ('dflash', 94)] for i in range(n)}
        remaining = parallel.remaining_jobs(jobs, completed)
        keys = [job['key'] for job in remaining]
        identities = [job['method'] + '/' + task for job in remaining for task in job['task_ids']]
        self.assertEqual(len(identities), 20)
        self.assertEqual(len(set(identities)), 20)
        self.assertTrue(set(identities).isdisjoint(completed))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertGreaterEqual(len(remaining), 4)
        self.assertTrue(all(0 < len(job['task_ids']) <= 5 for job in remaining))
        self.assertEqual(jobs, before)

    def test_no_wall_alarm_still_handles_stop_signals(self):
        previous = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(parallel.RunInterrupted):
            with parallel._signals(0):
                self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
                signal.raise_signal(signal.SIGTERM)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_pairs_reject_overlap_and_inadequate_memory(self):
        def device(value):
            return {'uuid': 'GPU-' + value, 'index': int(value), 'name': 'fixture', 'memory_mib': 46068}
        with patch.object(parallel.base, 'resolve_gpu', side_effect=device):
            self.assertEqual(len(parallel.pair_devices('0,5;1,2;3,4;6,7')), 4)
            for bad in ('0,1;1,2', '0', '0,1,2', '0,0'):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    parallel.pair_devices(bad)
        with patch.object(parallel.base, 'resolve_gpu', side_effect=lambda v: dict(device(v), memory_mib=20000)):
            with self.assertRaises(ValueError):
                parallel.pair_devices('0,1')

    def test_check_inputs_include_bounded_long_context_without_real_samples(self):
        requests = parallel.check_requests()
        self.assertEqual(len(requests), 4)
        self.assertTrue(all(r['generation']['max_new_tokens'] == 32 for r in requests))
        self.assertTrue(all(r['benchmark'] == 'synthetic-reproduction' for r in requests))
        self.assertGreater(len(requests[-1]['messages'][0]['content']), 50000)

    def test_concurrent_summary_defers_an_incomplete_final_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ep = out / 'results/episodes/ar/example'
            ep.mkdir(parents=True)
            (ep / 'episode-summary.json').write_text(json.dumps({
                'termination': 'output_token_limit', 'method': 'ar', 'game': 'babyai-goto'}))
            row = {'measurement_valid': True, 'completion_tokens': 3, 'timings': {}}
            (ep / 'responses.jsonl').write_text(json.dumps(row) + '\n' + '{"measurement_valid":')
            summary = summarize_run(out, {'run_tag': 'fixture', 'logs': {}}, state='running')
            self.assertEqual(summary['metrics']['completion_tokens'], 3)
            self.assertEqual(summary['metrics']['responses'], 1)

    def test_continuation_reuses_terminal_results_and_preserves_original_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            proof = {'protocol_hashes': {'inputs': 'frozen'}, 'controller_environment': {'version': 'fixed'},
                     'worker_environment': {'version': 'fixed'}}
            old_workers = {'ar': {'dtype': 'float32', 'target_split_layer': 24}}
            groups = [[{'uuid': 'GPU-a'}, {'uuid': 'GPU-b'}]]
            deadline = (parallel.base.now() + timedelta(hours=1)).isoformat()
            old = {'run_tag': 'source', 'run_type': 'formal', 'groups': groups, 'workers': old_workers,
                   'budget': {'deadline': deadline}, 'logs': {'status': str(source / 'exit.status')},
                   'jobs': [{'method': 'ar', 'task_ids': ['done', 'pending']}], **proof}
            def seal():
                (source / 'run.json').write_text(json.dumps(old))
                (source / 'seal.json').write_text(json.dumps({'run.json': parallel.base.sha256(source / 'run.json')}))
            seal()
            (source / 'exit.status').write_text('exit_code=1\n')
            (source / 'summary.json').write_text(json.dumps({'exit_code': 1, 'completed_episodes': 1, 'started_episodes': 2}))
            for task, termination in [('done', 'output_token_limit'), ('pending', 'interrupted')]:
                ep = source / 'results/episodes/ar' / task
                ep.mkdir(parents=True)
                (ep / 'episode-summary.json').write_text(json.dumps({'method': 'ar', 'task_id': task, 'termination': termination}))
                for name in ('responses.jsonl', 'events.jsonl', 'requests.jsonl'):
                    (ep / name).write_text('')
            workers = {'ar': {'dtype': 'float32', 'target_split_layer': 16}}
            plan = parallel.continuation_plan(source, proof, workers, groups)
            self.assertEqual(set(plan['inherited_completed']), {'ar/done'})
            self.assertEqual(set(plan['resume_from']), {'ar/pending'})
            self.assertEqual(plan['original_deadline'], deadline)
            self.assertTrue(all(parallel.base.sha256(p) == d for p, d in plan['source_snapshot'].items()))
            with self.assertRaisesRegex(ValueError, 'Only decoder placement'):
                parallel.continuation_plan(source, proof, {'ar': {'dtype': 'bfloat16', 'target_split_layer': 16}}, groups)
            old['budget']['deadline'] = (parallel.base.now() - timedelta(seconds=1)).isoformat()
            seal()
            with self.assertRaisesRegex(ValueError, 'deadline expired'):
                parallel.continuation_plan(source, proof, workers, groups)
            archived = (source / 'run.json').read_bytes()
            authorized = parallel.continuation_plan(source, proof, workers, groups, no_time_limit=True)
            self.assertEqual(authorized['original_deadline'], old['budget']['deadline'])
            self.assertTrue(authorized['remove_time_limit'])
            self.assertIn('User explicitly requested', authorized['time_limit_authorization'])
            self.assertEqual(set(authorized['resume_from']), {'ar/pending'})
            self.assertEqual((source / 'run.json').read_bytes(), archived)
            old['budget']['deadline'] = None
            seal()
            unlimited = parallel.continuation_plan(source, proof, workers, groups)
            self.assertIsNone(unlimited['original_deadline'])


if __name__ == '__main__':
    unittest.main()
