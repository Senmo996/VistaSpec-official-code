#!/usr/bin/env python3
"""CPU-only acceptance of the formal scheduler using archived AR responses."""
from copy import deepcopy
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, archive, directory, launch, now, prepare_launcher, write
from scripts.alfworld.alfworld_formal import read, select_samples, jobs_for, completion_gate, episode, merge_metrics
from scripts.alfworld.run_alfworld_formal import controller_sources, FormalWorker
from sdbench.client import WorkerResponseError


def prepare(smoke):
    out, run = archive('alfworld-formal-controller-check')
    run.update(purpose='Validate 100-task sampling, 300-item scheduling, prerequisite gates and exact replay of the real AR development trajectory',
        source_smoke=str(smoke.resolve()), controller_sources=controller_sources(),
        budget={'model_calls': 0, 'gpu_count': 0, 'development_tasks': 1, 'replayed_trajectories': 2,
                'max_replayed_responses': 14, 'automatic_retries': 0, 'wall_seconds': None},
        acceptance=['Unique deterministic unseen sample matrix', 'Failed or incomplete prerequisite never passes',
                    'Formal messages/generation/actions match the real smoke AR trajectory',
                    'A length-stopped response does not execute its apparent action', 'OOM retry scope is bounded and preserves request identity'])
    tmp = directory(ROOT / 'outputs/tmp/smoke' / out.name, '# Formal harness CPU check temporary files\n\nNative environment scratch only; no GPU/model calls.')
    prepare_launcher(out, run, [sys.executable, '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out],
        {'OMP_NUM_THREADS': 2, 'OPENBLAS_NUM_THREADS': 2, 'TMPDIR': tmp})
    launch(out, run)


def execute(out):
    run = read(out / 'run.json')
    summary = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'check_passed': False, 'state': 'running',
        'logs': run['logs'], 'controller_sources': run['controller_sources'], 'model_calls': 0, 'checks': []}
    write(out / 'summary.json', summary)
    code = 1
    try:
        smoke = Path(run['source_smoke'])
        old = read(smoke / 'run.json')
        samples, audit = select_samples(old['dataset'])
        again, _ = select_samples(old['dataset'])
        assert samples == again and len(samples) == len({s['task_id'] for s in samples}) == 100
        assert all(s['split'] == 'valid_unseen' for s in samples)
        assert set(audit['selected_by_type']) == {s['task_type'] for s in samples}
        jobs = jobs_for(samples)
        pairs = [(task, j['method']) for j in jobs for task in j['task_ids']]
        assert len(jobs) == 60 and len(pairs) == len(set(pairs)) == 300
        assert Counter(m for _, m in pairs) == {'ar': 100, 'eagle3': 100, 'dflash': 100}
        summary['checks'].append('deterministic stratified 100 tasks; exact 300 unique job items')
        success = {'state': 'completed', 'exit_code': 0, 'completed_episodes': 300,
            'per_method': {m: {'completed_episodes': 100} for m in ['ar', 'eagle3', 'dflash']}}
        assert completion_gate(success, None, 'balrog') is False
        assert completion_gate(success, 0, 'balrog') is True
        def rejected(summary, code, kind):
            try:
                completion_gate(summary, code, kind)
            except RuntimeError:
                return
            raise AssertionError('An invalid prerequisite was accepted')
        rejected(success, 1, 'balrog')
        missing = deepcopy(success); missing['per_method']['ar']['completed_episodes'] = 99
        rejected(missing, 0, 'balrog')
        partial = {'state': 'completed', 'exit_code': 0, 'check_passed': True, 'decode_check': {'passed': True},
                   'episodes': {'ar': {'closed_loop': True, 'termination': 'environment_terminated'}}}
        rejected(partial, 0, 'alfworld')
        summary['checks'].append('completion requires exit status and complete per-method artifacts')
        from sdbench.balrog_formal import aggregate
        a, b = aggregate([]), aggregate([])
        a['decode_counts'].update(accepted_committed=1, proposed_path_token_count=2, verification_cycle_count=1)
        b['decode_counts'].update(accepted_committed=90, proposed_path_token_count=100, verification_cycle_count=30)
        merged = merge_metrics([a, b])
        assert merged['acceptance_rate'] == 91 / 102 and merged['mean_accepted_length'] == 91 / 31
        summary['checks'].append('acceptance metrics aggregate counts, not per-request rates')
        results = directory(out / 'results', '# CPU replay evidence\n\n[replay](replay/README.md) replays archived model output through real text dynamics; '
            '[length](length/README.md) tests truncation; [retry](retry/README.md) tests mocked CUDA failure recovery. Timings in replay records are inherited, not new performance measurements.')
        source_requests = [json.loads(line) for line in (smoke / 'results/episodes/ar/requests.jsonl').read_text().splitlines()]
        source_records = {d['response']['request_id']: d for d in
            (json.loads(line) for line in (smoke / 'results/workers/agent-ar-0.jsonl').read_text().splitlines())}
        source_episode = read(smoke / 'results/episodes/ar/episode-summary.json')
        assert source_episode['success'] and source_episode['termination'] == 'environment_terminated'
        class Replay:
            retry_rows = []
            output = smoke / 'results/workers/agent-ar-0.jsonl'
            index = 0
            def send(self, request):
                expected = source_requests[self.index]
                assert request['messages'] == expected['messages']
                assert request['generation'] == expected['generation']
                self.index += 1
                return deepcopy(source_records[expected['request_id']]), 0.0, str(self.output)
        replay = Replay()
        cfg = {**old, 'run_tag': run['run_tag'], 'run_type': 'smoke'}
        e = episode(output_dir=results / 'replay', run=cfg, sample=old['sample'], method='ar', worker=replay)
        assert replay.index == source_episode['responses'] == 13 and e['success'] and e['environment_steps'] == 12
        assert e['invalid_actions'] == source_episode['invalid_actions'] == 1
        summary['checks'].append('13 real smoke AR inputs and generation settings exactly replayed; 12 actions and success reproduced')
        class Length:
            retry_rows = []
            output = Replay.output
            def send(self, request):
                record = deepcopy(source_records[source_requests[0]['request_id']])
                record['response']['stop_reason'] = 'length'
                return record, 0.0, str(self.output)
        stopped = episode(output_dir=results / 'length', run=cfg, sample=old['sample'], method='ar', worker=Length())
        assert stopped['termination'] == 'output_token_limit' and stopped['environment_steps'] == 0
        assert stopped['metrics']['completion_tokens'] == len(source_records[source_requests[0]['request_id']]['response']['output_token_ids'])
        summary['checks'].append('length stop preserves tokens and executes no action even when text contains an action')
        trial = directory(results / 'retry', '# Mock retry check\n\nCPU-only synthetic CUDA errors; no model or GPU allocation. [results](results/README.md) holds retry evidence.')
        directory(trial / 'results', '# Retry artifacts\n\n[restarts](restarts/README.md) records a mocked retry.')
        directory(trial / 'results/restarts', '# Mock restart claims\n\nSynthetic error records used only by this CPU check.')
        fake_run = {'budget': {'oom_restarts': 3}}
        fw = FormalWorker(trial, fake_run, 0, {'key': 'cpu-mock', 'method': 'ar'}, lambda **kw: None)
        oom = WorkerResponseError('mock CUDA OOM', record={'response': {'status': 'error', 'error': {'message': 'CUDA out of memory'}}})
        class AlwaysOOM:
            def send(self, request):
                raise oom
        def start():
            fw.client = AlwaysOOM()
            fw.output = trial / f'raw-{fw.attempt}.jsonl'
        fw.start = start
        fw.close = lambda failed=False: None
        start()
        try:
            fw.send({'request_id': 'fixed-input'})
        except WorkerResponseError:
            pass
        else:
            raise AssertionError('Repeated OOM should stop after a fresh-worker retry')
        assert fw.attempt == 1 and len(fw.retry_rows) == 1
        summary['checks'].append('same failing request receives one fresh-worker retry, then stops; failed attempt retained')
        summary.update(check_passed=True, state='completed', selection=audit, replayed_responses=14,
                       warning='Replayed timing fields are original smoke measurements, not a new benchmark.')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        summary.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    summary.update(exit_code=code, finished_at=now())
    write(out / 'summary.json', summary)
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'execute'])
    p.add_argument('--smoke-run', type=Path)
    p.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.smoke_run)
    else:
        raise SystemExit(execute(a.run_dir))
