#!/usr/bin/env python3
"""Freeze and run ALFWorld development decoding checks and real text episodes."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, append_once, archive, directory, digest, launch, now, prepare_launcher, write
from scripts.alfworld.alfworld_text import SYSTEM, open_game, observation_message, public_observation, signature
sys.path.insert(0, str(ROOT))
from sdbench.balrog_sglang import ACTION_INSTRUCTION
from sdbench.balrog_formal import aggregate, fatal_error
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError
from sdbench.crafter_worker import normalize_worker_record
from sdbench.formal_run import _signals
from scripts.reproduction.reproduce_balrog import resolve_gpu, model_readiness, source_hashes
from scripts.decode.run_decode_matrix import wait_gpu

METHODS = ('ar', 'eagle3', 'dflash')


def read(path):
    return json.loads(Path(path).read_text())


def prepare(cpu, baseline, pair):
    cpu_summary = read(cpu / 'summary.json')
    if cpu_summary.get('check_passed') is not True or cpu_summary.get('exit_code') != 0:
        raise ValueError('ALFWorld CPU check must pass before GPU use')
    cpu_run = read(cpu / 'run.json')
    for p, sha in cpu_run['source_hashes'].items():
        if digest(p) != sha:
            raise ValueError('CPU checked code changed: ' + p)
    source = read(baseline / 'run.json')
    workers = source['workers']
    config = read(baseline / 'config.json')
    samples = read(cpu / 'samples.json')
    sample = samples[0]  # First declared task type, selected before model calls.
    if sample['split'] != 'train':
        raise ValueError('Smoke tasks must come from the train split')
    devices = [resolve_gpu(v) for v in pair.split(',')]
    if len(devices) != 2 or len({d['uuid'] for d in devices}) != 2:
        raise ValueError('Select exactly two different GPUs')
    out, run = archive('alfworld-agent-smoke')
    tmp = directory(ROOT / 'outputs/tmp/smoke' / out.name, '# ALFWorld Agent temporary files\n\nNative environment scratch files for this run.')
    worker_dir = directory(out / 'workers', '# Frozen workers\n\nOne unchanged worker configuration per decoding method, copied from the current BALROG run.')
    for method in METHODS:
        write(worker_dir / (method + '.json'), workers[method], exclusive=True)
    write(out / 'sample.json', sample, exclusive=True)
    # Two fixed observations from actual CPU actions, solely for decode equivalence.
    evidence = read(cpu / 'results' / (sample['task_id'] + '.json'))
    initial = [{'role': 'system', 'content': SYSTEM}, observation_message(sample['initial_observation'])]
    followup = deepcopy(initial)
    first = evidence['actions'][0]
    followup += [{'role': 'assistant', 'content': '<|ACTION|>' + first['action'] + '<|END|>'},
                 observation_message(first['observation'])]
    checks = [{'request_id': 'alfworld-check-' + str(i), 'benchmark': 'alfworld-text-development',
        'task_id': sample['task_id'], 'turn_id': i, 'messages': messages,
        'generation': {**config['generation'], 'max_new_tokens': 32, 'eos_token_ids': []}}
        for i, messages in enumerate((initial, followup))]
    write(out / 'check-requests.json', checks, exclusive=True)
    run.update(purpose='Validate ALFWorld text-only decoding equivalence, then run one fixed development task with AR/EAGLE-3/DFlash',
        questions=['Do identical ALFWorld inputs yield identical greedy tokens across the three methods?',
                   'Can the model select a legal action, receive real feedback and continue the episode?'],
        cpu_check=str(cpu), baseline_run=str(baseline), dataset=cpu_run['dataset'],
        dataset_manifest_sha256=cpu_run['dataset_manifest_sha256'], sample=sample, devices=devices,
        generation=config['generation'], max_turns=config['max_turns'], methods=list(METHODS),
        budget={'development_samples': 1, 'real_episodes': 3, 'decode_check_requests': 6, 'check_max_new_tokens': 32,
                'agent_max_new_tokens': 8192, 'max_turns': 64, 'max_context_tokens': 65536, 'gpu_count': 2,
                'wall_seconds': None, 'request_seconds': None, 'oom_restarts': 3, 'other_error_retries': 0},
        acceptance=['Six short outputs, all four AR-vs-speculative token comparisons exact',
                    'All three episodes end under the declared protocol and preserve raw outputs/timing/termination',
                    'Each method executes at least one legal action and receives a subsequent model response'],
        metrics=['completion tokens', 'prefill/decode/model seconds', 'acceptance counts', 'mean accepted length',
                 'environment steps', 'task won', 'truncation and failure outcomes'],
        comparison_scope='Development smoke only; same pair and inputs. Real interactive histories may diverge. No formal speedup or success-rate claim.',
        timing_scope='Warmup and fixed-input checks excluded from real episode metrics. All episode attempts including recovered OOM costs retained.',
        model_readiness=model_readiness(ROOT, workers), code_version=source.get('code_version'),
        source_hashes={**source_hashes(ROOT), **{str(p.relative_to(ROOT)): digest(p) for p in
            (Path(__file__).resolve(), ROOT / 'scripts/alfworld/alfworld_text.py', ROOT / 'scripts/common/alfworld_runs.py')}},
        worker_environment_reference=str(baseline / 'run.json'),
        input_hashes={str(p): digest(p) for p in [cpu / 'summary.json', cpu / 'samples.json', out / 'sample.json', out / 'check-requests.json', *worker_dir.glob('*.json')]})
    prepare_launcher(out, run, [ROOT / 'envs/alfworld-text/bin/python', '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out],
        {'OMP_NUM_THREADS': 2, 'OPENBLAS_NUM_THREADS': 2, 'HF_HUB_OFFLINE': 1, 'TRANSFORMERS_OFFLINE': 1,
         'ALFWORLD_DATA': run['dataset'], 'TMPDIR': tmp})
    launch(out, run)


class Worker:
    """Persistent method worker; only recognized CUDA OOMs restart (bounded)."""
    def __init__(self, out, run, method, phase, progress):
        self.out, self.run, self.method, self.phase, self.progress = out, run, method, phase, progress
        self.client, self.attempt, self.retry_rows = None, 0, []

    def start(self):
        key = f'{self.phase}-{self.method}-{self.attempt}'
        prefix = self.run['logs']['launcher'].removesuffix('.launcher.log') + '.' + key
        with Path(prefix + '.wait.log').open('x') as log:
            for d in self.run['devices']:
                wait_gpu(d['uuid'], 42000, 300, log)
        self.output = self.out / 'results/workers' / (key + '.jsonl')
        self.client = StreamWorkerClient(python=ROOT / 'envs/gemma/bin/python', config=self.out / 'workers' / (self.method + '.json'),
            gpu_uuid=self.run['devices'][0]['uuid'], gpu_uuids=[d['uuid'] for d in self.run['devices']],
            log_path=prefix + '.worker.log', output_path=self.output, cwd=ROOT, request_timeout=None)
        self.client.__enter__()
        write(self.out / 'results/workers' / (key + '.process.json'), {'pid': self.client.process.pid, 'command': self.client.command,
            'worker_session': self.client.worker_session, 'started_at': now()}, exclusive=True)
        self.progress(stage='loading', phase=self.phase, method=self.method, attempt=self.attempt, worker_pid=self.client.process.pid)

    def send(self, request, *, recover=True):
        while True:
            start = time.perf_counter()
            try:
                record = self.client.send(request)
                return record, time.perf_counter() - start, str(self.output)
            except WorkerResponseError as exc:
                detail = (exc.record or {}).get('response', {}).get('error', {})
                message = str(detail.get('message', '')).lower()
                is_oom = 'out of memory' in message and ('cuda' in message or 'outofmemoryerror' in str(detail).lower())
                if not (recover and self.phase == 'agent' and is_oom and self.run.get('_oom_restarts_used', 0) < self.run['budget']['oom_restarts']):
                    raise
                row = normalize_worker_record(exc.record or {}, time.perf_counter() - start, [])
                row.pop('raw_worker_record')
                row.update(request_id=request['request_id'], worker_output=str(self.output), retry=True, attempt=self.attempt)
                self.retry_rows.append(row)
                write(self.out / 'results' / ('oom-' + self.method + '-' + str(self.attempt) + '.json'), row, exclusive=True)
                self.close(failed=True)
                self.run['_oom_restarts_used'] = self.run.get('_oom_restarts_used', 0) + 1
                self.attempt += 1
                self.start()

    def close(self, failed=False):
        if self.client:
            code = self.client.close(graceful=not failed)
            write(self.output.with_suffix('.status.json'), {'exit_code': code, 'finished_at': now()}, exclusive=True)
            self.client = None
            if not failed and code != 0:
                raise RuntimeError('Worker exited with code ' + str(code))


def episode(out, run, method, worker, progress):
    folder = directory(out / 'results/episodes' / method,
        '# Development episode\n\nRequests, normalized responses, raw assistant text and environment events are chronological; raw tokens/cycles are referenced in worker JSONL files.')
    append_once(folder.parent / 'README.md', f'- [{method}]({method}/README.md): one frozen development episode.')
    sample = run['sample']
    env, state, obs = open_game(sample, run['dataset'])
    rows, steps, invalid, termination = [], 0, 0, 'running'
    success, feedback = False, ''
    messages = [{'role': 'system', 'content': SYSTEM}]
    started = time.perf_counter()
    def checkpoint():
        value = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'task_id': sample['task_id'], 'method': method,
            'termination': termination, 'success': success, 'responses': len(rows), 'environment_steps': steps,
            'invalid_actions': invalid, 'episode_wall_seconds': time.perf_counter() - started,
            'metrics': aggregate(rows + worker.retry_rows), 'closed_loop': steps > 0 and any(r.get('environment_steps_before', 0) > 0 for r in rows),
            'oom_restarts': worker.attempt, 'updated_at': now()}
        write(folder / 'episode-summary.json', value)
        return value
    try:
        if signature(obs) != sample['initial_signature']:
            raise ValueError('Initial observation differs from CPU-frozen sample')
        with (folder / 'requests.jsonl').open('x') as reqs, (folder / 'responses.jsonl').open('x') as resps, (folder / 'events.jsonl').open('x') as events:
            for turn in range(run['max_turns']):
                messages.append(observation_message(obs, feedback))
                request = {'request_id': f'{run["run_tag"]}:{method}:{turn}', 'benchmark': 'alfworld-text-development',
                    'task_id': sample['task_id'], 'turn_id': turn, 'messages': messages, 'generation': run['generation']}
                reqs.write(json.dumps(request) + '\n'); reqs.flush()
                progress(stage='generating', phase='agent', method=method, turn=turn + 1, environment_steps=steps)
                start, error, record, raw = time.perf_counter(), None, {}, str(worker.output)
                try:
                    record, elapsed, raw = worker.send(request)
                except WorkerError as exc:
                    error, record, elapsed = exc, exc.record or {}, time.perf_counter() - start
                    raw = str(worker.output)
                row = normalize_worker_record(record, elapsed, obs['actions'])
                row.pop('raw_worker_record')
                row.update(request_id=request['request_id'], turn=turn + 1, worker_output=raw, environment_steps_before=steps)
                if error:
                    row['error'] = {'type': type(error).__name__, 'message': str(error)}
                rows.append(row)
                resps.write(json.dumps(row) + '\n'); resps.flush()
                (folder / f'assistant-{turn:03d}.txt').write_text(record.get('response', {}).get('output_text', ''))
                if row['finish_reason'] == 'length':
                    termination = 'output_token_limit'
                elif error or row['status'] == 'error':
                    termination = 'model_error'
                else:
                    messages.append({'role': 'assistant', 'content': row['content'], 'reasoning_content': row['reasoning']})
                    if row['action'] is None:
                        invalid += 1
                        feedback = 'Your previous answer had no single admissible action. ' + ACTION_INSTRUCTION
                    else:
                        feedback = ''
                        begin = time.perf_counter()
                        state, reward, done = env.step(row['action'])
                        steps += 1
                        obs = public_observation(state)
                        success = bool(state['won'])
                        events.write(json.dumps({'turn': turn + 1, 'action': row['action'], 'reward': float(reward),
                            'done': bool(done), 'won': success, 'environment_seconds': time.perf_counter() - begin,
                            'observation': obs, 'observation_signature': signature(obs)}) + '\n'); events.flush()
                        if done:
                            termination = 'environment_terminated'
                checkpoint()
                print(json.dumps({'method': method, 'turn': turn + 1, 'tokens': row['completion_tokens'],
                                  'finish': row['finish_reason'], 'action': row['action'], 'termination': termination}), flush=True)
                if error and fatal_error(error):
                    raise error
                if termination != 'running':
                    break
            if termination == 'running':
                termination = 'turn_limit'
        return checkpoint()
    except BaseException:
        termination = 'infrastructure_error'
        raise
    finally:
        checkpoint()
        env.close()


def execute(out):
    run = read(out / 'run.json')
    results = directory(out / 'results', '# Smoke results\n\n[workers](workers/README.md) contains raw model records; [episodes](episodes/README.md) contains real Agent traces. Decode check results are separate JSON files.')
    directory(results / 'workers', '# Raw workers\n\nFiles are grouped by phase, method and recovery attempt. Process metadata and exit status accompany each JSONL.')
    directory(results / 'episodes', '# Real ALFWorld episodes\n\nMethod directories are added as they start; each contains one fixed development task. No formal results are stored here.')
    summary = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'state': 'running', 'check_passed': False,
               'logs': run['logs'], 'started_at': now(), 'episodes': {}, 'decode_check': None}
    def progress(**values):
        write(out / 'live.json', {**values, 'updated_at': now()})
    write(out / 'summary.json', summary)
    code, current = 1, None
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Frozen code changed: ' + name)
        for name, sha in run['input_hashes'].items():
            if digest(name) != sha:
                raise ValueError('Frozen input changed: ' + name)
        if digest(Path(run['dataset']) / 'manifest.json') != run['dataset_manifest_sha256']:
            raise ValueError('Dataset manifest changed')
        with _signals(0):
            requests, outputs = read(out / 'check-requests.json'), {}
            for method in METHODS:
                current = Worker(out, run, method, 'check', progress)
                current.start()
                outputs[method] = []
                for request in requests:
                    record, _, _ = current.send(request, recover=False)
                    response = record['response']
                    if response['status'] != 'ok' or len(response['output_token_ids']) != 32:
                        raise ValueError('Incomplete short decode response')
                    if method != 'ar' and not record.get('cycles'):
                        raise ValueError('Speculative decoding did not produce cycle traces')
                    outputs[method].append(response['output_token_ids'])
                current.close(); current = None
            exact = all(outputs[m] == outputs['ar'] for m in METHODS[1:])
            summary['decode_check'] = {'passed': exact, 'responses': 6, 'exact_comparisons': 4 if exact else None}
            write(results / 'decode-check.json', {'tokens': outputs, **summary['decode_check']}, exclusive=True)
            write(out / 'summary.json', summary)
            if not exact:
                raise ValueError('Short greedy outputs differ; full episode phase was not started')
            for method in METHODS:
                current = Worker(out, run, method, 'agent', progress)
                current.start()
                warmup = deepcopy(requests[0])
                warmup['request_id'] = run['run_tag'] + ':' + method + ':warmup'
                warmup['generation']['max_new_tokens'] = 8
                current.send(warmup, recover=False)
                summary['episodes'][method] = episode(out, run, method, current, progress)
                current.close(); current = None
                write(out / 'summary.json', summary)
            passed = len(summary['episodes']) == 3 and all(e['closed_loop'] and e['termination'] != 'model_error' for e in summary['episodes'].values())
            summary.update(state='completed' if passed else 'needs_diagnosis', check_passed=passed)
            code = 0 if passed else 2
    except BaseException as exc:
        traceback.print_exc()
        summary.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    finally:
        if current:
            try:
                current.close(failed=True)
            except Exception as exc:
                summary['cleanup_error'] = str(exc)
        summary.update(exit_code=code, finished_at=now())
        write(out / 'summary.json', summary)
        progress(stage='finished', state=summary['state'], exit_code=code)
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'execute'])
    p.add_argument('--cpu-run', type=Path)
    p.add_argument('--baseline-run', type=Path)
    p.add_argument('--pair', default='0,5')
    p.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.cpu_run.resolve(), a.baseline_run.resolve(), a.pair)
    else:
        raise SystemExit(execute(a.run_dir))
