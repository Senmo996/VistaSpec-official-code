#!/usr/bin/env python3
"""Finite development-input comparison of explicit AR and Transformers generate."""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta
from functools import wraps
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base


def read(path):
    return json.loads(Path(path).read_text())


def prepare(source):
    from sdbench.balrog_games import open_game
    from sdbench.balrog_formal import observation_signature
    from sdbench.balrog_sglang import ACTION_INSTRUCTION
    formal = read(source / 'run.json')
    config = read(source / 'config.json')
    frozen = [json.loads(line) for line in (source / 'samples.jsonl').read_text().splitlines()]
    tag = base.new_tag('native-generation-development')
    out, launch, logs = base.create_archive(ROOT, 'debug', tag)
    base.directory(out / 'inputs', 'Two independent development initial observations; no formal test outputs are replayed.')
    base.directory(out / 'results', 'Native and explicit AR token traces, text and exact comparisons.')
    requests, observations = [], []
    for game, starting_seed in [('baba-goto', 42), ('babyai-open', 43)]:
        rejected_seeds = []
        for seed in range(starting_seed, starting_seed + 256):
            if any(s['game'] == game and s['seed'] == seed for s in frozen):
                rejected_seeds.append(seed)
                continue
            env, obs, metadata = open_game(game, seed=seed, max_steps=64, profiles_path=config['profiles_path'])
            signature = observation_signature(obs)
            if not any(s['initial_signature'] == signature for s in frozen):
                break
            env.close()
            rejected_seeds.append(seed)
        else:
            raise ValueError('No independent initial state among 256 deterministic candidate seeds')
        try:
            img = out / 'inputs' / (game + '.png')
            obs['image'].save(img)
            item = {'game': game, 'seed': seed, 'initial_signature': signature, 'metadata': metadata,
                    'text': obs.get('text'), 'mission': obs.get('mission'), 'image': str(img),
                    'rejected_overlapping_seeds': rejected_seeds,
                    'selection': 'First distinct initial image/text signature in a fixed ascending seed range, without model evaluation'}
            observations.append(item)
            base.write_json(out / 'inputs' / (game + '.json'), item, exclusive=True)
            requests.append({'request_id': game, 'benchmark': 'balrog-development', 'task_id': game + '-dev-s' + str(seed),
                'turn_id': 0, 'messages': [
                    {'role': 'system', 'content': metadata['instructions'] + '\n\n' + ACTION_INSTRUCTION},
                    {'role': 'user', 'content': [
                        {'type': 'text', 'text': 'Current observation:\n' + '\n\n'.join(v for v in obs.get('text', {}).values() if isinstance(v, str) and v)},
                        {'type': 'image', 'path': str(img), 'sha256': base.sha256(img)}]}],
                'generation': config['generation']})
        finally:
            env.close()
    base.write_json(out / 'requests.json', requests, exclusive=True)
    base.write_json(out / 'worker.json', formal['workers']['ar'], exclusive=True)
    smoke_tag = base.new_tag('native-generation-adapter-check')
    smoke, smoke_launch, smoke_logs = base.create_archive(ROOT, 'smoke', smoke_tag)
    base.directory(smoke / 'results', 'Short paired native/explicit outputs used only to validate the diagnostic adapter.')
    deadline = (base.now() + timedelta(minutes=100)).isoformat()
    command = [sys.executable, '-B', '-u', str(SELF), 'execute', '--run-dir', str(out)]
    common = {'purpose': 'Determine whether repetition also occurs with native Transformers generate and its standard DynamicCache',
        'question': 'On identical independent development inputs, do native/full-dynamic and explicit/sliding-rollback paths match, terminate, or repeat?',
        'diagnostic_scope': 'Isolates decoding/cache implementation; model weights, processor, prompt template, placement and attention backend remain shared',
        'source_formal': str(source), 'inputs': str(out / 'requests.json'), 'worker_config': str(out / 'worker.json'),
        'gpu_uuids': [d['uuid'] for d in formal['groups'][0]], 'gpu_indices': [d['index'] for d in formal['groups'][0]],
        'development_inputs': observations, 'script_sha256': base.sha256(SELF),
        'repetition_analysis_sha256': base.sha256(ROOT / 'scripts/reproduction/analyze_balrog_outputs.py'),
        'protocol': 'Same FP32 text, BF16 vision, TF32 off, temperature zero, repetition penalty one and thinking enabled; two paths per input, alternating order',
        'metrics': ['exact_output_token_match', 'stop_reason', 'output_tokens', 'thought_closed', 'periodic_suffix', 'repeated_16gram_fraction'],
        'automatic_retries': 0, **base.evidence(ROOT)}
    run = {**common, 'run_tag': tag, 'run_type': 'debug', 'logs': logs, 'launch_id': launch,
        'command': command, 'tmux_session': 'native-' + tag, 'smoke_run': str(smoke),
        'budget': {'wall_seconds': 6000, 'long_stage_seconds': 5400, 'deadline': deadline, 'gpu_count': 2,
                   'requests': 4, 'max_new_tokens': 8192},
        'acceptance': 'All four responses validated and paired metadata/input equality checked; repetition is an outcome, not a requirement'}
    base.write_json(out / 'run.json', run, exclusive=True)
    smoke_run = {**common, 'run_tag': smoke_tag, 'run_type': 'smoke', 'logs': smoke_logs, 'launch_id': smoke_launch,
        'command': [str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', str(SELF), 'worker', '--run-dir', str(smoke)],
        'parent_run': str(out), 'budget': {'wall_seconds': 600, 'requests': 4, 'max_new_tokens': 32, 'gpu_count': 2},
        'acceptance': 'All four responses valid; native and explicit output tokens exactly equal for both development inputs'}
    base.write_json(smoke / 'run.json', smoke_run, exclusive=True)
    reservation = {'group_index': 0, 'gpu_indices': run['gpu_indices'], 'gpu_uuids': run['gpu_uuids'],
                   'diagnostic_run': str(out), 'release_status': logs['status'], 'deadline': deadline,
                   'authorization': 'User requested one GPU pair be freed for a native-generation experiment'}
    base.write_json(out / 'reservation.json', reservation, exclusive=True)
    base.write_json(out / 'seal.json', {str(p): base.sha256(p) for p in
        [out / 'run.json', out / 'requests.json', out / 'worker.json', smoke / 'run.json', SELF]
        + sorted((out / 'inputs').glob('*.png')) + sorted((out / 'inputs').glob('*.json'))}, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    launcher += 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([tag, logs['status'], *command]) + ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    for folder, typ, log in [(out, 'debug', logs), (smoke, 'smoke', smoke_logs)]:
        base.index_run(ROOT, folder, typ, log)
    print(json.dumps({'run_dir': str(out), 'smoke_run': str(smoke), 'reservation': str(out / 'reservation.json'),
                      'tmux_session': run['tmux_session'], 'logs': logs}), flush=True)


def native_backend(config, out):
    from sdbench.backends.gemma import GemmaBackend
    class DiagnosticBackend(GemmaBackend):
        def generate(self, request):
            self.native = ':native:' in request['request_id']
            self.config['ar_implementation'] = 'native_generate' if self.native else 'explicit_cache_loop'
            self.config['cache_implementation'] = 'full_dynamic' if self.native else 'sliding_rollback'
            self.forward_count = 0
            self.request_id = request['request_id']
            self.progress()
            if not self.native:
                return super().generate(request)
            original = self.target.forward
            @wraps(original)
            def placed_forward(*args, **kwargs):
                with self.placement.forward_scope():
                    result = original(*args, **kwargs)
                self.tick()
                return result
            self.target.forward = placed_forward
            try:
                return super().generate(request)
            finally:
                self.target.forward = original

        def progress(self):
            base.write_json(out / 'live.json', {'stage': 'generating', 'request_id': self.request_id,
                'forward_calls': self.forward_count, 'updated_at': base.now().isoformat(), 'pid': os.getpid()})

        def tick(self):
            self.forward_count += 1
            if self.forward_count % 128 == 0:
                self.progress()

        def _decode_target(self, **kwargs):
            result = super()._decode_target(**kwargs)
            self.tick()
            return result
    return DiagnosticBackend(deepcopy(config))


def worker(out):
    from sdbench.worker import execute_requests
    from scripts.reproduction.analyze_balrog_outputs import text_metrics, periodic_suffix
    run = read(out / 'run.json')
    parent = Path(run.get('parent_run', out))
    for path, digest in read(parent / 'seal.json').items():
        if base.sha256(path) != digest:
            raise ValueError('Frozen diagnostic input changed: ' + path)
    if base.sha256(ROOT / 'scripts/reproduction/analyze_balrog_outputs.py') != run['repetition_analysis_sha256']:
        raise ValueError('Repetition analysis source changed')
    config = read(run['worker_config'])
    requests = []
    for i, request in enumerate(read(run['inputs'])):
        for method in (['native', 'ar'] if i == 0 else ['ar', 'native']):
            req = deepcopy(request)
            req['request_id'] = run['run_tag'] + ':' + method + ':' + req['task_id']
            req['generation']['max_new_tokens'] = run['budget']['max_new_tokens']
            requests.append(req)
    base.write_json(out / 'started.json', {'pid': os.getpid(), 'started_at': base.now().isoformat()}, exclusive=True)
    records, comparisons, error, code = [], [], None, 1
    try:
        with (out / 'results/responses.jsonl').open('x') as handle:
            for record in execute_requests(requests, config, factory=lambda c: native_backend(c, out)):
                handle.write(json.dumps(record, allow_nan=False) + '\n'); handle.flush()
                response = record['response']
                if response['status'] != 'ok':
                    raise RuntimeError(str(response.get('error')))
                stem = str(len(records)) + '-' + ('native' if ':native:' in response['request_id'] else 'ar')
                (out / 'results' / (stem + '.txt')).write_text(response['output_text'])
                records.append(record)
                print(json.dumps({'completed_request': response['request_id'], 'tokens': len(response['output_token_ids']),
                                  'stop_reason': response['stop_reason'], 'at': base.now().isoformat()}), flush=True)
        for a, b in zip(records[::2], records[1::2]):
            a, b = a['response'], b['response']
            ac, bc = deepcopy(a['metadata']['comparison']), deepcopy(b['metadata']['comparison'])
            for c in (ac, bc):
                c.pop('cache_implementation')
            if ac != bc:
                raise ValueError('Paired inputs or shared generation conditions differ')
            comparisons.append({'task_id': a['request']['task_id'], 'shared_input_metadata_equal': True,
                'exact_output_tokens': a['output_token_ids'] == b['output_token_ids'],
                'first_different_token': next((i for i, (x, y) in enumerate(zip(a['output_token_ids'], b['output_token_ids'])) if x != y),
                    min(len(a['output_token_ids']), len(b['output_token_ids'])) if len(a['output_token_ids']) != len(b['output_token_ids']) else None)})
        if run['run_type'] == 'smoke' and not all(c['exact_output_tokens'] for c in comparisons):
            raise ValueError('Short native/explicit adapter check differs; stop before long experiment')
        code = 0
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
    finally:
        metrics = []
        for record in records:
            r = record['response']
            metrics.append({'request_id': r['request_id'], 'tokens': len(r['output_token_ids']), 'stop_reason': r['stop_reason'],
                'text_metrics': text_metrics(r['output_text']), 'periodic_suffix': periodic_suffix(r['output_token_ids'])})
        base.write_json(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': run['run_type'],
            'check_passed': code == 0, 'exit_code': code, 'completed_responses': len(records),
            'comparisons': comparisons, 'metrics': metrics, 'error': error, 'logs': run['logs'],
            'finished_at': base.now().isoformat()}, exclusive=True)
    return code


def execute(out):
    from scripts.decode.run_decode_matrix import wait_gpu
    from sdbench.formal_run import _signals
    run = read(out / 'run.json')
    child, error, code, stage = None, None, 1, None
    try:
        remaining = datetime.fromisoformat(run['budget']['deadline']).timestamp() - time.time()
        if remaining <= 0:
            raise RuntimeError('Diagnostic deadline expired')
        with _signals(remaining):
            with Path(run['logs']['wait']).open('x') as log:
                for uuid in run['gpu_uuids']:
                    wait_gpu(uuid, 42000, 300, log)
            for folder, seconds in [(Path(run['smoke_run']), 600), (out, run['budget']['long_stage_seconds'])]:
                stage = read(folder / 'run.json')
                command = [str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', str(SELF), 'worker', '--run-dir', str(folder)]
                worker_log = Path(stage['logs']['launcher'].removesuffix('.launcher.log') + '.worker.log')
                environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(run['gpu_uuids'])}
                with worker_log.open('x') as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    base.write_json(folder / 'worker-process.json', {'pid': child.pid, 'command': command, 'log': str(worker_log)}, exclusive=True)
                    result = child.wait(timeout=seconds)
                if folder != out:
                    Path(stage['logs']['status']).write_text(f'exit_code={result}\nfinished_at={base.now().isoformat()}\n')
                if result or not read(folder / 'summary.json')['check_passed']:
                    raise RuntimeError('Diagnostic stage failed: ' + str(folder))
            code = 0
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=20)
        if not (out / 'summary.json').exists():
            base.write_json(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': 'debug', 'check_passed': False,
                'exit_code': code, 'error': error, 'finished_at': base.now().isoformat(), 'logs': run['logs']}, exclusive=True)
        if stage and stage['run_type'] == 'smoke':
            smoke = Path(run['smoke_run'])
            if not (smoke / 'summary.json').exists():
                base.write_json(smoke / 'summary.json', {'run_tag': stage['run_tag'], 'run_type': 'smoke',
                    'check_passed': False, 'exit_code': child.returncode if child else code,
                    'error': error, 'finished_at': base.now().isoformat(), 'logs': stage['logs']}, exclusive=True)
            status = Path(stage['logs']['status'])
            if not status.exists():
                with status.open('x') as handle:
                    handle.write(f'exit_code={child.returncode if child else code}\nfinished_at={base.now().isoformat()}\n')
        base.write_json(out / 'controller-summary.json', {'exit_code': code, 'error': error, 'finished_at': base.now().isoformat()}, exclusive=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'execute', 'worker', 'launch'])
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.source_run.resolve()); return 0
    out = args.run_dir.resolve()
    if args.mode == 'worker':
        return worker(out)
    if args.mode == 'execute':
        return execute(out)
    run = read(out / 'run.json')
    if Path(run['logs']['launcher']).exists():
        raise ValueError('Already launched')
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
