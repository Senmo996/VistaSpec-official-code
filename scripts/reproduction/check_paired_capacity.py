#!/usr/bin/env python3
"""Bounded diagnostic replay of a failed multimodal request on balanced GPUs."""
import argparse
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction.reproduce_balrog_parallel import pair_devices
from sdbench.client import StreamWorkerClient
from sdbench.formal_run import BudgetExpired, RunInterrupted, _signals
from sdbench.runner import compare_matrix


def prepare(source, split_layer):
    if split_layer not in (12, 16, 20, 24):
        raise ValueError('Use an explicit supported diagnostic split')
    source = source.resolve()
    failures = []
    for path in sorted((source / 'results/workers').glob('*.jsonl')):
        for index, line in enumerate(path.read_text().splitlines()):
            row = json.loads(line).get('response', {})
            if 'out of memory' in str(row.get('error', {}).get('message', '')).lower():
                failures.append((path, index, row))
    if len(failures) != 1:
        raise ValueError('Expected exactly one archived CUDA OOM request')
    path, index, failed = failures[0]
    request = deepcopy(failed['request'])
    request['request_id'] = 'capacity-archived-57-images'
    request['generation']['max_new_tokens'] = 32
    stress = deepcopy(request)
    stress['request_id'] = 'capacity-synthetic-64-images'
    # Preserve all original messages; extend a separate diagnostic input only.
    image_count = sum(isinstance(m['content'], list) and any(
        b.get('type') in ('image', 'image_url') for b in m['content']) for m in stress['messages'])
    if image_count != 57:
        raise ValueError('This diagnostic expects the observed 57-image failure')
    for _ in range(64 - image_count):
        stress['messages'].append({'role': 'assistant', 'content': '<|ACTION|>go forward<|END|>'})
        stress['messages'].append(deepcopy(request['messages'][-1]))
    requests = [request, stress]
    tag = base.new_tag(f'paired-capacity-split{split_layer}')
    out, launch_id, logs = base.create_archive(ROOT, 'debug', tag)
    temporary = base.temporary_directory(ROOT, 'debug', tag)
    base.directory(out / 'results', 'Bounded diagnostic response records; never formal trajectories.')
    base.directory(out / 'workers', 'Original worker settings with an explicit decoder-layer placement change.')
    workers = {}
    for method in base.METHODS:
        worker = json.loads((source / 'workers' / f'{method}.json').read_text())
        worker['target_split_layer'] = split_layer
        workers[method] = worker
        base.write_json(out / 'workers' / f'{method}.json', worker, exclusive=True)
    with (out / 'requests.jsonl').open('x') as handle:
        for request in requests:
            handle.write(json.dumps(request) + '\n')
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)]
    run = {'run_tag': tag, 'run_type': 'debug', 'purpose': 'Diagnose 57-image prefill OOM and test 64-image headroom without changing precision',
           'question': 'Does rebalancing target layers preserve exact AR/SD outputs while fitting the observed long image history?',
           'acceptance': 'Six successful responses, four exact AR/SD comparisons, no CUDA OOM',
           'source_run': str(source), 'failure_source': {'file': str(path), 'line_index': index, 'request_id': failed['request_id']},
           'groups': pair_devices('0,5'), 'workers': workers, 'command': command,
           'budget': {'wall_seconds': 1800, 'deadline': (base.now() + timedelta(seconds=1800)).isoformat(),
                      'requests': 6, 'max_new_tokens': 32, 'gpu_count': 2, 'automatic_retries': 0},
           'logs': logs, 'launch_id': launch_id, 'tmux_session': 'capacity-' + tag,
           'script_sha256': base.sha256(__file__), **base.evidence(ROOT)}
    base.write_json(out / 'run.json', run, exclusive=True)
    base.write_json(out / 'summary.json', {'run_tag': tag, 'run_type': 'debug', 'state': 'prepared', 'exit_code': None}, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\ncd ' + shlex.quote(str(ROOT)) + '\n'
    launcher += 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
    launcher += 'export TMPDIR=' + shlex.quote(str(temporary)) + '\n'
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([tag, logs['status'], *command])
    launcher += ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    sealed = ['run.json', 'requests.jsonl', 'launch.sh'] + [f'workers/{m}.json' for m in base.METHODS]
    base.write_json(out / 'seal.json', {name: base.sha256(out / name) for name in sealed}, exclusive=True)
    base.index_run(ROOT, out, 'debug', logs)
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': logs}), flush=True)
    return out


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    records, comparison, code, error = {}, None, 1, None
    base.write_json(out / 'started.json', {'pid': os.getpid(), 'started_at': base.now().isoformat()}, exclusive=True)
    try:
        for name, digest in json.loads((out / 'seal.json').read_text()).items():
            if base.sha256(out / name) != digest:
                raise ValueError('Diagnostic input changed: ' + name)
        if base.sha256(__file__) != run['script_sha256']:
            raise ValueError('Diagnostic script changed')
        if any(base.evidence(ROOT)[key] != run[key] for key in ('source_hashes', 'protocol_hashes', 'controller_environment', 'worker_environment')):
            raise ValueError('Diagnostic source/environment changed')
        requests = [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()]
        uuids = [d['uuid'] for d in run['groups'][0]]
        from datetime import datetime
        seconds = datetime.fromisoformat(run['budget']['deadline']).timestamp() - time.time()
        with _signals(seconds):
            for method in base.METHODS:
                prefix = run['logs']['launcher'].removesuffix('.launcher.log') + '.' + method
                records[method] = []
                with StreamWorkerClient(python='envs/gemma/bin/python', config=out / 'workers' / f'{method}.json',
                        gpu_uuid=uuids[0], gpu_uuids=uuids, log_path=prefix + '.worker.log',
                        output_path=out / 'results' / f'{method}.jsonl', cwd=ROOT, request_timeout=500) as client:
                    for request in requests:
                        base.write_json(out / 'live.json', {'method': method, 'request': request['request_id'], 'stage': 'generating', 'at': base.now().isoformat()})
                        record = client.send(request)
                        records[method].append(record)
                        print(json.dumps({'method': method, 'request': request['request_id'], 'status': record['response']['status']}), flush=True)
            comparison = compare_matrix(requests, records, {'eagle3': 'ar', 'dflash': 'ar'}, worker_configs=run['workers'])
            if not comparison['passed']:
                raise RuntimeError('Capacity replay output comparison failed')
        code = 0
    except BaseException as exc:
        code = 75 if isinstance(exc, BudgetExpired) else 130 if isinstance(exc, (RunInterrupted, KeyboardInterrupt)) else 1
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
    finally:
        summary = {'run_tag': run['run_tag'], 'run_type': 'debug', 'check_passed': code == 0, 'exit_code': code,
                   'comparison': comparison, 'error': error, 'responses': sum(map(len, records.values())),
                   'finished_at': base.now().isoformat(), 'logs': run['logs']}
        base.write_json(out / 'summary.json', summary)
        base.write_json(out / 'live.json', {'stage': 'completed' if code == 0 else 'failed', 'exit_code': code})
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'execute'))
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--split-layer', type=int, default=16)
    args = parser.parse_args()
    if args.mode == 'execute':
        if args.run_dir is None:
            parser.error('--run-dir is required')
        return execute(args.run_dir.resolve())
    if args.source_run is None:
        parser.error('--source-run is required')
    prepare(args.source_run, args.split_layer)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
