#!/usr/bin/env python3
"""Prepare/run a bounded three-method decode check on a new server.

Preparation is CPU/I/O only. ``--launch`` starts the archived check in tmux.
The 3 synthetic inputs x 3 methods x 32 output tokens are correctness evidence,
not a throughput benchmark and not formal task samples.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.reproduce_balrog import (directory, evidence, load_protocol, new_tag,
    now, resolve_gpu, sha256, write_json)


def build_requests(root):
    image = {'type': 'image', 'path': str(root / 'repro/balrog/gradient.png')}
    histories = [
        [{'role': 'user', 'content': 'Explain why an empty Python function returns None.'}],
        [{'role': 'user', 'content': [image, {'type': 'text', 'text': 'Describe these colors briefly.'}]}],
        [{'role': 'user', 'content': [image, {'type': 'text', 'text': 'Remember this image.'}]},
         {'role': 'assistant', 'content': 'I will compare the next observation with this image.'},
         {'role': 'user', 'content': [image, {'type': 'text', 'text': 'Is this the same image? Explain briefly.'}]}],
    ]
    return [{'request_id': 'reproduction-' + name, 'benchmark': 'synthetic-reproduction',
             'task_id': name, 'turn_id': int(index == 2), 'messages': copy.deepcopy(messages),
             'generation': {'max_new_tokens': 32, 'temperature': 0.0, 'repetition_penalty': 1.0}}
            for index, (name, messages) in enumerate(zip(('text', 'image', 'image-history'), histories))]


def build_matrix(workers, prefix):
    rows = []
    for method in ('ar', 'eagle3', 'dflash'):
        row = {'name': method, 'python': 'envs/gemma/bin/python',
               'config': copy.deepcopy(workers[method]), 'min_free_mib': 65000,
               'log': prefix + '.' + method + '.worker.log',
               'status': prefix + '.' + method + '.status'}
        if method != 'ar':
            row['reference'] = 'ar'
        rows.append(row)
    return rows


def validate_plan(run, requests, workers, root):
    if requests != build_requests(root):
        raise ValueError('Prepared synthetic requests differ from the frozen check')
    rows = run['workers']
    if len(rows) != 3 or [r['name'] for r in rows] != ['ar', 'eagle3', 'dflash']:
        raise ValueError('Expected one worker for each of the three methods')
    for row in rows:
        method = row['name']
        if (row['config'] != workers[method] or row['python'] != 'envs/gemma/bin/python'
                or row['min_free_mib'] != 65000 or row.get('reference') != (None if method == 'ar' else 'ar')):
            raise ValueError('Prepared worker differs from the frozen protocol: ' + method)
    budget = run['budget']
    for key, cap in [('total_seconds', 3600), ('worker_seconds', 900), ('gpu_wait_seconds', 600)]:
        value = budget[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= cap:
            raise ValueError('Prepared GPU check exceeds its finite budget')
    if any(budget.get(k) != v for k, v in [('automatic_retries', 0), ('requests_per_method', 3), ('max_new_tokens', 32)]):
        raise ValueError('Prepared GPU check changed its request budget')


def receipt(summary, proof, gpu_uuid, model_manifest_sha256):
    comparison = summary.get('comparison') or {}
    passed = (summary.get('exit_code') == 0 and comparison.get('passed') is True
              and comparison.get('worker_count') == 3 and comparison.get('request_count') == 3
              and len(comparison.get('comparisons', [])) == 6
              and all(c.get('matched') is True for c in comparison.get('comparisons', [])))
    return {**summary, **proof, 'check_passed': passed, 'run_type': 'smoke',
            'gpu_uuid': gpu_uuid, 'model_manifest_sha256': model_manifest_sha256,
            'scope': '3 synthetic inputs, 3 methods, 32 output tokens; exact AR/SD equality and trace checks; no formal performance claim'}


def prepare(gpu_selection, budget_seconds):
    if not math.isfinite(budget_seconds) or not 0 < budget_seconds <= 3600:
        raise ValueError('GPU check budget must be finite, positive and at most 3600 seconds')
    _, _, workers = load_protocol(ROOT)
    gpu = resolve_gpu(gpu_selection)
    tag = new_tag('reproduction-decode')
    out = ROOT / 'outputs/experiments/smoke/reproduction-decode' / tag
    out.mkdir(parents=True, exist_ok=False)
    directory(out, 'Finite new-server GPU correctness check. See run.json, summary.json, resource-verification.json and results/.')
    directory(out.parent, 'One archived bounded GPU check per dated directory; no formal benchmark results.')
    logs = directory(ROOT / 'outputs/logs/eval/smoke', 'Smoke launcher, worker and exit-status logs.')
    prefix = str(logs / (tag + '.' + now().strftime('%Y%m%d-%H%M%S') + '-initial'))
    tmp = directory(ROOT / 'outputs/tmp/smoke' / tag, 'Run-local disposable temporary files.')
    command = ['envs/balrog-games/bin/python', '-B', '-u', 'scripts/reproduction/check_reproduction_decode.py', '--run-dir', str(out)]
    run = {'run_tag': tag, 'run_type': 'smoke', 'created_at': now().isoformat(),
           'purpose': 'Verify exact greedy AR/EAGLE-3/DFlash outputs and token traces on the selected new-server GPU',
           'command': command, 'gpu_uuid': gpu['uuid'], 'gpu': gpu,
           'workers': build_matrix(workers, prefix),
           'budget': {'total_seconds': budget_seconds, 'worker_seconds': min(900, budget_seconds),
                      'gpu_wait_seconds': min(600, budget_seconds), 'automatic_retries': 0,
                      'requests_per_method': 3, 'max_new_tokens': 32},
           'temporary_directory': str(tmp), 'launcher_log': prefix + '.launcher.log',
           'wait_log': prefix + '.wait.log', 'status_file': prefix + '.status',
           'tmux_session': 'decode-' + tag,
           'acceptance': 'All 9 responses valid, all workers exit 0, all 6 AR/SD comparisons exactly match',
           **evidence(ROOT)}
    write_json(out / 'run.json', run, exclusive=True)
    with (out / 'requests.jsonl').open('x') as handle:
        for request in build_requests(ROOT):
            handle.write(json.dumps(request) + '\n')
    launcher = ('#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT))
                + '\nexport OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0'
                + ' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
                + 'exec bash scripts/launch_job.sh ' + shlex.join([tag, run['status_file'], *command])
                + ' > ' + shlex.quote(run['launcher_log']) + ' 2>&1\n')
    (out / 'launch.sh').write_text(launcher)
    write_json(out / 'seal.json', {name: sha256(out / name) for name in
               ('run.json', 'requests.jsonl', 'launch.sh')}, exclusive=True)
    write_json(out / 'summary.json', {'run_tag': tag, 'run_type': 'smoke', 'state': 'prepared',
                                    'exit_code': None, 'check_passed': False}, exclusive=True)
    index = ROOT / 'outputs/README.md'
    with index.open('a') as handle:
        handle.write(f'\n- smoke / {tag}: [run]({out.relative_to(ROOT / "outputs")}/run.json), '
                     f'[summary]({out.relative_to(ROOT / "outputs")}/summary.json); log/status paths in run.json.\n')
    return out, run


def execute(out):
    from scripts.decode.run_decode_matrix import main as run_matrix
    out = out.resolve()
    run = json.loads((out / 'run.json').read_text())
    with (out / 'started.json').open('x') as handle:
        json.dump({'started_at': now().isoformat(), 'pid': os.getpid()}, handle)
    code = 1
    try:
        for name, digest in json.loads((out / 'seal.json').read_text()).items():
            if sha256(out / name) != digest:
                raise ValueError('Prepared GPU input changed: ' + name)
        _, _, workers = load_protocol(ROOT)
        requests = [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()]
        validate_plan(run, requests, workers, ROOT)
        current = evidence(ROOT)
        if not current.get('worker_environment'):
            raise ValueError('Gemma worker environment must be installed before preparing a GPU check')
        for key in ('source_hashes', 'protocol_hashes', 'controller_environment', 'worker_environment'):
            if run[key] != current[key]:
                raise ValueError('GPU check inputs changed: ' + key)
        subprocess.run([sys.executable, str(ROOT / 'scripts/reproduction/bootstrap_reproduction.py'),
                        'verify', '--report', str(out / 'resource-verification.json')], check=True, cwd=ROOT)
        verified = json.loads((out / 'resource-verification.json').read_text())
        if verified.get('model_verification') != 'passed':
            raise ValueError('Full model hash verification is required')
        # The existing matrix runner creates summary.json exclusively.
        (out / 'summary.json').rename(out / 'prepared-summary.json')
        directory(out / 'results', 'Full synthetic request/response/cycle JSONL by method.')
        code = run_matrix(out)
        summary = receipt(json.loads((out / 'summary.json').read_text()), current,
                          run['gpu_uuid'], sha256(ROOT / 'models/manifest.json'))
        summary['resource_verification'] = str(out / 'resource-verification.json')
        summary['models_full_sha256_verified'] = True
        if not summary['check_passed']:
            code = 1
        summary['exit_code'] = code
        write_json(out / 'summary.json', summary)
    except BaseException as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        write_json(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': 'smoke',
            'check_passed': False, 'exit_code': code, 'finished_at': now().isoformat(),
            'error': str(exc), 'log': run['launcher_log'], 'state_file': run['status_file']})
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--gpu', help='Physical GPU index or UUID to prepare a check for')
    modes.add_argument('--run-dir', type=Path, help='Execute one prepared check (normally through launch.sh)')
    parser.add_argument('--budget-seconds', type=float, default=3600)
    parser.add_argument('--launch', action='store_true', help='Launch the prepared bounded GPU check in tmux')
    args = parser.parse_args()
    if args.run_dir:
        if args.launch:
            parser.error('--launch is only valid with --gpu')
        return execute(args.run_dir)
    out, run = prepare(args.gpu, args.budget_seconds)
    if args.launch:
        # This check has its own schema; keep formal launch validation separate.
        subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                        'bash', str(out / 'launch.sh')], check=True)
        import time
        for _ in range(20):
            if ((out / 'started.json').exists() and Path(run['launcher_log']).exists()
                    and Path(run['launcher_log']).stat().st_size):
                started = json.loads((out / 'started.json').read_text())
                os.kill(started['pid'], 0)
                subprocess.run(['tmux', 'has-session', '-t', run['tmux_session']], check=True)
                break
            time.sleep(0.1)
        else:
            raise RuntimeError('tmux accepted launch but no effective launcher log appeared; inspect session')
        if Path(run['status_file']).exists():
            raise RuntimeError('Check already exited; inspect status and summary before continuing')
    print(json.dumps({'run_dir': str(out), 'summary': str(out / 'summary.json'),
                      'tmux_session': run['tmux_session'], 'launcher_log': run['launcher_log'],
                      'status_file': run['status_file'], 'launched': args.launch}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
