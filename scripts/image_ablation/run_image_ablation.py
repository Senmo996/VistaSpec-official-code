#!/usr/bin/env python3
"""Paired AR/EAGLE-3/DFlash replay of the same BALROG requests with and without images.

prepare --run-type smoke  --data-run DEV_DATA
prepare --run-type formal --data-run FIXED100_DATA --runner-check PASSED_SMOKE
execute --run-dir DIR     (called by the launcher)
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import multiprocessing
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.image_ablation.ablation_runs import archive, seal, launch
from scripts.image_ablation.image_ablation import (CONDITIONS, METHODS, REPETITION_STOP, measurement,
                                                   compare_measurements, metric_matrix, paired_bootstrap,
                                                   with_stop_rule)
from scripts.multimodal_transfer.check_msd_backend import file_identity
from sdbench.client import StreamWorkerClient, WorkerResponseError, WorkerExitedError

SOURCE_RUN = ROOT / 'outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3'
MODEL_DIRS = ('models/gemma-4-12B-it', 'models/eagle3_gemma4_12b_ttt7', 'models/dflash_gemma4_12b_block7')
LANES = 4


def interrupt(signum, frame):
    raise KeyboardInterrupt('Interrupted by signal ' + str(signum))


def install_signals():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)


@contextmanager
def retry_lock(out):
    with (out / 'retry.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        value = json.loads((out / 'retries.json').read_text())
        yield value
        write(out / 'retries.json', value)


def model_identities():
    return {str(p.relative_to(ROOT)): file_identity(p)
            for d in MODEL_DIRS for p in sorted((ROOT / d).rglob('*')) if p.is_file() and '.cache' not in p.parts}


def condition_order(task, turn, lane):
    return CONDITIONS if (task['rank'] + turn + lane) % 2 == 0 else tuple(reversed(CONDITIONS))


def lane(path, index):
    install_signals()
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    manifest = json.loads(Path(run['manifest']).read_text())
    tasks = manifest['tasks'][index::LANES]
    pair, order = run['gpu_pairs'][index], run['method_orders'][index]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    worker, label, attempt, current_method = None, None, -1, None
    code, error, completed, comparisons, source_mismatches = 1, None, 0, 0, 0
    measured, retry_requests = {}, set()

    def progress(**values):
        write(out / 'results' / f'group{index}-live.json', dict(at=now(), lane=index,
              completed_responses=completed, comparisons=comparisons, **values))

    def close_worker(graceful):
        nonlocal worker
        if worker is None:
            return
        exit_code = worker.close(graceful=graceful)
        write(out / 'results' / (label + '-exit.json'), dict(finished_at=now(), exit_code=exit_code,
            method=current_method, attempt=attempt, deliberate_abort=not graceful), exclusive=True)
        worker = None
        if graceful and exit_code != 0:
            raise RuntimeError('Measurement worker exited nonzero: ' + label)

    def open_worker():
        nonlocal worker, label, attempt
        attempt += 1
        label = f'group{index}-{current_method}-attempt{attempt}'
        progress(stage='loading_and_warmup', method=current_method, worker=label)
        worker = StreamWorkerClient(python='envs/gemma/bin/python', config=out / 'workers' / (current_method + '.json'),
            gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT,
            request_timeout=None if run['run_type'] == 'formal' else run['budget']['request_timeout'],
            shutdown_timeout=60, log_path=prefix + '.' + label + '.worker.log',
            output_path=out / 'results' / (label + '.jsonl'))
        worker.__enter__()
        for number, request in enumerate(run['warmups']):
            warm = deepcopy(request)
            warm['request_id'] = f'{run["run_tag"]}:{label}:warmup{number}'
            worker.send(warm)

    def infer(request):
        while True:
            try:
                return worker.send(request)
            except (WorkerResponseError, WorkerExitedError) as exc:
                retryable = isinstance(exc, WorkerExitedError) or 'out of memory' in str(exc).lower()
                if not retryable or run['run_type'] != 'formal' or request['request_id'] in retry_requests:
                    raise
                with retry_lock(out) as state:
                    if len(state['attempts']) >= run['budget']['maximum_worker_restarts']:
                        raise RuntimeError('Worker restart budget exhausted') from exc
                    state['attempts'].append(dict(at=now(), lane=index, method=current_method,
                        request_id=request['request_id'], worker=label, error=str(exc)))
                retry_requests.add(request['request_id'])
                close_worker(False)
                open_worker()

    try:
        usage = subprocess.check_output(['nvidia-smi', '-i', ','.join(pair), '--query-gpu=memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
        if any(int(n) > 500 for n in usage.split()):
            raise RuntimeError('Reserved GPU pair occupied: ' + usage.strip())
        with (out / 'results' / f'group{index}-measurements.jsonl').open('x') as metrics_file, \
             (out / 'results' / f'group{index}-comparisons.jsonl').open('x') as comparison_file:
            for current_method in order:
                attempt = -1
                open_worker()
                for task in tasks:
                    with Path(task['task_file']).open() as stream:
                        for line in stream:
                            item = with_stop_rule(json.loads(line), run.get('repetition_stop'))
                            for condition in condition_order(task, item['turn'], index):
                                request = item['conditions'][condition]
                                progress(stage='generating', method=current_method, task_id=task['task_id'],
                                         condition=condition, turn=item['turn'], worker=label)
                                record = infer(request)
                                row = measurement(record, item, condition, current_method, task, index, label)
                                metrics_file.write(json.dumps(row) + '\n')
                                metrics_file.flush()
                                completed += 1
                                source_mismatches += row['source_output_exact'] is False
                                key = request['request_id']
                                if key in measured:
                                    check = compare_measurements(measured[key], row)
                                    comparison_file.write(json.dumps(check) + '\n')
                                    comparison_file.flush()
                                    comparisons += 1
                                    if not check['matched']:
                                        raise ValueError('Paired methods differ on frozen request: ' + key)
                                else:
                                    measured[key] = row
                    print(json.dumps(dict(lane=index, method=current_method, task_id=task['task_id'],
                        measured_responses=completed, comparisons=comparisons)), flush=True)
                close_worker(True)
        if completed != sum(t['turns'] for t in tasks) * len(CONDITIONS) * len(METHODS):
            raise ValueError('Lane measured workload differs from plan')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if worker is not None:
            close_worker(False)
        write(out / 'results' / f'group{index}-exit.json', dict(exit_code=code, error=error, finished_at=now(),
            completed_responses=completed, comparisons=comparisons, source_output_mismatches=source_mismatches),
            exclusive=True)
    if code:
        raise SystemExit(code)


def finalize(out, run, manifest):
    rows = [json.loads(line) for p in sorted((out / 'results').glob('group?-measurements.jsonl')) for line in p.open()]
    checks = [json.loads(line) for p in sorted((out / 'results').glob('group?-comparisons.jsonl')) for line in p.open()]
    expected = manifest['measured_responses']
    if len(rows) != expected or len({(r['method'], r['request_id']) for r in rows}) != expected:
        raise ValueError('Missing or duplicated measurements')
    if len(checks) != manifest['source_turns'] * len(CONDITIONS) * (len(METHODS) - 1) or not all(c['matched'] for c in checks):
        raise ValueError('Incomplete paired output agreement')
    metrics = metric_matrix(rows)
    games = sorted({t['game'] for t in manifest['tasks']})
    by_game = {g: metric_matrix([r for r in rows if r['game'] == g]) for g in games}
    per_task = {t['task_id']: metric_matrix([r for r in rows if r['task_id'] == t['task_id']]) for t in manifest['tasks']}
    write(out / 'results/task-metrics.json', per_task, exclusive=True)
    bootstrap = paired_bootstrap(rows, {t['task_id']: t['game'] for t in manifest['tasks']},
                                 replicates=run['statistics']['replicates'], seed=run['statistics']['seed'])
    with_image = [r for r in rows if r['condition'] == 'with_image']
    reproduction = {m: dict(responses=sum(r['method'] == m for r in with_image),
                            exact_source_responses=sum(r['method'] == m and r['source_output_exact'] for r in with_image))
                    for m in METHODS}
    lengths = {c: dict(mean_input_tokens=sum(r['input_tokens'] for r in rows if r['condition'] == c and r['method'] == 'ar')
                       / manifest['source_turns'],
                       mean_output_tokens=sum(r['output_tokens'] for r in rows if r['condition'] == c and r['method'] == 'ar')
                       / manifest['source_turns'],
                       protocol_valid_fraction=sum(r['protocol_valid'] for r in rows if r['condition'] == c and r['method'] == 'ar')
                       / manifest['source_turns'],
                       ar_stop_reasons=dict(Counter(r['stop_reason'] for r in rows
                                                    if r['condition'] == c and r['method'] == 'ar')))
               for c in CONDITIONS}
    comparison = dict(metrics=metrics, by_game=by_game, paired_bootstrap=bootstrap, source_reproduction=reproduction,
        workload=lengths, output_comparisons=len(checks),
        primary_metrics=run['statistics']['primary'], decision_rule=run['statistics']['decision_rule'],
        interpretation='Frozen-input replay of with-image source histories. text_only removes every image and keeps all '
                       'text; it is an information ablation, not a live text-only Agent evaluation. Shorter text-only inputs '
                       'mechanically raise total-model speedup because prefill is barely accelerated.')
    write(out / 'results/comparison.json', comparison, exclusive=True)
    return dict(completed_responses=len(rows), completed_tasks=manifest['task_count'], output_comparisons=len(checks),
                source_reproduction=reproduction, workload=lengths,
                text_vs_image=metrics['text_vs_image'], paired_bootstrap=bootstrap['methods'])


def execute(out):
    install_signals()
    run = json.loads((out / 'run.json').read_text())
    children, code, error, result = [], 1, None, {}
    try:
        for prerequisite in run['prerequisites']:
            s = json.loads((Path(prerequisite) / 'summary.json').read_text())
            if s.get('exit_code') != 0 or not s.get('check_passed'):
                raise ValueError('Prerequisite incomplete: ' + prerequisite)
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Runner source changed after preparation: ' + name)
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen input changed: ' + path)
        if model_identities() != run['model_identities']:
            raise ValueError('Model files changed after preparation')
        manifest = json.loads(Path(run['manifest']).read_text())
        context = multiprocessing.get_context('spawn')
        for index in range(LANES):
            process = context.Process(target=lane, args=(str(out), index), name=f'image-ablation-{index}')
            process.start()
            children.append(process)
        while any(c.is_alive() for c in children):
            if any(c.exitcode not in (None, 0) for c in children):
                raise RuntimeError('Replay lane failed; stop other lanes and preserve partial measurements')
            snapshots = {}
            for index in range(LANES):
                p = out / 'results' / f'group{index}-live.json'
                if p.exists():
                    snapshots[str(index)] = json.loads(p.read_text())
            write(out / 'live.json', dict(at=now(), stage='measuring', lanes=snapshots,
                measured_responses=sum(s['completed_responses'] for s in snapshots.values()),
                expected_responses=manifest['measured_responses'], tasks=manifest['task_count']))
            for child in children:
                child.join(timeout=.25)
            time.sleep(5)
        for child in children:
            child.join()
        if any(c.exitcode != 0 for c in children):
            raise RuntimeError('Replay lane exited nonzero')
        result = finalize(out, run, manifest)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join(timeout=90)
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'],
            state='completed' if code == 0 else 'failed', check_passed=code == 0, exit_code=code,
            finished_at=now(), logs=run['logs'], error=error, lane_exit_codes=[c.exitcode for c in children],
            **result, raw_results=str(out / 'results'), manifest=run['manifest'],
            measurement='Fresh full prefill and decode for every method/condition on the task\'s fixed GPU pair. '
                        'One short warmup per worker excluded. Model time = prefill + decode; loading, comparison and I/O excluded.',
            limitations='Fixed success cohort of experiment one; frozen with-image source histories; text_only is an '
                        'information ablation. Four concurrent pairs, rotated method order, single measured pass.'))
    return code


def prepare(run_type, data_run, runner_check=None):
    data = json.loads((data_run / 'summary.json').read_text())
    if data.get('exit_code') != 0 or not data.get('check_passed'):
        raise ValueError('Data preparation not passed')
    manifest_path = Path(data['manifest'])
    manifest = json.loads(manifest_path.read_text())
    if manifest['development'] != (run_type == 'smoke'):
        raise ValueError('Smoke uses development data and formal uses the fixed 100 tasks')
    if run_type == 'formal':
        if runner_check is None:
            raise ValueError('Formal run requires a passed runner smoke')
        check = json.loads((runner_check / 'run.json').read_text())
        if check['run_type'] != 'smoke' or 'image-ablation' not in runner_check.name:
            raise ValueError('Runner check must be an image-ablation smoke')
    source = json.loads((SOURCE_RUN / 'run.json').read_text())
    workers = {m: deepcopy(source['workers'][m]) for m in METHODS}
    for config in workers.values():
        if config['dtype'] != 'float32' or config['target_split_layer'] != 16 or config['backend'] != 'gemma':
            raise ValueError('Worker configuration differs from experiment one')
    out, run = archive(run_type, 'image-ablation-' + ('development' if run_type == 'smoke' else 'fixed100'), 'eval')
    for name in ('workers', 'results'):
        directory(out / name, '# ' + name + '\n\nWorker settings copied from experiment one, or raw worker traces, '
                  'compact per-response measurements, exact method comparisons and exits. Warmups stay in raw traces only.')
    for method, config in workers.items():
        write(out / 'workers' / (method + '.json'), config, exclusive=True)
    warmup = json.loads((SOURCE_RUN / 'balrog-warmup.json').read_text())
    paths = [Path(__file__), ROOT / 'scripts/image_ablation/image_ablation.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    write(out / 'retries.json', dict(attempts=[]), exclusive=True)
    prerequisites = [str(data_run)] + ([str(runner_check)] if runner_check else [])
    run.update(
        purpose=f'Paired AR/EAGLE-3/DFlash replay of {manifest["source_turns"]} BALROG turns with and without images '
                f'({manifest["task_count"]} {"development" if run_type == "smoke" else "fixed"} tasks)',
        question='On identical BALROG text and histories, does removing images change SD decode speedup or accepted length?',
        protocol='docs/research/balrog-image-ablation.md', manifest=str(manifest_path), prerequisites=prerequisites,
        source_run=str(SOURCE_RUN), workers=workers, warmups=[warmup], repetition_stop=REPETITION_STOP,
        repetition_stop_policy='Both conditions and all methods stop at the first token where the output ends with '
                               '>= 8 exact copies of a <= 256-token segment spanning >= 256 tokens (stop_reason '
                               'repetition); EOS has priority. Thresholds fixed before formal data; see protocol.',
        gpu_pairs=[[d['uuid'] for d in group] for group in source['groups']],
        method_orders=[list(METHODS[i % 3:] + METHODS[:i % 3]) for i in range(LANES)],
        schedule='Task rank modulo 4 fixes its GPU pair; one persistent worker per method and pair; method order rotated '
                 'by pair; with_image/text_only order alternates by task rank + turn + pair. Single measured pass.',
        statistics=dict(replicates=10000, seed=20261030,
            primary=['decode_speedup_ratio (text_only/with_image) per SD method',
                     'accepted_length_ratio (text_only/with_image) per SD method'],
            decision_rule='Task-paired bootstrap stratified by game; 95% CI above 1: text_only better; below 1: '
                          'with_image better; otherwise no resolved difference. Both SD methods reported.'),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        input_hashes={str(manifest_path): digest(manifest_path), **manifest['input_hashes'], **manifest['image_hashes'],
                      str(SOURCE_RUN / 'balrog-warmup.json'): digest(SOURCE_RUN / 'balrog-warmup.json'),
                      **{str(p): digest(p) for p in sorted((out / 'workers').glob('*.json'))}},
        model_identities=model_identities(),
        model_verification='File identities must stay unchanged from preparation; SHA verification from the experiment-one '
                           'resource checks is reused, as in that experiment.',
        budget=dict(gpu_count=8, lanes=LANES, tasks=manifest['task_count'], source_turns=manifest['source_turns'],
            measured_responses=manifest['measured_responses'], warmups_per_worker=1, max_new_tokens=8192,
            max_context_tokens=65536, wall_clock_limit=None, repetition_stop=REPETITION_STOP,
            request_timeout=None if run_type == 'formal' else 1800,
            maximum_worker_restarts=3 if run_type == 'formal' else 0, retries_per_failed_request=1 if run_type == 'formal' else 0),
        acceptance='All cells measured once with successful worker and lane exits; exact token/stop/input agreement across '
                   'methods within each condition; with_image source reproduction reported separately; all outputs retained.')
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    for key in ('run-dir', 'data-run', 'runner-check'):
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.data_run.absolute(),
                                 args.runner_check.absolute() if args.runner_check else None))
    raise SystemExit(execute(args.run_dir))
