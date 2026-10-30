#!/usr/bin/env python3
"""Four-pair balanced AR/HiViS/ViSkip history replay with resumable worker retries."""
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
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.check_msd_backend import file_identity, reuse_resource_identity
from scripts.multimodal_transfer.check_hivis_backend import verify_sources
from scripts.multimodal_transfer.stage2_history import METHODS, CONDITIONS, measurement, compare_measurements, metric_matrix
from sdbench.client import StreamWorkerClient, WorkerResponseError, WorkerExitedError

AUDIT = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e'
VISION = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-193242-hivis-vision-oom-recovery-4da8a3'
CAPACITY = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866'
STATIC = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047'
SCREEN = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a'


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


def lane(path, index):
    install_signals()
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    manifest = json.loads(Path(run['manifest']).read_text())
    tasks = manifest['tasks'][index::4]
    pair, order = run['gpu_pairs'][index], run['method_orders'][index]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    worker, label, attempt, current_method = None, None, -1, None
    code, error, completed, comparisons, source_mismatches = 1, None, 0, 0, 0
    measured = {}
    retry_requests = set()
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
        worker = StreamWorkerClient(python='envs/qwen-msd/bin/python', config=out / 'workers' / (current_method + '.json'),
            gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT,
            request_timeout=None if run['run_type'] == 'formal' else 1800, shutdown_timeout=60,
            log_path=prefix + '.' + label + '.worker.log', output_path=out / 'results' / (label + '.jsonl'))
        worker.__enter__()
        for request in run['warmups']:
            worker.send(request)
    def infer(request):
        nonlocal worker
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
        if any(int(n) > 500 for n in usage.splitlines()):
            raise RuntimeError('Reserved GPU pair occupied')
        with (out / 'results' / f'group{index}-measurements.jsonl').open('x') as metrics_file, \
             (out / 'results' / f'group{index}-comparisons.jsonl').open('x') as comparison_file:
            for current_method in order:
                attempt = -1
                open_worker()
                for task in tasks:
                    with Path(task['task_file']).open() as stream:
                        for line in stream:
                            item = json.loads(line)
                            kinds = CONDITIONS if (task['rank'] + item['conditions']['full_history']['turn_id'] + index) % 2 == 0 else tuple(reversed(CONDITIONS))
                            for condition in kinds:
                                request = item['conditions'][condition]
                                progress(stage='generating', method=current_method, task_id=task['task_id'],
                                         condition=condition, turn=request['turn_id'], worker=label)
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
                                progress(stage='measured', method=current_method, task_id=task['task_id'],
                                         condition=condition, turn=request['turn_id'], worker=label)
                    print(json.dumps(dict(lane=index, method=current_method, task_id=task['task_id'],
                        measured_responses=completed, comparisons=comparisons)), flush=True)
                close_worker(True)
        expected = sum(t['turns'] for t in tasks) * 6
        if completed != expected:
            raise ValueError('Lane measured workload differs from plan')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if worker is not None:
            close_worker(False)
        write(out / 'results' / f'group{index}-exit.json', dict(exit_code=code, error=error, finished_at=now(),
            completed_responses=completed, comparisons=comparisons, source_output_mismatches=source_mismatches), exclusive=True)
    if code:
        raise SystemExit(code)


def finalize(out, run, manifest):
    rows = [json.loads(line) for p in sorted((out / 'results').glob('group?-measurements.jsonl')) for line in p.open()]
    checks = [json.loads(line) for p in sorted((out / 'results').glob('group?-comparisons.jsonl')) for line in p.open()]
    expected = manifest['measured_responses_three_methods']
    if len(rows) != expected or len({(r['method'], r['request_id']) for r in rows}) != expected:
        raise ValueError('Missing or duplicated measurements')
    if len(checks) != manifest['source_turns'] * 4 or not all(c['matched'] for c in checks):
        raise ValueError('Incomplete paired output agreement')
    metrics = metric_matrix(rows)
    per_task = {t['task_id']: metric_matrix([r for r in rows if r['task_id'] == t['task_id']]) for t in manifest['tasks']}
    write(out / 'results/task-metrics.json', per_task, exclusive=True)
    cohorts = {name: metric_matrix([r for r in rows if r['source_success'] == flag])
               for name, flag in [('source_success', True), ('source_failure', False)]}
    source_agreement = {}
    for method in METHODS:
        full = [r for r in rows if r['method'] == method and r['condition'] == 'full_history']
        matched_tasks = [t['task_id'] for t in manifest['tasks'] if all(r['source_output_exact'] for r in full if r['task_id'] == t['task_id'])]
        source_agreement[method] = dict(responses=len(full), exact_source_responses=sum(r['source_output_exact'] for r in full),
            exact_source_tasks=len(matched_tasks), exact_task_ids=matched_tasks,
            reproduced_successful_source_tasks=sum(t['source_success'] and t['task_id'] in matched_tasks for t in manifest['tasks']))
    static = json.loads((Path(run['static_reference']) / 'summary.json').read_text())
    transfer = {}
    for method in METHODS[1:]:
        static_speedup = static['metrics'][method]['model_speedup_vs_ar']
        full = metrics['full_history'][method]['model_speedup_vs_ar']
        ablated = metrics['no_history'][method]['model_speedup_vs_ar']
        transfer[method] = dict(static_model_speedup=static_speedup, full_history_model_speedup=full,
            no_history_model_speedup=ablated, full_vs_static_relative_change_percent=100 * (full / static_speedup - 1),
            full_vs_no_history_relative_change_percent=100 * (full / ablated - 1))
    write(out / 'results/comparison.json', dict(metrics=metrics, source_outcome_cohorts=cohorts,
        source_trajectory_agreement=source_agreement, transfer=transfer,
        output_comparisons=len(checks), source_successes=manifest['source_successes'], source_tasks=manifest['task_count'],
        interpretation='Frozen-input replay; source task success labels are original HiViS closed-loop outcomes. No-history is an information ablation, not an independent live task success evaluation.'), exclusive=True)
    return dict(completed_responses=len(rows), completed_tasks=manifest['task_count'], metrics=metrics,
        output_comparisons=len(checks), source_trajectory_agreement=source_agreement, transfer=transfer)


def execute(out):
    install_signals()
    run = json.loads((out / 'run.json').read_text())
    children, code, error, result = [], 1, None, {}
    try:
        for prerequisite in run['prerequisites']:
            p = Path(prerequisite)
            s = json.loads((p / 'summary.json').read_text())
            r = json.loads((p / 'run.json').read_text())
            if s.get('exit_code') != 0 or not s.get('check_passed') or 'exit_code=0' not in Path(r['logs']['status']).read_text():
                raise ValueError('Replay prerequisite incomplete: ' + str(p))
        verify_sources(run)
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen replay input changed: ' + path)
        receipt = run['reuse_resource_check']
        if digest(receipt['receipt']) != receipt['receipt_sha256']:
            raise ValueError('Resource receipt changed')
        for path, identity in receipt['files'].items():
            if file_identity(Path(path)) != identity:
                raise ValueError('Model identity changed')
        manifest = json.loads(Path(run['manifest']).read_text())
        context = multiprocessing.get_context('spawn')
        for index in range(4):
            process = context.Process(target=lane, args=(str(out), index), name=f'history-replay-{index}')
            process.start()
            children.append(process)
        while any(c.is_alive() for c in children):
            if any(c.exitcode not in (None, 0) for c in children):
                raise RuntimeError('Replay lane failed; stop other lanes and preserve partial measurements')
            snapshots = {}
            for index in range(4):
                p = out / 'results' / f'group{index}-live.json'
                if p.exists():
                    snapshots[str(index)] = json.loads(p.read_text())
            write(out / 'live.json', dict(at=now(), stage='measuring', lanes=snapshots,
                measured_responses=sum(s['completed_responses'] for s in snapshots.values()),
                expected_responses=manifest['measured_responses_three_methods'], tasks=manifest['task_count']))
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
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
            check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
            lane_exit_codes=[c.exitcode for c in children], **result,
            raw_results=str(out / 'results'), manifest=run['manifest'],
            measurement='Fresh full computation on the same physical pair for every method/input. Two development warmups per worker excluded. Model load, comparison and artifact I/O outside model timers. No formal time limit.',
            limitations='Fixed Gemma-success cohort including Qwen failures; frozen history replay rather than independent live rollouts. Four concurrent pairs and rotated method order; static reference used three pairs. No-history changes information and may change answers or output length.'))
    return code


def prepare(run_type, data_run, cpu_check, runner_check=None):
    dataset_summary = json.loads((data_run / 'summary.json').read_text())
    if dataset_summary.get('exit_code') != 0 or not dataset_summary.get('check_passed'):
        raise ValueError('Dataset preparation not passed')
    manifest_path = Path(dataset_summary['manifest'])
    manifest = json.loads(manifest_path.read_text())
    if manifest['development'] != (run_type == 'smoke'):
        raise ValueError('Development and formal data must remain separate')
    if run_type == 'formal' and runner_check is None:
        raise ValueError('Formal run requires the same runner GPU smoke')
    source = json.loads((AUDIT / 'run.json').read_text())
    screen = json.loads((SCREEN / 'run.json').read_text())
    out, run = archive(run_type, 'balrog-hivis-history-' + str(manifest['task_count']), 'eval')
    for name in ('workers', 'results'):
        directory(out / name, '# ' + name + '\n\nMethod settings or measured worker traces, compact per-response metrics, exact comparisons and exits. Failed attempts/warmups stay in raw traces and are excluded from measurements.')
    configs = {}
    for method in METHODS:
        config = deepcopy(source['workers']['custom_ar' if method == 'ar' else method])
        configs[method] = config
        write(out / 'workers' / (method + '.json'), config, exclusive=True)
    warmups = []
    from scripts.multimodal_transfer.prepare_stage2_history import DEV
    for index, path in enumerate(sorted((DEV / 'episodes').glob('*/requests.jsonl'))[:2]):
        request = json.loads(path.read_text().splitlines()[0])
        request['request_id'] = 'history-runner-development-warmup-' + str(index)
        request['generation']['max_new_tokens'] = 64
        warmups.append(request)
    paths = [Path(__file__), ROOT / 'scripts/multimodal_transfer/stage2_history.py', *(ROOT / 'sdbench').rglob('*.py'),
             ROOT / 'repro/patches/HiViS.patch', ROOT / 'repro/patches/MMSpec.patch']
    write(out / 'retries.json', dict(attempts=[]), exclusive=True)
    prerequisites = [str(data_run), str(cpu_check), str(AUDIT), str(VISION), str(CAPACITY)]
    if runner_check:
        prerequisites.append(str(runner_check))
    run.update(purpose='Paired AR/HiViS/HiViS+ViSkip full-history replay and no-history ablation on ' + str(manifest['task_count']) + ' fixed BALROG tasks',
        question='Does multimodal SD speedup transfer from static ScienceQA to Agent prefixes, and what changes when preceding history is removed?',
        manifest=str(manifest_path), prerequisites=prerequisites, static_reference=str(STATIC),
        source_outcomes=dict(successes=manifest['source_successes'], total=manifest['task_count'], selection=manifest['selection']),
        models=source['models'], workers=configs, gpu_pairs=screen['gpu_pairs'], warmups=warmups,
        method_orders=[list(METHODS[i % 3:] + METHODS[:i % 3]) for i in range(4)],
        schedule='Task rank modulo4 fixes its GPU pair; persistent model per method/pair, method orders rotated by pair; full/no-history alternates by task rank+turn+pair. Single measured pass.',
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        input_hashes={str(manifest_path): digest(manifest_path), **manifest['input_hashes'], **manifest['image_hashes'],
            **{str(p): digest(p) for p in (out / 'workers').glob('*.json')}},
        reuse_resource_check=reuse_resource_identity(AUDIT, source['models']),
        budget=dict(gpu_count=8, workers=4, tasks=manifest['task_count'], measured_responses=manifest['measured_responses_three_methods'],
            max_new_tokens=8192, max_context_tokens=65535, max_source_turns=64, warmups_per_worker=2,
            wall_clock_limit=None, request_timeout=None if run_type == 'formal' else 1800,
            maximum_worker_restarts=3 if run_type == 'formal' else 0, retries_per_failed_request=1,
            no_history_policy='All source turns; all outcomes retained, no successful-answer or length filtering'),
        acceptance='All frozen cells measured once with successful worker/lane exits, exact method-paired token/stopping/input agreement; source trajectory agreement reported separately. Format/length/task failures remain in metrics.')
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute'])
    p.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    for key in ('run-dir', 'data-run', 'cpu-check', 'runner-check'):
        p.add_argument('--' + key, type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.run_type, a.data_run.absolute(), a.cpu_check.absolute(), a.runner_check.absolute() if a.runner_check else None)
                     if a.action == 'prepare' else execute(a.run_dir))
