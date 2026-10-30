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
import math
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
from scripts.image_ablation.image_ablation import (CONDITIONS, METHODS, REPETITION_STOP, analysis_turns,
                                                   compare_measurements, measurement, metric_matrix,
                                                   paired_bootstrap, with_stop_rule)
from scripts.multimodal_transfer.check_msd_backend import file_identity
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

SOURCE_RUN = ROOT / 'outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3'
MODEL_DIRS = ('models/gemma-4-12B-it', 'models/eagle3_gemma4_12b_ttt7', 'models/dflash_gemma4_12b_block7')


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


class MethodUnavailable(RuntimeError):
    """No usable worker for the current method on this lane within its restart budget."""


def lane(path, index):
    """Measure one GPU pair's tasks. A failed request is recorded and skipped, never fatal for the lane.

    Each request gets at most one retry on a fresh worker after a crash, timeout or OOM. Restarts come
    from this lane's budget; once it is exhausted, the method's remaining cells on this lane are recorded
    as skipped and the next method starts. Method disagreements are recorded, not raised.
    """
    install_signals()
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    manifest = json.loads(Path(run['manifest']).read_text())
    tasks = manifest['tasks'][index::len(run['gpu_pairs'])]
    pair, order = run['gpu_pairs'][index], run['method_orders'][index]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    budget = run['budget']
    worker, label, attempt, current_method = None, None, -1, None
    code, error, counts, measured, files = 1, None, Counter(), {}, {}

    def progress(**values):
        write(out / 'results' / f'group{index}-live.json', dict(at=now(), lane=index,
              completed_responses=counts['completed'], failed_cells=counts['failed'],
              skipped_cells=counts['skipped'], comparisons=counts['comparisons'],
              method_mismatches=counts['mismatches'], worker_restarts=counts['restarts'], **values))

    def close_worker(graceful):
        nonlocal worker
        if worker is None:
            return
        exit_code = worker.close(graceful=graceful)
        write(out / 'results' / (label + '-exit.json'), dict(finished_at=now(), exit_code=exit_code,
            method=current_method, attempt=attempt, deliberate_abort=not graceful), exclusive=True)
        worker = None

    def start_worker():
        nonlocal worker, label, attempt
        attempt += 1
        label = f'group{index}-{current_method}-attempt{attempt}'
        progress(stage='loading_and_warmup', method=current_method, worker=label)
        worker = StreamWorkerClient(python='envs/gemma/bin/python', config=out / 'workers' / (current_method + '.json'),
            gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=budget['request_timeout'],
            shutdown_timeout=60, log_path=prefix + '.' + label + '.worker.log',
            output_path=out / 'results' / (label + '.jsonl'))
        try:
            worker.__enter__()
            for number, request in enumerate(run['warmups']):
                warm = deepcopy(request)
                warm['request_id'] = f'{run["run_tag"]}:{label}:warmup{number}'
                worker.send(warm)
        except BaseException:
            close_worker(False)
            raise

    def ensure_worker(request_id, reason, initial=False):
        """Return with a live worker; reopening after the method's first start consumes the lane budget."""
        while worker is None:
            if not initial:
                if counts['restarts'] >= budget['maximum_worker_restarts_per_lane']:
                    raise MethodUnavailable(f'{current_method} worker restart budget exhausted on lane {index}: {reason}')
                counts['restarts'] += 1
                with retry_lock(out) as state:
                    state['attempts'].append(dict(at=now(), lane=index, method=current_method,
                                                  request_id=request_id, previous_worker=label, error=reason))
            initial = False
            try:
                start_worker()
            except Exception as exc:
                traceback.print_exc()
                reason = f'worker start failed: {type(exc).__name__}: {exc}'

    def infer(request):
        """Worker record for one request, with at most one retry on a fresh worker."""
        retried, reason = False, None
        while True:
            ensure_worker(request['request_id'], reason)
            try:
                return worker.send(request)
            except WorkerResponseError as exc:
                if retried or 'out of memory' not in str(exc).lower():
                    raise
                reason = str(exc)
                close_worker(False)
            except WorkerError as exc:  # crash, timeout or protocol error: the client already stopped the worker
                reason = f'{type(exc).__name__}: {exc}'
                close_worker(False)
                if retried:
                    raise
            retried = True

    def record_failure(kind, task, item, condition, exc):
        request = item['conditions'][condition]
        files['failures'].write(json.dumps(dict(at=now(), lane=index, method=current_method, worker=label,
            kind=kind, task_id=task['task_id'], turn=item['turn'], source_request_id=item['source_request_id'],
            condition=condition, request_id=request['request_id'], error_type=type(exc).__name__,
            message=str(exc)[:4000])) + '\n')
        files['failures'].flush()
        counts['skipped' if kind == 'skipped' else 'failed'] += 1

    try:
        usage = subprocess.check_output(['nvidia-smi', '-i', ','.join(pair), '--query-gpu=memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
        if any(int(n) > 500 for n in usage.split()):
            raise RuntimeError('Reserved GPU pair occupied: ' + usage.strip())
        with (out / 'results' / f'group{index}-measurements.jsonl').open('x') as metrics_file, \
             (out / 'results' / f'group{index}-comparisons.jsonl').open('x') as comparison_file, \
             (out / 'results' / f'group{index}-failures.jsonl').open('x') as failures_file:
            files['failures'] = failures_file
            for current_method in order:
                attempt, unavailable = -1, None
                try:
                    ensure_worker(None, None, initial=True)
                except MethodUnavailable as exc:
                    unavailable = exc
                for task in tasks:
                    with Path(task['task_file']).open() as stream:
                        for line in stream:
                            item = with_stop_rule(json.loads(line), run.get('repetition_stop'))
                            for condition in condition_order(task, item['turn'], index):
                                if unavailable is not None:
                                    record_failure('skipped', task, item, condition, unavailable)
                                    continue
                                request = item['conditions'][condition]
                                progress(stage='generating', method=current_method, task_id=task['task_id'],
                                         condition=condition, turn=item['turn'], worker=label)
                                try:
                                    record = infer(request)
                                except MethodUnavailable as exc:
                                    unavailable = exc
                                    record_failure('skipped', task, item, condition, exc)
                                    continue
                                except Exception as exc:
                                    traceback.print_exc()
                                    record_failure('request', task, item, condition, exc)
                                    continue
                                try:
                                    row = measurement(record, item, condition, current_method, task, index, label)
                                except Exception as exc:
                                    traceback.print_exc()
                                    record_failure('measurement', task, item, condition, exc)
                                    continue
                                metrics_file.write(json.dumps(row) + '\n')
                                metrics_file.flush()
                                counts['completed'] += 1
                                counts['source_mismatches'] += row['source_output_exact'] is False
                                key = request['request_id']
                                if key in measured:
                                    check = compare_measurements(measured[key], row)
                                    comparison_file.write(json.dumps(check) + '\n')
                                    comparison_file.flush()
                                    counts['comparisons'] += 1
                                    counts['mismatches'] += not check['matched']
                                else:
                                    measured[key] = row
                    print(json.dumps(dict(lane=index, method=current_method, task_id=task['task_id'], **counts)),
                          flush=True)
                close_worker(True)
        planned = sum(t['turns'] for t in tasks) * len(CONDITIONS) * len(METHODS)
        if counts['completed'] + counts['failed'] + counts['skipped'] != planned:
            raise ValueError('Lane accounting differs from plan')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if worker is not None:
            close_worker(False)
        write(out / 'results' / f'group{index}-exit.json', dict(exit_code=code, error=error, finished_at=now(),
            completed_responses=counts['completed'], failed_cells=counts['failed'], skipped_cells=counts['skipped'],
            comparisons=counts['comparisons'], method_mismatches=counts['mismatches'],
            source_output_mismatches=counts['source_mismatches'], worker_restarts=counts['restarts']),
            exclusive=True)
    if code:
        raise SystemExit(code)


def finalize(out, run, manifest, lane_codes):
    """Results over turns with all six cells measured and methods in exact agreement; exclusions reported."""
    def read(pattern):
        return [json.loads(line) for p in sorted((out / 'results').glob(pattern)) for line in p.open()]
    rows, checks, failures = read('group?-measurements.jsonl'), read('group?-comparisons.jsonl'), read('group?-failures.jsonl')
    if len({(r['method'], r['request_id']) for r in rows}) != len(rows):
        raise ValueError('Duplicated measurements')
    planned_turns = [json.loads(line)['source_request_id'] for t in manifest['tasks'] for line in Path(t['task_file']).open()]
    kept, coverage = analysis_turns(rows, checks, planned_turns)
    allowed = math.floor(run['acceptance_thresholds']['max_excluded_turn_fraction'] * len(planned_turns))
    lanes_ok = all(c == 0 for c in lane_codes)
    coverage_ok = coverage['excluded_turns'] <= allowed
    state = 'completed' if lanes_ok and coverage_ok else 'completed_with_gaps' if lanes_ok else 'partial'
    counts = dict(planned_turns=coverage['planned_turns'], analysed_turns=coverage['analysed_turns'],
                  excluded_turns=coverage['excluded_turns'], allowed_excluded_turns=allowed,
                  incomplete_turns=len(coverage['incomplete_turns']),
                  method_mismatch_turns=len(coverage['method_mismatch_turns']),
                  failed_cells=dict(Counter(f['kind'] for f in failures)), lane_exit_codes=lane_codes)
    with_image = [r for r in rows if r['condition'] == 'with_image']
    reproduction = {m: dict(responses=sum(r['method'] == m for r in with_image),
                            exact_source_responses=sum(r['method'] == m and r['source_output_exact'] for r in with_image))
                    for m in METHODS}
    result = dict(state=state, check_passed=lanes_ok and coverage_ok, completed_responses=len(rows),
                  planned_responses=manifest['measured_responses'], coverage=counts,
                  output_comparisons=len(checks), source_reproduction=reproduction)
    comparison = dict(coverage=dict(coverage, **counts), failures=failures, source_reproduction=reproduction,
        output_comparisons=len(checks), primary_metrics=run['statistics']['primary'],
        decision_rule=run['statistics']['decision_rule'],
        exclusion_rule='A turn enters the analysis only if all six condition x method cells were measured and the '
                       'methods agree exactly in both conditions; otherwise the whole turn is excluded from both.',
        interpretation='Frozen-input replay of with-image source histories. text_only removes every image and keeps all '
                       'text; it is an information ablation, not a live text-only Agent evaluation. Shorter text-only inputs '
                       'mechanically raise total-model speedup because prefill is barely accelerated.')
    if kept:
        analysed = coverage['analysed_turns']
        task_games = {t['task_id']: t['game'] for t in manifest['tasks'] if any(r['task_id'] == t['task_id'] for r in kept)}
        metrics = metric_matrix(kept)
        by_game = {g: metric_matrix([r for r in kept if r['game'] == g]) for g in sorted(set(task_games.values()))}
        per_task = {t: metric_matrix([r for r in kept if r['task_id'] == t]) for t in task_games}
        write(out / 'results/task-metrics.json', per_task, exclusive=True)
        bootstrap = paired_bootstrap(kept, task_games, replicates=run['statistics']['replicates'],
                                     seed=run['statistics']['seed'])
        ar = {c: [r for r in kept if r['condition'] == c and r['method'] == 'ar'] for c in CONDITIONS}
        lengths = {c: dict(mean_input_tokens=sum(r['input_tokens'] for r in ar[c]) / analysed,
                           mean_output_tokens=sum(r['output_tokens'] for r in ar[c]) / analysed,
                           protocol_valid_fraction=sum(r['protocol_valid'] for r in ar[c]) / analysed,
                           ar_stop_reasons=dict(Counter(r['stop_reason'] for r in ar[c])))
                   for c in CONDITIONS}
        comparison.update(metrics=metrics, by_game=by_game, paired_bootstrap=bootstrap, workload=lengths)
        result.update(workload=lengths, text_vs_image=metrics['text_vs_image'], paired_bootstrap=bootstrap['methods'])
    write(out / 'results/comparison.json', comparison, exclusive=True)
    return result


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
        for index in range(len(run['gpu_pairs'])):
            process = context.Process(target=lane, args=(str(out), index), name=f'image-ablation-{index}')
            process.start()
            children.append(process)
        # A lane that stops early does not stop the others; every lane runs to the end of its own plan.
        while any(c.is_alive() for c in children):
            snapshots = {}
            for index in range(len(run['gpu_pairs'])):
                p = out / 'results' / f'group{index}-live.json'
                if p.exists():
                    snapshots[str(index)] = json.loads(p.read_text())
            write(out / 'live.json', dict(at=now(), stage='measuring', lanes=snapshots,
                lane_exit_codes=[c.exitcode for c in children],
                measured_responses=sum(s['completed_responses'] for s in snapshots.values()),
                failed_cells=sum(s.get('failed_cells', 0) + s.get('skipped_cells', 0) for s in snapshots.values()),
                expected_responses=manifest['measured_responses'], tasks=manifest['task_count']))
            for child in children:
                child.join(timeout=.25)
            time.sleep(5)
        for child in children:
            child.join()
        result = finalize(out, run, manifest, [c.exitcode for c in children])
        code = 0 if result['check_passed'] else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join(timeout=90)
        state = result.pop('state', 'failed')
        result.pop('check_passed', None)
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'],
            state=state, check_passed=code == 0, exit_code=code,
            finished_at=now(), logs=run['logs'], error=error, lane_exit_codes=[c.exitcode for c in children],
            **result, raw_results=str(out / 'results'), manifest=run['manifest'],
            measurement='Fresh full prefill and decode for every method/condition on the task\'s fixed GPU pair. '
                        'One short warmup per worker excluded. Model time = prefill + decode; loading, comparison and I/O excluded.',
            limitations='Fixed success cohort of experiment one; frozen with-image source histories; text_only is an '
                        'information ablation. Four concurrent pairs, rotated method order, single measured pass.'))
    return code


def source_paths():
    """Code whose hashes bind a run, and a formal run to its smoke."""
    return [Path(__file__), ROOT / 'scripts/image_ablation/image_ablation.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]


def select_pairs(exclude=()):
    """Experiment-one GPU pairs, dropping every pair that contains an excluded GPU (UUID or index)."""
    source = json.loads((SOURCE_RUN / 'run.json').read_text())
    exclude = {str(e) for e in exclude}
    known = {v for group in source['groups'] for d in group for v in (d['uuid'], str(d['index']))}
    unknown = sorted(exclude - known)
    if unknown:
        raise ValueError('Unknown GPUs to exclude: ' + ', '.join(unknown))
    kept = [[d['uuid'] for d in group] for group in source['groups']
            if not any(d['uuid'] in exclude or str(d['index']) in exclude for d in group)]
    dropped = [[d['uuid'] for d in group] for group in source['groups']
               if any(d['uuid'] in exclude or str(d['index']) in exclude for d in group)]
    if not kept:
        raise ValueError('No GPU pair left after exclusion')
    return kept, dropped


def check_runner_smoke(runner_check, gpu_pairs):
    """A formal run may only cite a passed image-ablation smoke that ran exactly the current code and GPU pairs."""
    check = json.loads((runner_check / 'run.json').read_text())
    if check['run_type'] != 'smoke' or 'image-ablation' not in runner_check.name:
        raise ValueError('Runner check must be an image-ablation smoke')
    if check['gpu_pairs'] != gpu_pairs:
        raise ValueError('Runner smoke used different GPU pairs')
    summary = json.loads((runner_check / 'summary.json').read_text())
    if summary.get('exit_code') != 0 or not summary.get('check_passed'):
        raise ValueError('Runner smoke did not pass: ' + str(runner_check))
    current = {str(p.relative_to(ROOT)): digest(p) for p in source_paths()}
    changed = sorted(n for n in set(current) | set(check['source_hashes']) if current.get(n) != check['source_hashes'].get(n))
    if changed:
        raise ValueError('Runner code changed since the smoke: ' + ', '.join(changed))


def prepare(run_type, data_run, runner_check=None, exclude_gpus=()):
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
        check_runner_smoke(runner_check, select_pairs(exclude_gpus)[0])
    pairs, dropped = select_pairs(exclude_gpus)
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
    paths = source_paths()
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
        gpu_pairs=pairs, excluded_gpu_pairs=dropped, excluded_gpus=sorted(map(str, exclude_gpus)),
        method_orders=[list(METHODS[i % 3:] + METHODS[:i % 3]) for i in range(len(pairs))],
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
        budget=dict(gpu_count=2 * len(pairs), lanes=len(pairs), tasks=manifest['task_count'], source_turns=manifest['source_turns'],
            measured_responses=manifest['measured_responses'], warmups_per_worker=1, max_new_tokens=8192,
            max_context_tokens=65536, wall_clock_limit=None, repetition_stop=REPETITION_STOP,
            request_timeout=3600 if run_type == 'formal' else 1800,
            request_timeout_purpose='Fault detection for a stalled worker (longest expected request: AR 8192 tokens, '
                                    'about 17 minutes); not a wall-clock limit on the run.',
            maximum_worker_restarts_per_lane=3 if run_type == 'formal' else 0, retries_per_failed_request=1),
        failure_policy='Failures are isolated: a request that still fails after one retry on a fresh worker is recorded '
                       'in results/group?-failures.jsonl and skipped; method disagreements are recorded, not raised; a '
                       'lane that exhausts its restart budget skips the rest of that method; no lane stops another.',
        acceptance_thresholds=dict(max_excluded_turn_fraction=0.01 if run_type == 'formal' else 0.0),
        acceptance='Every lane exits 0 and at most max_excluded_turn_fraction of planned turns are excluded (a turn is '
                   'excluded if any of its six cells failed or methods disagree). Results use analysed turns only; '
                   'with_image source reproduction reported separately; all outputs and failures retained.')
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
    parser.add_argument('--exclude-gpus', default='', help='comma-separated GPU UUIDs or indices; their pairs are not used')
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.data_run.absolute(),
                                 args.runner_check.absolute() if args.runner_check else None,
                                 tuple(g for g in args.exclude_gpus.split(',') if g)))
    raise SystemExit(execute(args.run_dir))
