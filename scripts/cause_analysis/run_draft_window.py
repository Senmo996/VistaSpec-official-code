"""Draft-only attention window on late BALROG turns: does a short drafter context restore HiViS acceptance?

prepare --run-type smoke|formal   archive a run and start it in tmux
execute --run-dir DIR             run all GPU-pair lanes and summarize (called by the launcher)

Same frozen full-history requests as experiment two (Qwen2.5-VL-7B, FP32, cold prefill per request).
Variants: AR; HiViS unchanged; HiViS whose drafter attends only to its first `sink` and last `recent`
cached positions. The target model is identical in every variant, so outputs must equal AR token for
token; only the drafter's view of the context changes.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.multimodal_transfer.stage2_history import measurement
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

SOURCE_RUN = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a'
VARIANTS = {'ar': ('ar', None), 'hivis': ('hivis', None),
            'hivis_window4096': ('hivis', {'sink': 1024, 'recent': 3072}),
            'hivis_window2048': ('hivis', {'sink': 1024, 'recent': 1024})}
WINDOWS = {'formal': {'early': list(range(0, 8)), 'late': list(range(56, 64))},
           'smoke': {'early': [2], 'late': [60]}}
EARLY_VARIANTS = ('ar', 'hivis')


def plan(run_type, manifest):
    """Work items (task rank order) with the variants each turn needs."""
    tasks = [t for t in manifest['tasks'] if t['turns'] >= 64]
    if run_type == 'smoke':
        tasks = tasks[:4]
    items = []
    for task in tasks:
        for phase, turns in WINDOWS[run_type].items():
            for turn in turns:
                variants = EARLY_VARIANTS if phase == 'early' else tuple(VARIANTS)
                items.append(dict(task_id=task['task_id'], turn=turn, phase=phase, variants=list(variants)))
    return tasks, items


def lane(path, index):
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    manifest = json.loads(Path(run['manifest']).read_text())
    tasks = {t['task_id']: t for t in manifest['tasks']}
    pairs = run['gpu_pairs']
    mine = [i for i in run['items'] if run['task_order'].index(i['task_id']) % len(pairs) == index]
    order = run['variant_orders'][index]
    pair = pairs[index]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    counts, code, error = Counter(), 1, None
    lines = {}
    for task_id in {i['task_id'] for i in mine}:
        with Path(tasks[task_id]['task_file']).open() as stream:
            for line in stream:
                item = json.loads(line)
                lines[(task_id, item['conditions']['full_history']['turn_id'])] = item
    try:
        with (out / 'results' / f'group{index}-measurements.jsonl').open('x') as rows, \
             (out / 'results' / f'group{index}-failures.jsonl').open('x') as failures:
            for variant in order:
                method = VARIANTS[variant][0]
                label = f'group{index}-{variant}'
                worker = None
                try:
                    worker = StreamWorkerClient(python='envs/qwen-msd/bin/python', config=out / 'workers' / (variant + '.json'),
                        gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=run['budget']['request_timeout'],
                        shutdown_timeout=60, log_path=prefix + '.' + label + '.worker.log',
                        output_path=out / 'results' / (label + '.jsonl'))
                    worker.__enter__()
                    for number, warm in enumerate(run['warmups']):
                        warm = deepcopy(warm)
                        warm['request_id'] = f'{run["run_tag"]}:{label}:warmup{number}'
                        worker.send(warm)
                except Exception as exc:
                    traceback.print_exc()
                    for i in mine:
                        if variant in i['variants']:
                            failures.write(json.dumps(dict(variant=variant, task_id=i['task_id'], turn=i['turn'],
                                                           kind='worker_start', message=str(exc)[:2000])) + '\n')
                            counts['failed'] += 1
                    if worker is not None:
                        worker.close(graceful=False)
                    continue
                lost = None
                for i in mine:
                    if variant not in i['variants']:
                        continue
                    if lost is not None:
                        failures.write(json.dumps(dict(variant=variant, task_id=i['task_id'], turn=i['turn'], kind='skipped',
                                                       message=lost)) + '\n')
                        counts['failed'] += 1
                        continue
                    item, task = lines[(i['task_id'], i['turn'])], tasks[i['task_id']]
                    request = item['conditions']['full_history']
                    write(out / 'results' / f'group{index}-live.json', dict(at=now(), variant=variant, task_id=i['task_id'],
                                                                           turn=i['turn'], completed=counts['completed']))
                    try:
                        record = worker.send(request)
                        row = measurement(record, item, 'full_history', method, task, index, label)
                    except Exception as exc:
                        traceback.print_exc()
                        failures.write(json.dumps(dict(variant=variant, task_id=i['task_id'], turn=i['turn'], kind='request',
                                                       message=f'{type(exc).__name__}: {exc}'[:2000])) + '\n')
                        failures.flush()
                        counts['failed'] += 1
                        if isinstance(exc, WorkerError) and not isinstance(exc, WorkerResponseError):
                            lost = 'worker lost: ' + str(exc)[:500]  # remaining cells of this variant are recorded as skipped
                        continue
                    row.update(variant=variant, phase=i['phase'],
                               draft_attention_window=VARIANTS[variant][1])
                    rows.write(json.dumps(row) + '\n')
                    rows.flush()
                    counts['completed'] += 1
                worker.close(graceful=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'results' / f'group{index}-exit.json', dict(exit_code=code, error=error, finished_at=now(), **counts))
    if code:
        raise SystemExit(code)


def ratio(num, den):
    return num / den if den else float('nan')


def finalize(out, run):
    rows = [json.loads(line) for p in sorted((out / 'results').glob('group?-measurements.jsonl')) for line in p.open()]
    failures = [json.loads(line) for p in sorted((out / 'results').glob('group?-failures.jsonl')) for line in p.open()]
    by = defaultdict(dict)
    for r in rows:
        by[(r['task_id'], r['turn'])][r['variant']] = r
    lossless = {v: dict(compared=0, identical=0) for v in VARIANTS if v != 'ar'}
    for cells in by.values():
        if 'ar' not in cells:
            continue
        for v, r in cells.items():
            if v != 'ar':
                lossless[v]['compared'] += 1
                lossless[v]['identical'] += r['output_token_ids'] == cells['ar']['output_token_ids'] and r['stop_reason'] == cells['ar']['stop_reason']
    metrics = {}
    for phase in ('early', 'late'):
        complete = [k for k, cells in by.items() if all(v in cells for v in (EARLY_VARIANTS if phase == 'early' else VARIANTS))
                    and next(iter(cells.values()))['phase'] == phase]
        for v in (EARLY_VARIANTS if phase == 'early' else VARIANTS):
            if v == 'ar':
                continue
            sel = [by[k][v] for k in complete]; ar = [by[k]['ar'] for k in complete]
            metrics[f'{phase}/{v}'] = dict(turns=len(sel),
                accepted_length=ratio(sum(r['accepted_committed'] for r in sel), sum(r['verification_cycle_count'] for r in sel)),
                decode_speedup=ratio(math.fsum(r['decode_seconds'] for r in ar), math.fsum(r['decode_seconds'] for r in sel)),
                mean_input_tokens=ratio(sum(r['input_tokens'] for r in sel), len(sel)))
    result = dict(completed=len(rows), planned=sum(len(i['variants']) for i in run['items']), failures=len(failures),
                  lossless=lossless, metrics=metrics)
    write(out / 'results/comparison.json', result, exclusive=True)
    return result


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    children, code, error, result = [], 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        ctx = multiprocessing.get_context('spawn')
        for index in range(len(run['gpu_pairs'])):
            p = ctx.Process(target=lane, args=(str(out), index)); p.start(); children.append(p)
        while any(c.is_alive() for c in children):
            time.sleep(10)
        result = finalize(out, run)
        ok = result['failures'] == 0 and result['completed'] == result['planned'] and \
            all(v['identical'] == v['compared'] for v in result['lossless'].values())
        code = 0 if ok and all(c.exitcode == 0 for c in children) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for c in children:
            if c.is_alive():
                c.terminate()
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
            check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
            lane_exit_codes=[c.exitcode for c in children], **result, raw_results=str(out / 'results')))
    return code


def prepare(run_type):
    source = json.loads((SOURCE_RUN / 'run.json').read_text())
    manifest = json.loads(Path(source['manifest']).read_text())
    tasks, items = plan(run_type, manifest)
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    busy = {u for u, m in (l.split(', ') for l in usage.strip().splitlines()) if int(m) > 500}
    pairs = [p for p in source['gpu_pairs'] if not set(p) & busy]
    if not pairs:
        raise RuntimeError('No free GPU pair')
    out, run = archive(run_type, 'draft-window-' + ('smoke' if run_type == 'smoke' else 'late-balrog'), 'profile')
    directory(out / 'workers', '# workers\n\nWorker configs: experiment-two AR/HiViS settings plus the draft attention window variants.')
    directory(out / 'results', '# results\n\nRaw worker traces, per-response measurements, failures and the comparison summary.')
    for variant, (method, window) in VARIANTS.items():
        config = dict(source['workers'][method], cross_turn_cache=False)
        if window is not None:
            config['draft_attention_window'] = window
        write(out / 'workers' / (variant + '.json'), config, exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/multimodal_transfer/stage2_history.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=('Smoke: ' if run_type == 'smoke' else '') +
               'Draft-only attention window on BALROG full-history requests (Qwen2.5-VL-7B + HiViS): does restricting the '
               'drafter to its first 1024 and last 3072/1024 positions restore late-turn acceptance? Target unchanged; outputs must equal AR.',
               question='Is the late-trajectory HiViS acceptance drop caused by the drafter reading an over-long accumulated history?',
               source_run=str(SOURCE_RUN), manifest=source['manifest'], warmups=source['warmups'], gpu_pairs=pairs,
               task_order=[t['task_id'] for t in tasks], items=items,
               variant_orders=[list(VARIANTS)[i % 4:] + list(VARIANTS)[:i % 4] for i in range(len(pairs))],
               variants={k: dict(method=m, draft_attention_window=w) for k, (m, w) in VARIANTS.items()},
               turn_windows=WINDOWS[run_type],
               budget=dict(gpu_count=2 * len(pairs), request_timeout=3600 if run_type == 'formal' else 1800,
                           wall_clock_limit=None, retries=0,
                           responses=sum(len(i['variants']) for i in items)),
               failure_policy='A failed request is recorded and skipped; a lost worker skips the rest of that variant on its lane.',
               acceptance='All planned responses measured; every HiViS variant output identical to AR on the same request.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                          responses=run['budget']['responses'], gpu_pairs=len(pairs))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
