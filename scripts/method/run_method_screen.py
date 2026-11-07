"""GPU screening of drafter variants on frozen multimodal-agent requests (Qwen2.5-VL-7B target).

prepare --run-type smoke|debug|formal --variants SET [--tasks N] [--offsets FILE]
execute --run-dir DIR

Generalizes run_context_policy.py: the variant set is stored in run.json (method, backend and extra worker
config per variant), so context policies, the visual-history feature offset and their combinations are
compared in one run. The target and its full context are identical in every variant; every output must
equal AR token for token. Inputs: late BALROG / Sokoban turns of the frozen trajectories (first N tasks
of each benchmark), the same requests as run_context_policy.py.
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
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.run_context_policy import BALROG_RUN, freeze_inputs as freeze_greedy
from scripts.multimodal_transfer.stage2_history import measurement
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

HIVIS, AGENT = 'qwen-hivis-long', 'qwen-agent-draft'


def offset(path, law='log_images', scope='generated'):
    return {'draft_feature_offset': {'path': str(path), 'benchmark': 'auto', 'law': law, 'scope': scope}}


def variant_sets(offsets):
    recent2 = {'draft_turn_policy': {'observations': 2, 'replies': 2}}
    return {
        'offset': {
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'offset_gen': ('hivis', AGENT, offset(offsets)),
            'offset_all': ('hivis', AGENT, offset(offsets, scope='all')),
            'offset_const': ('hivis', AGENT, offset(offsets, law='constant')),
            'recent2': ('hivis', HIVIS, recent2),
            'recent2_offset': ('hivis', AGENT, dict(recent2, **offset(offsets))),
        },
        'final': {
            'ar': ('ar', HIVIS, {}),
            'hivis': ('hivis', HIVIS, {}),
            'window2k': ('hivis', HIVIS, {'draft_attention_window': {'sink': 1024, 'recent': 1024}}),
            'current': ('hivis', HIVIS, {'draft_turn_policy': {'observations': 0, 'replies': 0}}),
            'recent2': ('hivis', HIVIS, recent2),
            'offset_gen': ('hivis', AGENT, offset(offsets)),
            'recent2_offset': ('hivis', AGENT, dict(recent2, **offset(offsets))),
        },
    }


def lane(path, index):
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    tasks = {t['key']: t for t in json.loads((out / 'tasks.json').read_text())}
    pairs = run['gpu_pairs']
    mine = [i for i in run['items'] if run['task_order'].index(i['key']) % len(pairs) == index]
    wanted = {(i['key'], i['turn']) for i in mine}
    lines = {}
    for line in (out / 'inputs.jsonl').open():
        rec = json.loads(line)
        if (rec['key'], rec['turn']) in wanted:
            lines[(rec['key'], rec['turn'])] = rec['item']
    pair, prefix = pairs[index], run['logs']['launcher'].removesuffix('.launcher.log')
    counts, code, error = Counter(), 1, None
    try:
        with (out / 'results' / f'group{index}-measurements.jsonl').open('x') as rows, \
             (out / 'results' / f'group{index}-failures.jsonl').open('x') as failures:
            for variant in run['variant_orders'][index]:
                method, label, worker, lost = run['variants'][variant]['method'], f'group{index}-{variant}', None, None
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
                    lost = 'worker start failed: ' + str(exc)[:500]
                for i in mine:
                    if lost is not None:
                        failures.write(json.dumps(dict(variant=variant, key=i['key'], turn=i['turn'], kind='skipped', message=lost)) + '\n')
                        counts['failed'] += 1
                        continue
                    item, task = lines[(i['key'], i['turn'])], tasks[i['key']]
                    request = item['conditions']['full_history']
                    write(out / 'results' / f'group{index}-live.json', dict(at=now(), variant=variant, key=i['key'],
                                                                           turn=i['turn'], completed=counts['completed']))
                    try:
                        record = worker.send(request)
                        row = measurement(record, item, 'full_history', method, task, index, label)
                    except Exception as exc:
                        traceback.print_exc()
                        failures.write(json.dumps(dict(variant=variant, key=i['key'], turn=i['turn'], kind='request',
                                                       message=f'{type(exc).__name__}: {exc}'[:2000])) + '\n')
                        failures.flush()
                        counts['failed'] += 1
                        if isinstance(exc, WorkerError) and not isinstance(exc, WorkerResponseError):
                            lost = 'worker lost: ' + str(exc)[:500]
                        continue
                    row.update(key=i['key'], benchmark=i['benchmark'], variant=variant, phase=i['phase'])
                    rows.write(json.dumps(row) + '\n')
                    rows.flush()
                    counts['completed'] += 1
                if worker is not None:
                    worker.close(graceful=lost is None)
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
    variants = list(run['variants'])
    rows = [json.loads(line) for p in sorted((out / 'results').glob('group?-measurements.jsonl')) for line in p.open()]
    failures = [json.loads(line) for p in sorted((out / 'results').glob('group?-failures.jsonl')) for line in p.open()]
    by = defaultdict(dict)
    for r in rows:
        by[(r['key'], r['turn'])][r['variant']] = r
    lossless = {v: dict(compared=0, identical=0) for v in variants if v != 'ar'}
    for cells in by.values():
        if 'ar' in cells:
            for v, r in cells.items():
                if v != 'ar':
                    lossless[v]['compared'] += 1
                    lossless[v]['identical'] += r['output_token_ids'] == cells['ar']['output_token_ids'] and r['stop_reason'] == cells['ar']['stop_reason']
    metrics = {}
    for bench in sorted({r['benchmark'] for r in rows}):
        complete = [k for k, cells in by.items() if k[0].startswith(bench + '/') and all(v in cells for v in variants)]
        for v in variants:
            if v == 'ar' or not complete:
                continue
            sel, ar = [by[k][v] for k in complete], [by[k]['ar'] for k in complete]
            tasks = defaultdict(lambda: [0, 0, 0, 0])
            for k in complete:
                t = tasks[k[0]]
                t[0] += by[k][v]['accepted_committed']; t[1] += by[k][v]['verification_cycle_count']
                t[2] += by[k]['hivis']['accepted_committed']; t[3] += by[k]['hivis']['verification_cycle_count']
            rel = [ratio(a, b) / ratio(c, d) - 1 for a, b, c, d in tasks.values() if b and d and c]
            metrics[f'{bench}/{v}'] = dict(turns=len(sel), tasks=len(tasks),
                accepted_length=ratio(sum(r['accepted_committed'] for r in sel), sum(r['verification_cycle_count'] for r in sel)),
                decode_speedup=ratio(math.fsum(r['decode_seconds'] for r in ar), math.fsum(r['decode_seconds'] for r in sel)),
                draft_seconds_per_cycle=ratio(math.fsum(r['draft_seconds'] for r in sel), sum(r['verification_cycle_count'] for r in sel)),
                mean_task_change_vs_hivis=sum(rel) / len(rel) if rel else None,
                tasks_improved_vs_hivis=sum(x > 0 for x in rel),
                mean_input_tokens=ratio(sum(r['input_tokens'] for r in sel), len(sel)))
    result = dict(completed=len(rows), planned=len(run['items']) * len(variants), failures=len(failures),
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


def prepare(run_type, variant_set, n_tasks, offsets):
    base = json.loads((BALROG_RUN / 'run.json').read_text())
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    busy = {u for u, m in (l.split(', ') for l in usage.strip().splitlines()) if int(m) > 500}
    pairs = [p for p in base['gpu_pairs'] if not set(p) & busy]
    if not pairs:
        raise RuntimeError('No free GPU pair')
    variants = variant_sets(offsets)[variant_set]
    out, run = archive(run_type, f'method-screen-{variant_set}', 'profile')
    directory(out / 'workers', '# workers\n\nOne worker config per variant: experiment-two AR/HiViS settings plus the variant options.')
    directory(out / 'results', '# results\n\nRaw worker traces, per-response measurements, failures and the comparison summary.')
    tasks, items = freeze_greedy(out, n_tasks)
    calibration_tasks = []
    if offsets:
        import torch
        calibration_tasks = sorted({task for _, task, _, _ in torch.load(offsets, map_location='cpu')['per_request']})
        overlap = sorted({t['task_id'] for t in tasks} & set(calibration_tasks))
        if overlap:
            raise ValueError(f'Evaluation tasks overlap the offset calibration tasks: {overlap}')
    for variant, (method, backend, extra) in variants.items():
        write(out / 'workers' / (variant + '.json'), dict(base['workers'][method], cross_turn_cache=False, backend=backend, **extra),
              exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/run_context_policy.py',
             ROOT / 'scripts/multimodal_transfer/stage2_history.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    order = list(variants)
    run.update(purpose=f'Method screening ({variant_set} variants, {len(tasks)} tasks, late turns): drafter context policy and '
               'visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR.',
               question='Which drafter-side components raise acceptance on long multimodal-agent histories, and do they combine?',
               offsets=str(offsets) if offsets else None,
               calibration_tasks=calibration_tasks, calibration_overlap='checked: none' if offsets else None,
               inputs=str(out / 'inputs.jsonl'), warmups=base['warmups'], gpu_pairs=pairs,
               task_order=[t['key'] for t in tasks], items=items,
               variant_orders=[order[i % len(order):] + order[:i % len(order)] for i in range(len(pairs))],
               variants={k: dict(method=m, backend=b, **x) for k, (m, b, x) in variants.items()},
               budget=dict(gpu_count=2 * len(pairs), request_timeout=1800, wall_clock_limit=None, retries=0,
                           responses=len(items) * len(variants)),
               failure_policy='A failed request is recorded and skipped; a lost worker skips the rest of that variant on its lane.',
               acceptance='All planned responses measured; every HiViS variant output identical to AR on the same request.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(out / 'inputs.jsonl'): digest(out / 'inputs.jsonl'),
                             **({str(offsets): digest(offsets)} if offsets else {})})
    seal(out, run, [str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                          responses=run['budget']['responses'], gpu_pairs=len(pairs), tasks=len(tasks))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--variants', choices=['offset', 'final'], default='offset')
    parser.add_argument('--tasks', type=int, default=12)
    parser.add_argument('--offsets', type=Path)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.variants, args.tasks, args.offsets))
    raise SystemExit(execute(args.run_dir))
