"""GPU screening of drafter context policies on late multimodal-agent turns (Qwen2.5-VL-7B + HiViS).

prepare --run-type debug|formal [--tasks N]   freeze inputs, archive a run and start it in tmux
execute --run-dir DIR                         run all GPU-pair lanes and summarize (called by the launcher)

Question: does a turn-aware drafter context, which drops whole past observation turns, beat a
position-based window, and which parts of the history does the drafter need? The target model and
its full context are identical in every variant, so every output must equal AR token for token.

Variants (all HiViS except 'ar'):
  hivis           unchanged drafter context
  window2k/4k     first 1024 positions plus the last 1024/3072 (position-based baseline)
  replies         system + all past replies + current turn; past observation turns dropped
  recentK         system + last K observation turns and last K replies + current turn (K = 1, 2, 4)
  observations    system + all past observation turns + current turn; past replies dropped (ablation)
  current         system + current turn only (history-free ablation, DLite-like)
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
from scripts.multimodal_transfer.stage2_history import measurement
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

E = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer'
BALROG_RUN = E / '20261029-092511-balrog-hivis-history-100-8be71a'
SOKOBAN_SOURCE = E / '20261103-164309-sokoban-cached-agent-100-745826'
SOKOBAN_MEASURED = E / '20261104-093039-sokoban-continue-allow-differences-87eb85'
LATE = {'balrog': [56, 58, 60, 62], 'sokoban': [28, 29, 30, 31]}
SOKOBAN_ACTIONS = ['up', 'down', 'left', 'right']
VARIANTS = {
    'ar': ('ar', {}),
    'hivis': ('hivis', {}),
    'window2k': ('hivis', {'draft_attention_window': {'sink': 1024, 'recent': 1024}}),
    'window4k': ('hivis', {'draft_attention_window': {'sink': 1024, 'recent': 3072}}),
    'replies': ('hivis', {'draft_turn_policy': {'observations': 0, 'replies': None}}),
    'recent1': ('hivis', {'draft_turn_policy': {'observations': 1, 'replies': 1}}),
    'recent2': ('hivis', {'draft_turn_policy': {'observations': 2, 'replies': 2}}),
    'recent4': ('hivis', {'draft_turn_policy': {'observations': 4, 'replies': 4}}),
    'observations': ('hivis', {'draft_turn_policy': {'observations': None, 'replies': 0}}),
    'current': ('hivis', {'draft_turn_policy': {'observations': 0, 'replies': 0}}),
}


def past_replies(request):
    return [m['content'] if isinstance(m['content'], str) else ' '.join(b.get('text', '') for b in m['content'])
            for m in request['messages'] if m['role'] == 'assistant']


def freeze_inputs(out, n_tasks, skip=0, exclude=(), turns_of=None, phase='late'):
    """First n_tasks eligible tasks of each benchmark, after skipping `skip` eligible tasks and any task id in `exclude`.

    turns_of(n_turns) -> measured turns of a trajectory with n_turns turns (default: the late turns LATE); each
    item then carries weight = n_turns / len(turns), so weighted sums estimate whole-trajectory totals.
    n_tasks: one count for both benchmarks, or a dict {benchmark: count}."""
    tasks, items, exclude = [], [], set(exclude)
    limit = n_tasks if isinstance(n_tasks, dict) else dict(balrog=n_tasks, sokoban=n_tasks)

    def chosen(bench, n_turns):
        turns = LATE[bench] if turns_of is None else turns_of(n_turns)
        extra = {} if turns_of is None else dict(weight=n_turns / len(turns), trajectory_turns=n_turns)
        return turns, extra

    with (out / 'inputs.jsonl').open('x') as stream:
        manifest = json.loads(Path(json.loads((BALROG_RUN / 'run.json').read_text())['manifest']).read_text())
        eligible = [t for t in manifest['tasks'] if t['turns'] >= 64][skip:]
        for t in [t for t in eligible if t['task_id'] not in exclude][:limit['balrog']]:
            key = 'balrog/' + t['task_id']
            task = dict(t, key=key, benchmark='balrog', rank=len(tasks))
            tasks.append(task)
            lines = {json.loads(l)['conditions']['full_history']['turn_id']: json.loads(l) for l in Path(t['task_file']).open()}
            if turns_of is not None and sorted(lines) != list(range(len(lines))):
                raise ValueError(f'Non-contiguous turns in {t["task_file"]}')
            turns, extra = chosen('balrog', len(lines))
            for turn in turns:
                stream.write(json.dumps(dict(key=key, turn=turn, item=lines[turn])) + '\n')
                items.append(dict(key=key, turn=turn, phase=phase, benchmark='balrog', **extra))
        source_ar = {}
        for p in sorted((SOKOBAN_MEASURED / 'results').glob('group?-measurements.jsonl')):
            for line in p.open():
                r = json.loads(line)
                if r['method'] == 'ar':
                    source_ar[r['request_id']] = dict(token_ids=r['output_token_ids'], stop_reason=r['stop_reason'])
        count, skipped = 0, 0
        for d in sorted(d for d in (SOKOBAN_SOURCE / 'episodes').iterdir() if d.is_dir()):
            requests = {}
            for line in (d / 'requests.jsonl').open():
                req = json.loads(line)
                req = req.get('request', req)
                requests[req['turn_id']] = req
            if not set(LATE['sokoban']) <= set(requests):
                continue
            if skipped < skip:
                skipped += 1
                continue
            if count == limit['sokoban']:
                break
            if d.name in exclude:
                continue
            summary = json.loads((d / 'summary.json').read_text())
            key = 'sokoban/' + d.name
            tasks.append(dict(key=key, benchmark='sokoban', rank=len(tasks), task_id=d.name, game='sokoban',
                              allowed_actions=SOKOBAN_ACTIONS, source_success=bool(summary.get('success')),
                              source_termination=summary.get('termination')))
            if turns_of is not None and sorted(requests) != list(range(len(requests))):
                raise ValueError(f'Non-contiguous turns in {d}')
            turns, extra = chosen('sokoban', len(requests))
            for turn in turns:
                req = {k: v for k, v in requests[turn].items() if k != 'cache_namespace'}
                # Only the late turns have a recorded AR output in the source run; other turns are checked against AR only.
                output = source_ar[requests[turn]['request_id']] if turns_of is None else \
                    source_ar.get(requests[turn]['request_id'], dict(token_ids=None, stop_reason=None))
                item = dict(source_request_id=req['request_id'].rsplit('/', 1)[0], conditions={'full_history': req},
                            source_output=output)
                stream.write(json.dumps(dict(key=key, turn=turn, item=item)) + '\n')
                items.append(dict(key=key, turn=turn, phase=phase, benchmark='sokoban', **extra))
            count += 1
    write(out / 'tasks.json', tasks, exclusive=True)
    return tasks, items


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
                method, label, worker, lost = VARIANTS[variant][0], f'group{index}-{variant}', None, None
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
                    text = record['response']['output_text'].strip()
                    row.update(key=i['key'], benchmark=i['benchmark'], variant=variant, phase=i['phase'],
                               exact_repeat=any(text == r.strip() for r in past_replies(request)))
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
    rows = [json.loads(line) for p in sorted((out / 'results').glob('group?-measurements.jsonl')) for line in p.open()]
    failures = [json.loads(line) for p in sorted((out / 'results').glob('group?-failures.jsonl')) for line in p.open()]
    by = defaultdict(dict)
    for r in rows:
        by[(r['key'], r['turn'])][r['variant']] = r
    lossless = {v: dict(compared=0, identical=0) for v in VARIANTS if v != 'ar'}
    for cells in by.values():
        if 'ar' in cells:
            for v, r in cells.items():
                if v != 'ar':
                    lossless[v]['compared'] += 1
                    lossless[v]['identical'] += r['output_token_ids'] == cells['ar']['output_token_ids'] and r['stop_reason'] == cells['ar']['stop_reason']
    metrics = {}
    for bench in sorted({r['benchmark'] for r in rows}):
        for stratum in ('all', 'non_repeat'):
            complete = [k for k, cells in by.items() if k[0].startswith(bench + '/') and all(v in cells for v in VARIANTS)
                        and (stratum == 'all' or not cells['ar']['exact_repeat'])]
            if not complete:
                continue
            for v in VARIANTS:
                if v == 'ar':
                    continue
                sel, ar = [by[k][v] for k in complete], [by[k]['ar'] for k in complete]
                tasks = defaultdict(lambda: [0, 0, 0, 0])
                for k in complete:
                    t = tasks[k[0]]
                    t[0] += by[k][v]['accepted_committed']; t[1] += by[k][v]['verification_cycle_count']
                    t[2] += by[k]['hivis']['accepted_committed']; t[3] += by[k]['hivis']['verification_cycle_count']
                rel = [ratio(a, b) / ratio(c, d) - 1 for a, b, c, d in tasks.values() if b and d and c]
                metrics[f'{bench}/{stratum}/{v}'] = dict(turns=len(sel), tasks=len(tasks),
                    accepted_length=ratio(sum(r['accepted_committed'] for r in sel), sum(r['verification_cycle_count'] for r in sel)),
                    decode_speedup=ratio(math.fsum(r['decode_seconds'] for r in ar), math.fsum(r['decode_seconds'] for r in sel)),
                    draft_seconds_per_cycle=ratio(math.fsum(r['draft_seconds'] for r in sel), sum(r['verification_cycle_count'] for r in sel)),
                    mean_task_change_vs_hivis=sum(rel) / len(rel) if rel else None,
                    tasks_improved_vs_hivis=sum(x > 0 for x in rel),
                    mean_input_tokens=ratio(sum(r['input_tokens'] for r in sel), len(sel)))
    result = dict(completed=len(rows), planned=len(run['items']) * len(VARIANTS), failures=len(failures),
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


def prepare(run_type, n_tasks):
    source = json.loads((BALROG_RUN / 'run.json').read_text())
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    busy = {u for u, m in (l.split(', ') for l in usage.strip().splitlines()) if int(m) > 500}
    pairs = [p for p in source['gpu_pairs'] if not set(p) & busy]
    if not pairs:
        raise RuntimeError('No free GPU pair')
    out, run = archive(run_type, 'context-policy-screen', 'profile')
    directory(out / 'workers', '# workers\n\nExperiment-two AR/HiViS worker settings plus one drafter context policy per variant.')
    directory(out / 'results', '# results\n\nRaw worker traces, per-response measurements, failures and the comparison summary.')
    tasks, items = freeze_inputs(out, n_tasks)
    for variant, (method, extra) in VARIANTS.items():
        write(out / 'workers' / (variant + '.json'), dict(source['workers'][method], cross_turn_cache=False, **extra), exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/multimodal_transfer/stage2_history.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    order = list(VARIANTS)
    run.update(purpose=f'Screening ({n_tasks} BALROG + {n_tasks} Sokoban tasks, late turns): turn-aware drafter context policies '
               'versus position-based windows for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR.',
               question='Does dropping whole past observation turns from the drafter context beat a position-based window, '
                        'and which parts of the history does the drafter need?',
               inputs=str(out / 'inputs.jsonl'), sources=dict(balrog=str(BALROG_RUN), sokoban=str(SOKOBAN_SOURCE),
               sokoban_measurements=str(SOKOBAN_MEASURED)), warmups=source['warmups'], gpu_pairs=pairs,
               task_order=[t['key'] for t in tasks], items=items, late_turns=LATE,
               variant_orders=[order[i % len(order):] + order[:i % len(order)] for i in range(len(pairs))],
               variants={k: dict(method=m, **x) for k, (m, x) in VARIANTS.items()},
               budget=dict(gpu_count=2 * len(pairs), request_timeout=1800, wall_clock_limit=None, retries=0,
                           responses=len(items) * len(VARIANTS)),
               failure_policy='A failed request is recorded and skipped; a lost worker skips the rest of that variant on its lane.',
               acceptance='All planned responses measured; every HiViS variant output identical to AR on the same request.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(out / 'inputs.jsonl'): digest(out / 'inputs.jsonl')})
    seal(out, run, [str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                          responses=run['budget']['responses'], gpu_pairs=len(pairs), tasks=len(tasks))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--tasks', type=int, default=16)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.tasks) if args.action == 'prepare' else execute(args.run_dir))
