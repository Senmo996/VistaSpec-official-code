"""Draft-only attention window on Sokoban mid-trajectory turns (visual-heavy history), same design as run_draft_window.py.

prepare --run-type smoke|formal   freeze inputs, archive a run and start it in tmux
execute --run-dir DIR             run all GPU-pair lanes and summarize (called by the launcher)

Requests are the frozen full-history Sokoban requests of the 100-task formal run (each image adds 196 visual
tokens). They are sent cold (no cross-turn cache). Variants and worker settings are those of
run_draft_window.py; the target is identical in every variant, so outputs must equal AR token for token.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis.run_draft_window import EARLY_VARIANTS, SOURCE_RUN, VARIANTS, finalize
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.multimodal_transfer.stage2_history import measurement
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

E = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer'
SOKOBAN_SOURCE = E / '20261103-164309-sokoban-cached-agent-100-745826'
SOKOBAN_MEASURED = E / '20261104-093039-sokoban-continue-allow-differences-87eb85'
WINDOWS = {'formal': {'early': [0, 1, 2, 3], 'late': [28, 29, 30, 31]}, 'smoke': {'early': [1], 'late': [30]}}
TASKS = {'formal': 40, 'smoke': 4}
ACTIONS = ['up', 'down', 'left', 'right']


def freeze_inputs(out, run_type):
    """Write the frozen requests, their AR source outputs and task records into the run directory."""
    source_ar = {}
    for p in sorted((SOKOBAN_MEASURED / 'results').glob('group?-measurements.jsonl')):
        for line in p.open():
            r = json.loads(line)
            if r['method'] == 'ar':
                source_ar[r['request_id']] = dict(token_ids=r['output_token_ids'], stop_reason=r['stop_reason'])
    episodes = sorted(d for d in (SOKOBAN_SOURCE / 'episodes').iterdir() if d.is_dir())
    turns_needed = set(sum(WINDOWS[run_type].values(), []))
    tasks, items = [], []
    with (out / 'inputs.jsonl').open('x') as stream:
        for d in episodes:
            requests = {}
            for line in (d / 'requests.jsonl').open():
                req = json.loads(line)
                req = req.get('request', req)
                requests[req['turn_id']] = req
            if not turns_needed <= set(requests):
                continue
            summary = json.loads((d / 'summary.json').read_text())
            task = dict(rank=len(tasks), task_id=d.name, game='sokoban', allowed_actions=ACTIONS,
                        source_success=bool(summary.get('success')), source_termination=summary.get('termination'))
            tasks.append(task)
            for phase, turns in WINDOWS[run_type].items():
                for turn in turns:
                    req = {k: v for k, v in requests[turn].items() if k != 'cache_namespace'}
                    item = dict(source_request_id=req['request_id'].rsplit('/', 1)[0], conditions={'full_history': req},
                                source_output=source_ar[requests[turn]['request_id']])
                    stream.write(json.dumps(dict(task_id=d.name, turn=turn, item=item)) + '\n')
                    items.append(dict(task_id=d.name, turn=turn, phase=phase,
                                      variants=list(EARLY_VARIANTS if phase == 'early' else VARIANTS)))
            if len(tasks) == TASKS[run_type]:
                break
    write(out / 'tasks.json', tasks, exclusive=True)
    return tasks, items


def lane(path, index):
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    tasks = {t['task_id']: t for t in json.loads((out / 'tasks.json').read_text())}
    pairs = run['gpu_pairs']
    mine = [i for i in run['items'] if run['task_order'].index(i['task_id']) % len(pairs) == index]
    wanted = {(i['task_id'], i['turn']) for i in mine}
    lines = {}
    for line in (out / 'inputs.jsonl').open():
        rec = json.loads(line)
        if (rec['task_id'], rec['turn']) in wanted:
            lines[(rec['task_id'], rec['turn'])] = rec['item']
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
                    if variant not in i['variants']:
                        continue
                    if lost is not None:
                        failures.write(json.dumps(dict(variant=variant, task_id=i['task_id'], turn=i['turn'], kind='skipped',
                                                       message=lost)) + '\n')
                        counts['failed'] += 1
                        continue
                    item, task = lines[(i['task_id'], i['turn'])], tasks[i['task_id']]
                    write(out / 'results' / f'group{index}-live.json', dict(at=now(), variant=variant, task_id=i['task_id'],
                                                                           turn=i['turn'], completed=counts['completed']))
                    try:
                        record = worker.send(item['conditions']['full_history'])
                        row = measurement(record, item, 'full_history', method, task, index, label)
                    except Exception as exc:
                        traceback.print_exc()
                        failures.write(json.dumps(dict(variant=variant, task_id=i['task_id'], turn=i['turn'], kind='request',
                                                       message=f'{type(exc).__name__}: {exc}'[:2000])) + '\n')
                        failures.flush()
                        counts['failed'] += 1
                        if isinstance(exc, WorkerError) and not isinstance(exc, WorkerResponseError):
                            lost = 'worker lost: ' + str(exc)[:500]
                        continue
                    row.update(variant=variant, phase=i['phase'], draft_attention_window=VARIANTS[variant][1])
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
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    busy = {u for u, m in (l.split(', ') for l in usage.strip().splitlines()) if int(m) > 500}
    pairs = [p for p in source['gpu_pairs'] if not set(p) & busy]
    if not pairs:
        raise RuntimeError('No free GPU pair')
    out, run = archive(run_type, 'draft-window-' + ('sokoban-smoke' if run_type == 'smoke' else 'sokoban'), 'profile')
    directory(out / 'workers', '# workers\n\nSame AR/HiViS/draft-window worker settings as the BALROG draft-window run.')
    directory(out / 'results', '# results\n\nRaw worker traces, per-response measurements, failures and the comparison summary.')
    tasks, items = freeze_inputs(out, run_type)
    for variant, (method, window) in VARIANTS.items():
        config = dict(source['workers'][method], cross_turn_cache=False)
        if window is not None:
            config['draft_attention_window'] = window
        write(out / 'workers' / (variant + '.json'), config, exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/cause_analysis/run_draft_window.py',
             ROOT / 'scripts/multimodal_transfer/stage2_history.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=('Smoke: ' if run_type == 'smoke' else '') +
               'Draft-only attention window on Sokoban full-history requests (Qwen2.5-VL-7B + HiViS, 196 visual tokens per image): '
               'does restricting the drafter to its first 1024 and last 3072/1024 positions restore mid-trajectory acceptance? '
               'Target unchanged; outputs must equal AR.',
               question='Does the BALROG draft-window result hold on a visual-heavy agent benchmark?',
               source_run=str(SOKOBAN_SOURCE), source_measurements=str(SOKOBAN_MEASURED), worker_source_run=str(SOURCE_RUN),
               inputs=str(out / 'inputs.jsonl'), warmups=source['warmups'], gpu_pairs=pairs,
               task_order=[t['task_id'] for t in tasks], items=items,
               variant_orders=[list(VARIANTS)[i % 4:] + list(VARIANTS)[:i % 4] for i in range(len(pairs))],
               variants={k: dict(method=m, draft_attention_window=w) for k, (m, w) in VARIANTS.items()},
               turn_windows=WINDOWS[run_type],
               budget=dict(gpu_count=2 * len(pairs), request_timeout=3600 if run_type == 'formal' else 1800,
                           wall_clock_limit=None, retries=0, responses=sum(len(i['variants']) for i in items)),
               failure_policy='A failed request is recorded and skipped; a lost worker skips the rest of that variant on its lane.',
               acceptance='All planned responses measured; every HiViS variant output identical to AR on the same request.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(out / 'inputs.jsonl'): digest(out / 'inputs.jsonl')})
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                          responses=run['budget']['responses'], gpu_pairs=len(pairs), tasks=len(tasks))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
