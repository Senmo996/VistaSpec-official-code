"""Gemma's own agent histories -> frozen, paired EAGLE-3/DFlash/ReTurn main tables.

prepare starts a tmux coordinator: four small smoke pipelines, then four formal
pipelines, on free GPUs from 4,0,1,2,3. Existing jobs are never stopped. Each
benchmark has its own run, launcher, status, episodes, data version and table.
No measurement is reused from smoke/debug. See gemma-agent-sd-check.md section 10.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method import runs
from scripts.method.gemma_sd_check import config, PYTHON, select as check_requests
from scripts.method.gemma_rectifier import select as training_requests
from scripts.method.rollout_agent import samples_for
from scripts.method.run_method_screen import trajectory_turns, MEASURED_TURNS

BENCHES = ('balrog', 'sokoban', 'crafter', 'osworld')
METHODS = ('ar', 'eagle3', 'eagle3_c3', 'dflash', 'dflash_c3')
CONTROLLERS = dict(balrog='envs/balrog-nle/bin/python', crafter='envs/balrog-games/bin/python',
                   sokoban='envs/sokoban/bin/python', osworld='envs/qwen-msd/bin/python')
SELECTION = 'outputs/data/osworld/derived/formal-uitars15-7b-50step-min45-seed20261110-e36c12x48/selection.json'
RECTIFIERS = dict(
    eagle3='outputs/experiments/debug/agent-sd-method/20261114-223419-gemma-rectifier-eagle3-f09079/results/visual-rectifier.pt',
    dflash='outputs/experiments/debug/agent-sd-method/20261114-230721-gemma-rectifier-dflash-b5352c/results/visual-rectifier.pt')
PRIOR = ('20261114-191512-method-screen-qwen3vl-main-return-c44dfb',
         '20261114-015912-method-screen-qwen3vl-main-return-611733',
         '20261115-145301-method-screen-main-return-table-5f045b')
PLAN = 'docs/research/gemma-agent-sd-check.md#10-gemma-自身轨迹上的正式主表2026-11-15'


def read(path):
    return json.loads(Path(path).read_text())


def gpu_table():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    return {int(i): dict(uuid=u, memory=int(m)) for i, u, m in
            (line.split(', ') for line in raw.strip().splitlines())}


def active_project_gpus(table):
    """A live run owns its GPUs even while switching workers with zero VRAM."""
    by_uuid = {v['uuid']: k for k, v in table.items()}
    busy = set()
    for line in subprocess.check_output(['ps', '-eo', 'args'], text=True).splitlines():
        try:
            argv = shlex.split(line)
            if '--run-dir' not in argv or 'execute' not in argv:
                continue
            path = Path(argv[argv.index('--run-dir') + 1])
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_relative_to(ROOT / 'outputs'):
                continue
            job = read(path / 'run.json')
            for group in job.get('gpu_pairs', []) + job.get('lanes', []):
                busy.update(by_uuid[u] for u in group if u in by_uuid)
            busy.update(job.get('gpu_indices') or [])
            if isinstance(job.get('gpu'), int):
                busy.add(job['gpu'])
        except (ValueError, IndexError, FileNotFoundError):
            continue
    return busy


def sources():
    paths = [Path(__file__), ROOT / 'scripts/method/gemma_sd_check.py',
             ROOT / 'scripts/method/gemma_rectifier.py', ROOT / 'scripts/method/rollout_agent.py',
             ROOT / 'scripts/method/run_method_screen.py', ROOT / 'scripts/method/runs.py',
             ROOT / 'scripts/common/alfworld_runs.py', ROOT / 'scripts/launch_job.sh',
             ROOT / 'models/manifest.json', ROOT / SELECTION,
             *[ROOT / p for p in RECTIFIERS.values()], *sorted((ROOT / 'sdbench').rglob('*.py'))]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def assigned_gpus(job):
    return job.get('gpu_indices') or ([job['gpu']] if job.get('gpu') is not None else [])


def allocation_groups(run, free):
    if run.get('gpus_per_job', 1) == 1:
        return [[g] for g in free]
    return [pair for pair in run['gpu_pair_candidates'] if all(g in free for g in pair)]


def launch_job(out, run):
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                    'bash', str(out / run.get('launcher_script', 'launch.sh'))], check=True)


def content_request(request):
    """Identity for environment reconstruction: text/options plus image bytes, not the output directory."""
    from sdbench.contracts import validate_request
    q = validate_request(request)
    q.pop('cache_namespace', None)
    for message in q['messages']:
        if isinstance(message['content'], list):
            for block in message['content']:
                if block['type'] == 'image':
                    path = block.pop('path', block.pop('image', None))
                    block['content_sha256'] = digest(path)
    return q


def saved_prefixes(out, task_ids):
    """Retain only successful formal replies for unfinished tasks; old trace files remain untouched."""
    saved = {}
    paths = sorted((out / 'results').glob('rollout*.jsonl'), key=lambda p: p.stat().st_mtime)
    for path in paths:
        for line in path.open():
            record = json.loads(line)
            response = record['response']; q = response.get('request', {})
            if response.get('status') == 'ok' and q.get('task_id') in task_ids:
                saved[q['request_id']] = (record, str(path))
    return saved


def check_sources(run):
    for path, sha in run['source_hashes'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Source or fixed checkpoint changed: ' + path)


def candidates(bench):
    """Fixed order, excluding every Gemma screening/training/validation task."""
    exclude = {r['task_id'] for r in training_requests() + check_requests() if r['benchmark'] == bench}
    pool = samples_for(bench, {'balrog': 220, 'crafter': 120, 'sokoban': 100, 'osworld': 84}[bench],
                       ROOT / SELECTION if bench == 'osworld' else None)
    lookup = {s['task_id']: s for s in pool}
    priority = []
    for name in PRIOR:
        tasks = read(ROOT / 'outputs/experiments/formal/agent-sd-method' / name / 'tasks.json')
        priority.extend(t['task_id'] for t in tasks if t['benchmark'] == bench)
    ordered, seen = [], set()
    for key in priority + [s['task_id'] for s in pool]:
        if key in lookup and key not in exclude and key not in seen:
            ordered.append(lookup[key]); seen.add(key)
    return ordered[:100], sorted(exclude), pool


def finish(out, code, **fields):
    r = read(out / 'run.json')
    s = read(out / 'summary.json')
    s.update(state='completed' if code == 0 else 'failed', exit_code=code, check_passed=code == 0,
             finished_at=now(), **fields)
    write(out / 'summary.json', s)
    append_once(ROOT / 'outputs/README.md',
                f'- `{out.name}`: {s["state"]}; [summary]({out.relative_to(ROOT / "outputs")}/summary.json).')
    return code


def make_job(parent, bench, kind):
    selected, exclude, pool = candidates(bench)
    if kind == 'smoke':
        key = next(r['task_id'] for r in check_requests() if r['benchmark'] == bench)
        selected = [next(s for s in pool if s['task_id'] == key)]
    out, run = runs.archive(kind, 'gemma-own-main-' + bench, 'eval')
    for name, note in [('episodes', 'One task per subdirectory; original requests, screenshots and outcomes.'),
                       ('results', 'Rollout traces, measurements.jsonl, main-table.json and live progress.')]:
        directory(out / name, '# ' + name + '\n\n' + note)
    run.update(purpose=f'Gemma own-history {bench}: collect trajectories, freeze them and measure AR, EAGLE-3, '
               'DFlash and both complete C1+C2+C3 ReTurn variants.', plan=PLAN, parent=str(parent),
               question='Does complete ReTurn improve the two drafters on Gemma-generated agent histories?',
               run_stage='awaiting_gpu', benchmark=bench, model='gemma4-12b', gpu=None,
               samples=selected, excluded_tasks=exclude, task_order='Existing main-table tasks first, then fixed queue; '
               'exclude all Gemma screening/train/val tasks; stop at first 50 eligible trajectories.',
               wanted_tasks=1 if kind == 'smoke' else 50, trajectory_samples=2 if kind == 'smoke' else 8,
               minimum_turns=1 if kind == 'smoke' else max(MEASURED_TURNS[bench]) + 1,
               max_turns=2 if kind == 'smoke' else (50 if bench == 'osworld' else 64),
               max_new_tokens=1024 if kind == 'smoke' else 8192,
               methods=list(METHODS), configs={m: config(m, RECTIFIERS) for m in METHODS},
               rollout_config=config('dflash'), rectifiers=RECTIFIERS,
               checkpoint_provenance='Frozen development-trained checkpoints; their debug metrics are not formal results.',
               seed=0, environment=dict(controller=CONTROLLERS[bench], worker=str(PYTHON.relative_to(ROOT))),
               budget=dict(gpu_count=1, project_gpu_limit=5, candidate_tasks=len(selected),
                           measured_requests=2 if kind == 'smoke' else 400, methods=5,
                           max_turns=2 if kind == 'smoke' else (50 if bench == 'osworld' else 64),
                           max_new_tokens=1024 if kind == 'smoke' else 8192,
                           wall_clock_limit=None, request_timeout=3600, retries=0),
               acceptance='Collect 50 eligible tasks, or fail with preserved shortage; all paired measurements succeed, '
               'finite weighted metrics and complete summaries. BF16 mismatches are counted, not silently discarded.',
               metric_definition='Each midpoint weighs T/8 turns. Accepted length = weighted accepted draft tokens / '
               'cycles. Decode speedup = weighted AR seconds / method seconds. Also report per-token speedup, '
               'end-to-end speedup and token equality. No success/performance based filtering.',
               source_hashes=sources())
    write(out / 'worker.json', run['rollout_config'], exclusive=True)
    runs.seal(out, run, [ROOT / CONTROLLERS[bench], '-B', '-u', __file__, 'execute', '--run-dir', out])
    return out


def prepare():
    out, run = runs.archive('formal', 'gemma-main-pipeline', 'profile')
    directory(out / 'results', '# results\n\nstate.json tracks smoke gates, active jobs and formal runs. '
              'CPU checks and the final cross-benchmark table also live here.')
    jobs = {kind: [str(make_job(out, b, kind)) for b in BENCHES] for kind in ('smoke', 'formal')}
    run.update(purpose='Smoke-gated Gemma own-history main tables: four benchmarks, 50 held-out long trajectories '
               'each, 8 midpoint turns, AR and two drafters with/without complete ReTurn.', plan=PLAN,
               jobs=jobs, gpu_pool=[4, 0, 1, 2, 3], source_hashes=sources(),
               budget=dict(project_gpu_limit=5, active_benchmark_jobs=4, formal_tasks=200,
                           formal_requests=1600, formal_measurements=8000, wall_clock_limit=None, retries=0),
               acceptance='All four smoke pipelines pass before any formal job starts; all formal jobs complete.',
               seed=0, code_version=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    runs.seal(out, run, ['/usr/bin/python3', '-B', '-u', __file__, 'coordinate', '--run-dir', out])
    runs.launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], jobs=jobs)))


def coordinate(out):
    run = read(out / 'run.json')
    state = dict(at=now(), phase='smoke', jobs=run['jobs'], launched={}, done=[])
    code, error = 1, None
    try:
        check_sources(run)
        for phase in ('smoke', 'formal'):
            state['phase'] = phase
            pending, active = [], {}
            # A coordinator restart never relaunches or overwrites a child.
            for path in run['jobs'][phase]:
                job = read(Path(path) / 'run.json')
                status = Path(job['logs']['status'])
                if status.exists():
                    if 'exit_code=0\n' not in status.read_text() or not read(Path(path) / 'summary.json').get('check_passed'):
                        raise RuntimeError('Previously failed child requires diagnosis: ' + path)
                    state['done'].append(path)
                elif subprocess.run(['tmux', 'has-session', '-t', '=' + job['tmux_session']], capture_output=True).returncode == 0:
                    active[path] = assigned_gpus(job)
                else:
                    pending.append(path)
            while pending or active:
                for path, gpu in list(active.items()):
                    job = read(Path(path) / 'run.json')
                    status = Path(job['logs']['status'])
                    if status.exists():
                        summary = read(Path(path) / 'summary.json')
                        if 'exit_code=0\n' not in status.read_text() or not summary.get('check_passed'):
                            raise RuntimeError(f'{phase} failed: {path}; see its summary and logs')
                        state['done'].append(path); del active[path]
                    elif subprocess.run(['tmux', 'has-session', '-t', '=' + job['tmux_session']],
                                        capture_output=True).returncode:
                        raise RuntimeError('Job vanished without exit status: ' + path)
                table = gpu_table()
                used = {g for group in active.values() for g in group} | active_project_gpus(table)
                free = [g for g in run['gpu_pool'] if g not in used and table[g]['memory'] < 500]
                # The pool contains only five physical GPUs. Busy GPUs, including the Qwen jobs, are left alone.
                for group in allocation_groups(run, free):
                    if not pending:
                        break
                    path = pending.pop(0); job = read(Path(path) / 'run.json')
                    job.update(gpu=group[0], gpu_uuid=table[group[0]]['uuid'], gpu_indices=group,
                               gpu_uuids=[table[g]['uuid'] for g in group], assigned_at=now(), run_stage=phase)
                    write(Path(path) / 'run.json', job)
                    launch_job(Path(path), job)
                    active[path] = group; state['launched'][path] = dict(gpus=group, at=now())
                    print(now(), 'launched', phase, path, 'GPUs', group, flush=True)
                state.update(at=now(), pending=pending, active=active,
                             protected_gpus=sorted(used),
                             memory_mib={str(g): table[g]['memory'] for g in run['gpu_pool']})
                write(out / 'results/state.json', state)
                print(now(), 'monitor', phase, len(pending), 'pending', len(active), 'active',
                      'free_threshold_mib=500 interval_s=30', state['memory_mib'], flush=True)
                if pending or active:
                    time.sleep(30)
        tables = {read(Path(p) / 'run.json')['benchmark']: read(Path(p) / 'results/main-table.json')
                  for p in run['jobs']['formal']}
        write(out / 'results/main-table.json', tables, exclusive=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
        state.update(at=now(), error=error)
        write(out / 'results/state.json', state)
    return finish(out, code, error=error, children=run['jobs'],
                  note='A failure stops new launches; already-active independent benchmark jobs retain their own sessions.')


def collect(out, run):
    from sdbench.client import StreamWorkerClient, WorkerResponseError
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    tasks, attempted = [], []
    if (out / 'results/data.json').exists():
        # A measurement-stage restart must not regenerate or overwrite its frozen histories.
        return
    data_base = directory(ROOT / 'outputs/data' / (run['benchmark'] + '-gemma4'),
                          '# Gemma 4 ' + run['benchmark'] + '\n\nDated versions hold frozen Gemma-generated '
                          'histories. Each version has a manifest and task files; screenshots remain in source episodes.')
    data = directory(data_base / out.name, '# ' + out.name + '\n\n[manifest.json](manifest.json) records the '
                     'source run and model; [tasks](tasks/README.md) holds complete histories without future replies.')
    directory(data / 'tasks', '# tasks\n\nOne JSONL per collected task, one full-history request and its source output per turn.')
    append_once(data_base / 'README.md', f'- [{out.name}]({out.name}/README.md): {run["run_type"]}, source {out.name}.')
    append_once(ROOT / 'outputs/data/README.md', f'- [{data_base.name}]({data_base.name}/README.md): Gemma 4 own-history versions.')
    if (data / 'manifest.json').exists():
        previous = read(data / 'manifest.json')
        if previous['run_type'] != run['run_type']:
            raise ValueError('Cannot resume data from a different run type')
        attempted = previous['tasks']
        for t in attempted:
            if digest(t['task_file']) != t['task_file_sha256']:
                raise ValueError('Previously frozen task changed: ' + t['task_id'])
        tasks = [t for t in attempted if t['eligible']]
    completed = {t['task_id'] for t in attempted}
    unfinished = {s['task_id'] for s in run['samples'] if s['task_id'] not in completed
                  and (out / 'episodes' / s['task_id']).exists()}
    replay = saved_prefixes(out, unfinished)
    suffix = run.get('output_suffix', '')
    print(now(), 'resume', len(completed), 'finished tasks', len(replay), 'cached prefix replies', flush=True)
    with StreamWorkerClient(python=PYTHON, config=out / 'worker.json', gpu_uuid=run['gpu_uuid'], cwd=ROOT,
                            gpu_uuids=run.get('gpu_uuids') if len(run.get('gpu_uuids', [])) == 2 else None,
                            request_timeout=run['budget']['request_timeout'], shutdown_timeout=60,
                            log_path=prefix + '.rollout.worker.log',
                            output_path=out / 'results' / ('rollout' + suffix + '.jsonl')) as worker:
        for sample in run['samples']:
            if sample['task_id'] in completed:
                continue
            records = {}

            def infer(request):
                if request['request_id'] in replay:
                    record, origin = replay[request['request_id']]
                    if content_request(request) != content_request(record['response']['request']):
                        raise ValueError('Reconstructed history/image differs at ' + request['request_id'])
                    records[request['request_id']] = record
                    with (out / 'results' / ('replayed-prefix' + suffix + '.jsonl')).open('a') as f:
                        f.write(json.dumps(dict(request_id=request['request_id'], source_trace=origin,
                                               checked='normalized text, generation and image sha256')) + '\n')
                    return record
                try:
                    record = worker.send(request)
                except WorkerResponseError as exc:
                    # Existing episode controllers distinguish a context stop from an infrastructure failure.
                    if 'exceeds configured context budget' in str(exc):
                        raise WorkerResponseError('exceeds max_context_tokens: ' + str(exc), record=exc.record) from exc
                    raise
                records[request['request_id']] = record
                return record

            def progress(**info):
                write(out / 'results/live.json', dict(at=now(), stage='rollout', eligible=len(tasks),
                                                     attempted=len(attempted), current=info))
                if info.get('stage') == 'generated':
                    print(now(), 'rollout', sample['task_id'], info.get('turn'), info.get('termination'), flush=True)

            ep = out / 'episodes' / sample['task_id']
            if ep.exists():
                # Keep original image paths valid: create a separate reconstruction, never move the old directory.
                ep = ep.with_name(ep.name + '.resume-' + run['launch_id'])
            kwargs = dict(max_turns=run['max_turns'], max_new_tokens=run['max_new_tokens'], progress=progress)
            if run['benchmark'] == 'osworld':
                from sdbench.osworld_replay import run_episode
                result = run_episode(sample, infer, ep, **kwargs)
            elif run['benchmark'] == 'sokoban':
                from sdbench.sokoban_agent import run_episode
                result = run_episode(sample, infer, ep, **kwargs)
            else:
                from sdbench.stage2_balrog import run_episode
                result = run_episode(sample=sample, infer=infer, output_dir=ep, run_tag=out.name,
                                     run_type=run['run_type'], method='dflash', repeat_final_lines=True, **kwargs)
            lines = []
            for q in (json.loads(line) for line in (ep / 'requests.jsonl').read_text().splitlines()):
                if q['request_id'] not in records:
                    continue
                r = records[q['request_id']]['response']
                q.pop('cache_namespace', None)
                lines.append(dict(source_request_id=q['request_id'], conditions=dict(full_history=q),
                                  source_output=dict(token_ids=r['output_token_ids'], text=r['output_text'],
                                                     stop_reason=r['stop_reason'])))
            dest = data / 'tasks' / (sample['task_id'] + '.jsonl')
            with dest.open('x') as f:
                for row in lines:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            task = dict(task_id=sample['task_id'], benchmark=run['benchmark'], rank=len(attempted),
                        turns=len(lines), task_file=str(dest), task_file_sha256=digest(dest),
                        source_episode=str(ep / 'summary.json'), source_summary=result['summary'],
                        eligible=len(lines) >= run['minimum_turns'], generation_launch_id=run['launch_id'],
                        cached_prefix_replies=sum(q in replay for q in records),
                        cached_prefix_sources=sorted({replay[q][1] for q in records if q in replay}))
            attempted.append(task)
            if task['eligible']:
                tasks.append(task)
            manifest = dict(run_type=run['run_type'], source_run=str(out), model='gemma4-12b',
                            worker=run['rollout_config'], tasks=attempted, selected_tasks=[t['task_id'] for t in tasks],
                            eligible=len(tasks), wanted=run['wanted_tasks'], created_at=now(),
                            launch_id=run['launch_id'], previous_launches=run.get('launches', []),
                            preserved_manifests=run.get('preserved_manifests', []),
                            worker_scope='Current launch; earlier complete tasks retain the configuration in '
                            'preserved_manifests. Cached prefixes are identified per task and in the replay audit.',
                            note='Gemma BF16 greedy replies via plain DFlash; no borrowed historical replies. '
                            'OSWorld observations still follow the recorded UI-TARS trajectory.')
            write(data / 'manifest.json', manifest)
            print(now(), 'episode_done', sample['task_id'], len(lines), 'turns', len(tasks), 'eligible', flush=True)
            if len(tasks) >= run['wanted_tasks']:
                break
    if len(tasks) != run['wanted_tasks']:
        raise RuntimeError(f'Fixed candidate budget exhausted: {len(tasks)}/{run["wanted_tasks"]} eligible trajectories; '
                           f'{len(attempted)} attempted; see {data / "manifest.json"}. No automatic budget expansion.')
    requests = []
    for task in tasks:
        n = min(task['turns'], run['trajectory_samples'])
        for stratum, turn in enumerate(trajectory_turns(task['turns'], n)):
            requests.append(dict(task_id=task['task_id'], task_file=task['task_file'], task_file_sha256=task['task_file_sha256'],
                                 benchmark=run['benchmark'], turn=turn, stratum=stratum, weight=task['turns'] / n))
    write(out / 'results/requests.json', requests, exclusive=True)
    write(out / 'results/data.json', dict(manifest=str(data / 'manifest.json'), tasks=len(tasks),
                                         attempted=len(attempted), requests=len(requests)), exclusive=True)


def summarize_records(requests, records, methods=METHODS):
    by = {}
    for r in records:
        key = (r['task_id'], r['turn'], r['method'])
        if key in by:
            raise ValueError('Duplicate measurement: ' + str(key))
        by[key] = r
    expected = {(r['task_id'], r['turn'], m) for r in requests for m in methods}
    if set(by) != expected or any('error' in r for r in records):
        raise ValueError('Incomplete/failed paired measurements; no partial main table published')
    table = {}
    for m in methods:
        rows = [by[r['task_id'], r['turn'], m] for r in requests]
        ar = [by[r['task_id'], r['turn'], 'ar'] for r in requests]
        def total(rs, field):
            return math.fsum(q['weight'] * field(r) for q, r in zip(requests, rs))
        dec = total(rows, lambda r: r['timings']['decode_seconds'])
        adec = total(ar, lambda r: r['timings']['decode_seconds'])
        tok, atok = (total(rs, lambda r: len(r['tokens'])) for rs in (rows, ar))
        cycles = total(rows, lambda r: r['verification_cycles'])
        e2e = total(rows, lambda r: r['timings']['prefill_seconds'] + r['timings']['decode_seconds'])
        ae2e = total(ar, lambda r: r['timings']['prefill_seconds'] + r['timings']['decode_seconds'])
        if not all(math.isfinite(x) and x > 0 for x in (dec, adec, tok, atok, e2e, ae2e)):
            raise ValueError('Nonfinite or empty timing/output totals: ' + m)
        table[m] = dict(tasks=len({q['task_id'] for q in requests}), requests=len(requests),
                        accepted_length=total(rows, lambda r: r['accepted']) / cycles if cycles else None,
                        decode_speedup=adec / dec, per_token_decode_speedup=(adec / atok) / (dec / tok),
                        e2e_speedup=ae2e / e2e,
                        equal_to_ar=sum(a['tokens'] == r['tokens'] and a['stop_reason'] == r['stop_reason']
                                        for a, r in zip(ar, rows)),
                        weighted_output_tokens=tok, weighted_decode_seconds=dec)
    return table


def measure(out):
    run = read(out / 'run.json'); check_sources(run)
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(run.get('gpu_uuids') or [run['gpu_uuid']])
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    from sdbench.backends.gemma import GemmaBackend
    requests = read(out / 'results/requests.json')
    frozen = {}
    for q in requests:
        if q['task_file'] not in frozen:
            if digest(q['task_file']) != q['task_file_sha256']:
                raise ValueError('Frozen task changed: ' + q['task_file'])
            frozen[q['task_file']] = [json.loads(l) for l in Path(q['task_file']).read_text().splitlines()]
    def request(q, limit):
        r = frozen[q['task_file']][q['turn']]['conditions']['full_history']
        assert r['task_id'] == q['task_id'] and r['turn_id'] == q['turn']
        return dict(r, generation=dict(max_new_tokens=limit, temperature=0., repetition_penalty=1.))
    base = GemmaBackend(run['configs']['eagle3'])
    backends = {m: base if m == 'eagle3' else base.sibling(run['configs'][m]) for m in METHODS}
    for m in METHODS:
        warm = request(requests[0], 16)
        backends[m].generate(dict(warm, request_id=warm['request_id'] + ':warmup-' + m))
        backends[m].release_idle_resources()
    records = []
    with (out / 'results/measurements.jsonl').open('x') as stream:
        for i, q in enumerate(requests):
            offset = i % len(METHODS)
            for pos, m in enumerate(METHODS[offset:] + METHODS[:offset]):
                response, _ = backends[m].generate(request(q, run['max_new_tokens']))
                metrics = response['metrics']
                r = dict(**q, method=m, order=pos, tokens=response['output_token_ids'], stop_reason=response['stop_reason'],
                         timings=response['timings'], accepted=metrics['accepted_committed'],
                         verification_cycles=metrics['verification_cycle_count'],
                         input_tokens=response['metadata']['input_token_count'],
                         draft_context=response['metadata']['comparison'].get('draft_context'))
                # Evidence and printing remain outside the CUDA-event timing intervals.
                records.append(r); stream.write(json.dumps(r) + '\n'); stream.flush()
                backends[m].release_idle_resources()
                write(out / 'results/live.json', dict(at=now(), stage='measurement', completed=len(records),
                                                      planned=len(requests) * len(METHODS), task=q['task_id'], method=m))
                print(now(), 'measure', len(records), '/', len(requests) * len(METHODS), q['task_id'], q['turn'], m, flush=True)
    table = summarize_records(requests, records)
    write(out / 'results/main-table.json', dict(run_type=run['run_type'], run_tag=out.name,
                                               metrics=table, raw_results='measurements.jsonl'), exclusive=True)
    return 0


def execute(out):
    run = read(out / 'run.json'); code, error = 1, None
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    try:
        check_sources(run)
        print(now(), 'starting', run['benchmark'], 'GPU', run['gpu'], run['gpu_uuid'],
              'budget', json.dumps(run['budget']), 'outputs', out, flush=True)
        collect(out, run)
        subprocess.run([str(PYTHON), '-B', '-u', __file__, 'measure', '--run-dir', str(out)], check=True, cwd=ROOT)
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    fields = dict(error=error, raw_results=str(out / 'results'),
                  data=read(out / 'results/data.json') if (out / 'results/data.json').exists() else None,
                  main_table=read(out / 'results/main-table.json') if (out / 'results/main-table.json').exists() else None)
    return finish(out, code, **fields)


def renew_launch(out, run, reason):
    """Keep the RUN_TAG, old logs, old configurations and summaries; allocate a new launch prefix."""
    old = read(out / 'run.json')
    if subprocess.run(['tmux', 'has-session', '-t', '=' + old['tmux_session']], capture_output=True).returncode == 0:
        raise RuntimeError('Run still active: ' + old['tmux_session'])
    write(out / 'results' / ('run.' + old['launch_id'] + '.json'), old, exclusive=True)
    write(out / 'results' / ('summary.' + old['launch_id'] + '.json'), read(out / 'summary.json'), exclusive=True)
    if (out / 'worker.json').exists():
        write(out / 'results' / ('worker.' + old['launch_id'] + '.json'), read(out / 'worker.json'), exclusive=True)
    launch_id = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    log_prefix = Path(old['logs']['launcher']).parent / (out.name + '.' + launch_id)
    run.setdefault('launches', []).append(dict(launch_id=old['launch_id'], logs=old['logs'],
        tmux_session=old['tmux_session'], archived_run='results/run.' + old['launch_id'] + '.json',
        archived_summary='results/summary.' + old['launch_id'] + '.json', reason=reason))
    run.update(launch_id=launch_id, output_suffix='.' + launch_id, launcher_script='launch-' + launch_id + '.sh',
               tmux_session='method-' + out.name + '-' + launch_id[-6:], source_hashes=sources(),
               logs=dict(launcher=str(log_prefix) + '.launcher.log', status=str(log_prefix) + '.status'))
    script = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    environment = dict(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       TMPDIR=run['tmp_dir'], MPLCONFIGDIR=run['tmp_dir'] + '/matplotlib',
                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    script += ''.join('export ' + k + '=' + shlex.quote(v) + '\n' for k, v in environment.items())
    script += 'exec bash scripts/launch_job.sh ' + shlex.join([out.name, run['logs']['status'], *run['command']])
    script += ' > ' + shlex.quote(run['logs']['launcher']) + ' 2>&1\n'
    with (out / run['launcher_script']).open('x') as f:
        f.write(script)
    write(out / 'run.json', run)
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='prepared', check_passed=False,
                                    exit_code=None, logs=run['logs'], reason=reason))
    append_once(ROOT / 'outputs/README.md', f'- `{out.name}` resumed {launch_id}: {reason}. '
                f'[run]({out.relative_to(ROOT / "outputs")}/run.json), '
                f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
                f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')


def validate_recovery_records(records):
    expected = {('balrog-failed', 'dflash'), ('sokoban-failed', 'dflash')}
    expected |= {(name, m) for name in ('crafter-failed', 'near-limit-synthetic') for m in METHODS}
    actual = [(r['name'], r['method']) for r in records]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Long-request smoke has incomplete or duplicate records')
    for r in records:
        response = r['response']
        if response['status'] != 'ok' or not response['output_token_ids']:
            raise ValueError('Long-request smoke has a failed/empty response')
        if not all(math.isfinite(v) and v > 0 for v in response['timings'].values()):
            raise ValueError('Long-request smoke has nonfinite/empty timing')
        if r['name'] == 'near-limit-synthetic' and not 56000 <= response['metadata']['input_token_count'] <= 57344:
            raise ValueError('Capacity probe did not cover the planned long prompt')
    return dict(records=len(records), max_input_tokens=max(r['response']['metadata']['input_token_count'] for r in records),
                peak_allocated_bytes=[max(r['peak_allocated_bytes'][g] for r in records) for g in (0, 1)])


def resume(parent, smoke):
    parent, smoke = parent.resolve(), smoke.resolve()
    gate, report = read(smoke / 'run.json'), read(smoke / 'summary.json')
    if not report.get('check_passed') or report.get('exit_code') != 0:
        raise ValueError('Long-request paired smoke has not passed')
    if 'exit_code=0\n' not in Path(gate['logs']['status']).read_text():
        raise ValueError('Smoke launcher status does not confirm success')
    for path, sha in gate['source_hashes'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Smoke execution code changed: ' + path)
    validation = validate_recovery_records([json.loads(line) for line in (smoke / 'results/records.jsonl').open()])
    run = read(parent / 'run.json')
    # Check every child before changing any run metadata.
    for value in [str(parent), *run['jobs']['formal']]:
        out = Path(value); job = read(out / 'run.json')
        if job['run_type'] != 'formal':
            raise ValueError('Recovery is only for the original formal runs')
        if subprocess.run(['tmux', 'has-session', '-t', '=' + job['tmux_session']], capture_output=True).returncode == 0:
            raise RuntimeError('Run still active: ' + job['tmux_session'])
        if (out / 'results/measurements.jsonl').exists():
            raise ValueError('Timing records exist: do not mix single/pair measurements in one table')
        if out != parent and {m: dict(c, target_split_layer=24) for m, c in job['configs'].items()} != gate['configs']:
            raise ValueError('Formal configurations differ from the paired smoke')
        for path in RECTIFIERS.values():
            if digest(ROOT / path) != job['source_hashes'][path]:
                raise ValueError('Frozen rectifier changed: ' + path)
    reason = 'Recover single-GPU long-prefill OOM with 24/24 target split; retain completed formal histories and '
    reason += 'replay verified cached prefixes of interrupted tasks. Paired long-request smoke: ' + smoke.name
    for value in run['jobs']['formal']:
        out = Path(value); job = read(out / 'run.json')
        job.update(gpu=None, gpu_uuid=None, gpu_indices=[], gpu_uuids=[], resume_smoke=str(smoke),
                   rollout_config=dict(job['rollout_config'], target_split_layer=24),
                   configs={m: dict(c, target_split_layer=24) for m, c in job['configs'].items()})
        job['budget']['gpu_count'] = 2
        data = ROOT / 'outputs/data' / (job['benchmark'] + '-gemma4') / out.name
        if (data / 'manifest.json').exists():
            snapshot = data / ('manifest.' + job['launch_id'] + '.json')
            write(snapshot, read(data / 'manifest.json'), exclusive=True)
            job.setdefault('preserved_manifests', []).append(dict(path=str(snapshot), sha256=digest(snapshot)))
        renew_launch(out, job, reason)
        write(out / 'worker.json', job['rollout_config'])
    run['prior_smokes'] = run['jobs']['smoke']
    run['jobs']['smoke'] = [str(smoke)]
    run.update(gpus_per_job=2, gpu_pool=[2, 3, 0, 1, 4], gpu_pair_candidates=[[2, 3], [0, 1]])
    run['recovery_validation'] = dict(smoke=str(smoke), at=now(), **validation)
    run['budget'].update(active_benchmark_jobs=2, gpus_per_benchmark=2)
    renew_launch(parent, run, reason)
    launch_job(parent, run)
    print(json.dumps(dict(run_dir=str(parent), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'coordinate', 'execute', 'measure', 'resume'])
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--smoke', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'resume':
        resume(args.run_dir, args.smoke)
    else:
        raise SystemExit(globals()[args.action](args.run_dir))
