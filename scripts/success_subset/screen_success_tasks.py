#!/usr/bin/env python3
"""Bounded DFlash task screening, followed by AR/EAGLE checks on a frozen subset."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.alfworld.alfworld_formal import METHODS, TERMINAL, read, episode as alf_episode, merge_metrics
from scripts.alfworld.alfworld_text import TASK_TYPES
from scripts.alfworld.run_alfworld_formal import FormalWorker, initialize_sample as initialize_alf
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction.reproduce_balrog_parallel import pair_devices, cleanup_owned_workers
from sdbench.balrog_formal import GAMES, aggregate, run_episode as bal_episode
from sdbench.formal_run import _signals
from sdbench.client import WorkerResponseError
from scripts.success_subset.summarize_agent_results import SOURCES

TOPIC = 'success-conditioned-agent'
SCRIPT = Path(__file__).resolve()
SEED = 20261025
PYTHONS = {'balrog': ROOT / 'envs/balrog-games/bin/python',
           'alfworld': ROOT / 'envs/alfworld-text/bin/python'}
ALF_SMOKE = ROOT / 'outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9'


def source_hashes():
    names = ['screen_success_tasks.py', 'summarize_agent_results.py', 'alfworld_runs.py',
             'alfworld_formal.py', 'alfworld_text.py', 'run_alfworld_formal.py', 'screening_recovery.py', 'resume_success_screen.py']
    return {**base.source_hashes(ROOT), **{f'scripts/{p}': digest(ROOT / 'scripts' / p) for p in names}}


def archive(run_type, label):
    tag = datetime.now().strftime('%Y%m%d-%H%M%S-') + label + '-' + uuid.uuid4().hex[:6]
    topic = directory(ROOT / 'outputs/experiments' / run_type / TOPIC,
        '# Success-conditioned Agent studies\n\nDated runs contain frozen candidates, original outcome references, '
        'screening/verification results, summary.json and run.json. Screening is a model-conditioned analysis; '
        'it is separate from the original unbiased benchmark. Each run has its own README.')
    append_once(topic.parent / 'README.md', f'- [{TOPIC}]({TOPIC}/README.md): bounded task screening and conditional performance comparisons.')
    out = topic / tag
    out.mkdir()
    logs = directory(ROOT / 'outputs/logs/eval' / run_type,
                     '# Evaluation logs\n\nRUN_TAG.LAUNCH_ID identifies each launch; raw logs and final status are retained.')
    launch = datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch)
    return out, {'run_tag': tag, 'run_type': run_type, 'created_at': now(), 'launch_id': launch,
        'tmux_session': 'screen-' + tag,
        'logs': {'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'}}


def seal_launcher(out, run, command):
    run['command'] = list(map(str, command))
    write(out / 'run.json', run, exclusive=True)
    write(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': run['run_type'],
        'state': 'prepared', 'exit_code': None, 'logs': run['logs']}, exclusive=True)
    tmp = directory(ROOT / 'outputs/tmp' / run['run_type'] / out.name,
                    '# Screening scratch\n\nNative environment and plotting caches only; persistent evidence is in the experiment directory.')
    env = {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'TMPDIR': str(tmp), 'MPLCONFIGDIR': str(tmp / 'matplotlib'),
           'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy'}
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    launcher += ''.join('export ' + k + '=' + shlex.quote(v) + '\n' for k, v in env.items())
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([run['run_tag'], run['logs']['status'], *run['command']])
    launcher += ' > ' + shlex.quote(run['logs']['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    (out / 'README.md').write_text('# ' + out.name + '\n\n' + run['purpose'] + '\n\n'
        '[Run](run.json) freezes scope, budget, command and logs. [Summary](summary.json) gives current/final status. '
        '[Launcher](launch.sh) executes the frozen command. Additional inputs are named by benchmark. '
        'Results are linked here when preparation completes.\n')
    append_once(out.parent / 'README.md', f'- [{out.name}]({out.name}/README.md): {run["purpose"]}')
    rel = out.relative_to(ROOT / 'outputs')
    append_once(ROOT / 'outputs/README.md', f'### {run["run_type"]}: success-conditioned Agent `{out.name}`\n\n'
        f'{run["purpose"]} [run]({rel}/run.json), [summary]({rel}/summary.json), '
        f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')


def baseline():
    answer = {}
    for bench, source in SOURCES.items():
        run, summary = read(source / 'run.json'), read(source / 'summary.json')
        status = Path(run['logs']['status']).read_text()
        if summary.get('exit_code') != 0 or summary['completed_episodes'] != 300 or 'exit_code=0\n' not in status:
            raise ValueError('Source experiment is not complete: ' + bench)
        records = {}
        for p in (source / 'results/episodes').glob('*/*/episode-summary.json'):
            s = read(p)
            records[(s['method'], s['task_id'])] = (s, p)
        samples = ([json.loads(x) for x in (source / 'samples.jsonl').read_text().splitlines()]
                   if bench == 'balrog' else read(source / 'samples.json'))
        selected = []
        for sample in samples:
            group = {m: records[(m, sample['task_id'])] for m in METHODS}
            if all(s['success'] and s['termination'] == 'environment_terminated' for s, p in group.values()):
                selected.append({'sample': sample, 'origin': 'inherited_formal', 'methods': {
                    m: {'summary': s, 'path': str(p), 'sha256': digest(p)} for m, (s, p) in group.items()}})
        answer[bench] = {'source': str(source), 'run': run, 'summary_sha256': digest(source / 'summary.json'),
                         'samples': samples, 'successes': selected}
    assert len(answer['balrog']['successes']) == 25 and len(answer['alfworld']['successes']) == 56
    return answer


def candidates(old):
    bal = []
    used = {s['seed'] for s in old['balrog']['samples']} | {42, 43, 44, 4242}
    for index in range(60):
        for game in GAMES:
            nonce = 0
            while True:
                seed = int(hashlib.sha256(f'{SEED}:screen:{game}:{index}:{nonce}'.encode()).hexdigest()[:8], 16) % (2**31)
                if seed not in used:
                    break
                nonce += 1
            used.add(seed)
            bal.append({'task_id': f'{game}-screen-{index + 1:03d}-s{seed}', 'game': game,
                        'seed': seed, 'split': 'procedural_new_seed', 'candidate_rank': len(bal)})
    dataset = Path(old['alfworld']['run']['dataset'])
    manifest = read(dataset / 'manifest.json')
    excluded = {s['gamefile_relative'] for s in old['alfworld']['samples']}
    alf = []
    for split in ('valid_unseen', 'valid_seen'):
        groups = {t: [] for t in TASK_TYPES}
        for name in manifest['games']:
            parts = Path(name).parts
            if split not in parts or name in excluded:
                continue
            kind = next((t for t in TASK_TYPES if any(p.startswith(t + '-') for p in parts)), None)
            if kind is None or 'movable' in name or 'Sliced' in name or read(dataset / name).get('solvable') is not True:
                continue
            if digest(dataset / name) != manifest['files'][name]['sha256']:
                raise ValueError('Changed source game: ' + name)
            groups[kind].append(name)
        for paths in groups.values():
            paths.sort(key=lambda p: hashlib.sha256(f'{SEED}:{p}'.encode()).hexdigest())
        for index in range(max(map(len, groups.values()))):
            for kind, paths in groups.items():
                if index < len(paths):
                    name = paths[index]
                    alf.append({'task_id': 'alfworld-' + hashlib.sha256(name.encode()).hexdigest()[:16],
                        'task_type': kind, 'split': split, 'seed': 20261024,
                        'gamefile': str(dataset / name), 'gamefile_relative': name,
                        'gamefile_sha256': manifest['files'][name]['sha256'], 'candidate_rank': len(alf)})
    assert Counter(s['split'] for s in alf) == {'valid_unseen': 34, 'valid_seen': 140}
    assert len(bal) == 300 and len({s['task_id'] for s in bal + alf}) == 474
    return {'balrog': bal, 'alfworld': alf}


def initial_state(pools, inherited_counts, target=100):
    return {'benchmarks': {b: {'pool_ids': [s['task_id'] for s in pool], 'inherited_count': inherited_counts[b],
        'target': target, 'screen': {}, 'selected_new': None, 'selection_reason': None,
        'verify': {'ar': {}, 'eagle3': {}}} for b, pool in pools.items()}}


def refresh_selection(state):
    """Freeze by candidate rank, never by fastest completion order."""
    for b in state['benchmarks'].values():
        if b['selected_new'] is not None:
            continue
        needed = b['target'] - b['inherited_count']
        successes = [t for t in b['pool_ids'] if b['screen'].get(t, {}).get('status') == 'completed'
                     and b['screen'][t]['success']]
        if len(successes) >= needed:
            cutoff = b['pool_ids'].index(successes[needed - 1]) if needed else -1
            if all(b['screen'].get(t, {}).get('status') == 'completed' for t in b['pool_ids'][:cutoff + 1]):
                b['selected_new'] = successes[:needed]
                b['selection_reason'] = 'target_reached'
        elif all(b['screen'].get(t, {}).get('status') == 'completed' for t in b['pool_ids']):
            b['selected_new'] = successes
            b['selection_reason'] = 'candidate_budget_exhausted'


def pending(state, bench, method):
    refresh_selection(state)
    b = state['benchmarks'][bench]
    if method == 'dflash':
        success_count = sum(v.get('status') == 'completed' and v.get('success', False) for v in b['screen'].values())
        if b['selected_new'] is not None or success_count >= b['target'] - b['inherited_count']:
            return []
        return [t for t in b['pool_ids'] if t not in b['screen']]
    if b['selected_new'] is None:
        return []
    return [t for t in b['selected_new'] if t not in b['verify'][method]]


@contextmanager
def locked_state(out):
    with (out / 'state.lock').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        value = read(out / 'scheduler-state.json')
        yield value
        write(out / 'scheduler-state.json', value)


def claim(out, bench, method, owner):
    with locked_state(out) as state:
        todo = pending(state, bench, method)
        if not todo:
            return None
        task = todo[0]
        b = state['benchmarks'][bench]
        table = b['screen'] if method == 'dflash' else b['verify'][method]
        table[task] = {'status': 'running', 'owner': owner, 'started_at': now()}
        return task


def finish(out, bench, method, task, owner, summary_path):
    ep = read(summary_path)
    if ep['termination'] not in TERMINAL | {'environment_step_limit', 'resource_exhausted'}:
        raise ValueError('Nonterminal screening result')
    with locked_state(out) as state:
        b = state['benchmarks'][bench]
        table = b['screen'] if method == 'dflash' else b['verify'][method]
        assert table[task]['owner'] == owner and table[task]['status'] == 'running'
        table[task].update(status='completed', success=bool(ep['success'] and ep['termination'] == 'environment_terminated'),
                           termination=ep['termination'], summary=str(summary_path), finished_at=now())
        refresh_selection(state)


def initialize_bal(value):
    sample, profiles = value
    from sdbench.balrog_games import open_game
    from sdbench.balrog_formal import observation_signature
    env, obs, _ = open_game(sample['game'], seed=sample['seed'], max_steps=64, profiles_path=profiles)
    try:
        return {**sample, 'initial_signature': observation_signature(obs)}
    finally:
        env.close()


def initialize(out, bench):
    run = read(out / 'run.json')
    pool = read(out / (bench + '-candidates.json'))
    prepared, excluded = [], []
    old = read(out / 'baseline.json')
    if bench == 'balrog':
        seen = {s['initial_signature'] for s in old[bench]['samples']}
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as executor:
            for sample in executor.map(initialize_bal, [(s, str(out / 'profiles.json')) for s in pool]):
                sig = sample['initial_signature']
                if sig in seen:
                    excluded.append({**sample, 'reason': 'duplicate_initial_observation'})
                    continue
                seen.add(sig)
                prepared.append(sample)
    else:
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as executor:
            prepared = list(executor.map(initialize_alf, [(s, run['dataset']) for s in pool]))
    write(out / (bench + '-samples.json'), prepared, exclusive=True)
    write(out / (bench + '-initialization.json'), {'samples': len(prepared), 'excluded': excluded,
        'samples_sha256': digest(out / (bench + '-samples.json')), 'model_calls': 0,
        'environment': base.controller_environment(), 'finished_at': now()}, exclusive=True)


def verify(out, run):
    for name, sha in run['source_hashes'].items():
        if digest(ROOT / name) != sha:
            raise ValueError('Frozen source changed: ' + name)
    for name, sha in run['input_hashes'].items():
        if digest(out / name) != sha:
            raise ValueError('Frozen input changed: ' + name)


class ScreeningWorker(FormalWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completed_requests = {}
        self.known_resource_error = False

    def send(self, request, recover=True):
        try:
            return super().send(request, recover=recover)
        except WorkerResponseError as error:
            if is_cuda_oom(error):
                self.known_resource_error = True
            raise

    def start(self):
        super().start()
        self.known_resource_error = False

    def close(self, failed=False):
        if self.client and self.known_resource_error and not failed:
            code = self.client.close(graceful=True)
            write(self.output.with_suffix('.status.json'), {'exit_code': code, 'finished_at': now(),
                'known_resource_error': True, 'policy': 'Worker protocol exit 1 is expected after an archived OOM response'}, exclusive=True)
            self.client = None
            if code not in (0, 1):
                raise RuntimeError('Unexpected worker shutdown after recorded OOM')
        else:
            super().close(failed=failed)

    def infer(self, request):
        record, elapsed, raw = self.send(request)
        self.completed_requests[request['request_id']] = (elapsed, raw)
        return record


def run_one(out, run, bench, method, sample, worker, progress):
    folder = out / 'results/episodes' / bench / method / sample['task_id']
    resume_from = run.get('continuation', {}).get('resume_from', {}).get('/'.join((bench, method, sample['task_id'])))
    if bench == 'alfworld':
        return alf_episode(output_dir=folder, run=run, sample=sample, method=method, worker=worker, progress=progress, resume_from=resume_from)
    first_retry = len(worker.retry_rows)
    config = read(out / 'balrog-config.json')
    config['profiles_path'] = str(out / 'profiles.json')
    class OutputReference:
        def __str__(self):
            return str(worker.output)
    try:
        return bal_episode(sample=sample, config=config, infer=worker.infer, output_dir=folder,
            run_tag=run['run_tag'], method=method, worker_output=OutputReference(), progress=progress,
            run_type=run['run_type'], resume_from=resume_from)
    finally:
        if (folder / 'responses.jsonl').exists():
            finalize_balrog_attempt(folder, worker, first_retry)


def finalize_balrog_attempt(folder, worker, first_retry):
    result = read(folder / 'episode-summary.json')
    # Preserve per-attempt request timing and raw-worker location after an OOM restart.
    rows = [json.loads(x) for x in (folder / 'responses.jsonl').read_text().splitlines()]
    for row in rows:
        if row['request_id'] in worker.completed_requests:
            elapsed, raw = worker.completed_requests.pop(row['request_id'])
            row.update(request_wall_seconds=elapsed, worker_output=raw,
                       request_tokens_per_second=(row.get('completion_tokens') or 0) / elapsed if elapsed else None)
    with (folder / 'responses.jsonl').open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    retries = worker.retry_rows[first_retry:]
    if retries:
        write(folder / 'retry-responses.json', retries, exclusive=True)
    result.update(metrics=aggregate(rows + retries), oom_restarts=len(retries),
                  request_wall_policy='Per-attempt request seconds; failed attempt costs retained separately; episode wall includes recovery')
    write(folder / 'episode-summary.json', result)
    return result


def is_cuda_oom(error):
    detail = (getattr(error, 'record', None) or {}).get('response', {}).get('error', {})
    message = str(detail.get('message', '')).lower()
    return isinstance(error, WorkerResponseError) and 'out of memory' in message and ('cuda' in message or 'outofmemoryerror' in str(detail).lower())


def classify_resource_failure(folder, *, evidence, extra_retries=()):
    """Retain an unevaluated capacity failure without scoring it as a model error."""
    result = read(folder / 'episode-summary.json')
    if result['termination'] not in ('infrastructure_error', 'interrupted'):
        raise ValueError('Resource classification requires an interrupted episode')
    if extra_retries:
        rows = [json.loads(x) for x in (folder / 'responses.jsonl').read_text().splitlines()]
        result['metrics'] = aggregate(rows + list(extra_retries))
        write(folder / 'retry-responses.json', list(extra_retries), exclusive=True)
    result.update(termination='resource_exhausted', success=False, task_outcome='not_evaluated_due_to_resource_limit',
                  resource_failure=evidence, updated_at=now())
    write(folder / 'episode-summary.json', result)
    return result


def group_execute(out, job_file):
    run, job = read(out / 'run.json'), read(job_file)
    verify(out, run)
    bench, method, index = job['benchmark'], job['method'], job['group']
    proof = read(out / (bench + '-initialization.json'))
    if digest(out / (bench + '-samples.json')) != proof['samples_sha256']:
        raise ValueError('Prepared sample changed')
    samples = {s['task_id']: s for s in read(out / (bench + '-samples.json'))}
    def progress(**values):
        write(out / f'live-group-{index}.json', {**values, 'benchmark': bench, 'group': index, 'job': job['key'], 'updated_at': now()})
    worker, code, error, completed = None, 1, None, []
    try:
        with _signals(0):
            task = claim(out, bench, method, job['key'])
            if task is not None:
                worker = ScreeningWorker(out, run, index, job, progress)
                worker.start()
                warmup = read(out / (bench + '-warmup.json'))
                warmup['request_id'] = run['run_tag'] + ':' + job['key'] + ':warmup'
                worker.send(warmup, recover=False)
            errors = resource_errors = 0
            while task is not None:
                retry_start = len(worker.retry_rows)
                try:
                    result = run_one(out, run, bench, method, samples[task], worker, progress)
                except WorkerResponseError as exc:
                    if not is_cuda_oom(exc):
                        raise
                    result = classify_resource_failure(out / 'results/episodes' / bench / method / task,
                        evidence={'reason': 'CUDA OOM persisted after fresh-worker retry or the cumulative retry budget was exhausted',
                                  'error_type': type(exc).__name__, 'request_id': (exc.record or {}).get('response', {}).get('request_id'),
                                  'worker_output': str(worker.output), 'failed_attempts_retained': True},
                        extra_retries=())
                finish(out, bench, method, task, job['key'], out / 'results/episodes' / bench / method / task / 'episode-summary.json')
                completed.append(task)
                errors = errors + 1 if result['termination'] == 'model_error' else 0
                resource_errors = resource_errors + 1 if result['termination'] == 'resource_exhausted' else 0
                if errors >= 3:
                    raise RuntimeError('Three consecutive model errors; diagnosis required')
                if resource_errors >= 3:
                    raise RuntimeError('Three consecutive capacity failures; diagnosis required')
                task = claim(out, bench, method, job['key'])
            if worker:
                worker.close()
                worker = None
            code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    finally:
        if worker:
            worker.close(failed=True)
        write(job_file.with_suffix('.status.json'), {'exit_code': code, 'error': error,
            'completed_task_ids': completed, 'finished_at': now()}, exclusive=True)
        progress(stage='completed' if code == 0 else 'failed', exit_code=code, error=error)
    return code


def report(out, run, phase, code=None, error=None):
    state, old = read(out / 'scheduler-state.json'), read(out / 'baseline.json')
    result = {'run_tag': run['run_tag'], 'run_type': run['run_type'], 'state': phase, 'exit_code': code,
        'updated_at': now(), 'logs': run['logs'], 'error': error, 'benchmarks': {},
        'selection_policy': run['selection_policy'], 'timing_scope': run['timing_scope'],
        'results': 'results/episodes', 'raw_worker_records': 'results/workers'}
    for bench, b in state['benchmarks'].items():
        samples = {s['task_id']: s for s in read(out / (bench + '-samples.json'))}
        done = [v for v in b['screen'].values() if v['status'] == 'completed']
        chosen = list(old[bench]['successes'])
        new = b['selected_new'] or []
        for task in new:
            sample = samples[task]
            methods = {}
            for method in METHODS:
                table = b['screen'] if method == 'dflash' else b['verify'][method]
                if table.get(task, {}).get('status') == 'completed':
                    path = Path(table[task]['summary'])
                    methods[method] = {'path': str(path), 'sha256': digest(path), 'summary': read(path)}
            chosen.append({'sample': sample, 'origin': 'dflash_screened', 'methods': methods})
        all_verified = sum(set(item['methods']) == set(METHODS) for item in chosen)
        all_success = sum(set(item['methods']) == set(METHODS) and all(
            v['summary']['success'] and v['summary']['termination'] == 'environment_terminated'
            for v in item['methods'].values()) for item in chosen)
        metrics = {}
        for split in sorted({i['sample'].get('split', 'procedural_seed') for i in chosen}):
            metrics[split] = {m: merge_metrics([i['methods'][m]['summary']['metrics'] for i in chosen
                if i['origin'] == 'dflash_screened' and i['sample'].get('split') == split and m in i['methods']]) for m in METHODS}
        result['benchmarks'][bench] = {'candidate_budget': run['budget']['candidates'][bench],
            'unique_eligible_candidates': len(b['pool_ids']), 'candidates_started': len(b['screen']),
            'candidates_completed': len(done), 'screen_successes': sum(v['success'] for v in done),
            'termination_counts': dict(Counter(v['termination'] for v in done)),
            'inherited_successes': b['inherited_count'], 'selected_new': len(new),
            'selected_total': len(chosen), 'selection_frozen': b['selected_new'] is not None,
            'selection_reason': b['selection_reason'], 'target_met': len(chosen) >= b['target'],
            'all_methods_verified': all_verified, 'all_methods_successful': all_success,
            'verification_completed': {m: sum(v['status'] == 'completed' for v in table.values()) for m, table in b['verify'].items()},
            'selected_by_split': dict(Counter(i['sample'].get('split', 'procedural_seed') for i in chosen)),
            'new_selected_metrics_by_split': metrics,
            'selection': f'results/selection/{bench}.json'}
        write(out / f'results/selection/{bench}.json', {'run_type': run['run_type'], 'benchmark': bench,
            'selection_frozen': b['selected_new'] is not None, 'policy': run['selection_policy'],
            'selected': chosen, 'updated_at': now()})
    write(out / 'summary.json', result)
    return result


def execute(out):
    run = read(out / 'run.json')
    code, error, active, handles = 1, None, {}, []
    write(out / 'started.json', {'pid': os.getpid(), 'started_at': now()}, exclusive=True)
    try:
        verify(out, run)
        with _signals(0):
            preparation = []
            for bench in (() if run.get('continuation') else SOURCES):
                path = run['logs']['launcher'].removesuffix('.launcher.log') + '.' + bench + '.prepare.log'
                handle = open(path, 'x', buffering=1); handles.append(handle)
                preparation.append(subprocess.Popen([str(PYTHONS[bench]), '-B', '-u', str(SCRIPT), 'initialize',
                    '--run-dir', str(out), '--benchmark', bench], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in preparation):
                if any(p.poll() not in (None, 0) for p in preparation):
                    raise RuntimeError('Initial-state preparation failed')
                write(out / 'live.json', {'stage': 'preparing_initial_states', 'updated_at': now()})
                time.sleep(2)
            if any(p.returncode != 0 for p in preparation):
                raise RuntimeError('Initial-state preparation failed')
            if run.get('continuation'):
                for path, sha in run['continuation']['source_snapshot'].items():
                    if digest(path) != sha:
                        raise ValueError('Source recovery evidence changed: ' + path)
                for bench in SOURCES:
                    if digest(out / (bench + '-samples.json')) != read(out / (bench + '-initialization.json'))['samples_sha256']:
                        raise ValueError('Inherited prepared samples changed')
            else:
                pools = {b: read(out / (b + '-samples.json')) for b in SOURCES}
                old = read(out / 'baseline.json')
                write(out / 'scheduler-state.json', initial_state(pools, {b: len(old[b]['successes']) for b in SOURCES}), exclusive=True)
            sequence = 0
            while True:
                for index, (proc, job_file) in list(active.items()):
                    if proc.poll() is not None:
                        status_path = job_file.with_suffix('.status.json')
                        if proc.returncode or not status_path.exists() or read(status_path)['exit_code']:
                            raise RuntimeError('Persistent GPU group failed: ' + str(job_file))
                        del active[index]
                for index in range(4):
                    if index in active:
                        continue
                    with locked_state(out) as state:
                        options = []
                        for bench in SOURCES:
                            for method in ('dflash', 'ar', 'eagle3'):
                                count = len(pending(state, bench, method))
                                peers = sum(read(j)['benchmark'] == bench and read(j)['method'] == method for p, j in active.values())
                                if count:
                                    weight = {'dflash': 1.0, 'ar': 2.5, 'eagle3': 1.2}[method] * (1.2 if bench == 'balrog' else 1)
                                    options.append((count * weight / (peers + 1), bench, method))
                    if not options:
                        continue
                    _, bench, method = max(options)
                    key = f'group-{index}-launch-{sequence:04d}-{bench}-{method}'
                    sequence += 1
                    job_file = out / 'results/jobs' / (key + '.json')
                    write(job_file, {'key': key, 'group': index, 'benchmark': bench, 'method': method,
                                    'created_at': now()}, exclusive=True)
                    path = run['logs']['launcher'].removesuffix('.launcher.log') + '.' + key + '.log'
                    handle = open(path, 'x', buffering=1); handles.append(handle)
                    command = [str(PYTHONS[bench]), '-B', '-u', str(SCRIPT), 'group', '--run-dir', str(out), '--job-file', str(job_file)]
                    proc = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                    active[index] = (proc, job_file)
                summary = report(out, run, 'running')
                write(out / 'live.json', {'stage': 'running', 'benchmarks': summary['benchmarks'],
                    'active_jobs': [{'pid': p.pid, **read(j)} for p, j in active.values()], 'updated_at': now()})
                if not active:
                    state = read(out / 'scheduler-state.json')
                    if all(b['selected_new'] is not None and all(
                        len(b['verify'][m]) == len(b['selected_new']) and all(v['status'] == 'completed' for v in b['verify'][m].values())
                        for m in ('ar', 'eagle3')) for b in state['benchmarks'].values()):
                        break
                    raise RuntimeError('Scheduler has incomplete work but no runnable job')
                time.sleep(5)
            code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    finally:
        for proc, job_file in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc, job_file in active.values():
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        for proc in locals().get('preparation', []):
            if proc.poll() is None:
                proc.terminate(); proc.wait(timeout=30)
        cleanup_owned_workers(out)
        for handle in handles:
            handle.close()
        if (out / 'scheduler-state.json').exists():
            summary = report(out, run, 'completed' if code == 0 else 'failed', code, error)
        else:
            summary = {'run_tag': run['run_tag'], 'run_type': run['run_type'], 'state': 'failed',
                       'exit_code': code, 'error': error, 'logs': run['logs']}
        summary['finished_at'] = now()
        write(out / 'summary.json', summary)
        write(out / 'live.json', {'stage': summary['state'], 'exit_code': code, 'finished_at': now(), 'error': error})
    return code


def check(out):
    run = read(out / 'run.json')
    checks = []
    code, error = 1, None
    try:
        old = baseline()
        pools = candidates(old)
        assert pools == candidates(old)
        assert all(s['seed'] not in {x['seed'] for x in old['balrog']['samples']} for s in pools['balrog'])
        checks.append('300 new BALROG seeds and 34 unseen + 140 seen ALFWorld games, deterministic and disjoint from original tasks')
        state = initial_state({'x': [{'task_id': str(i)} for i in range(6)]}, {'x': 0}, target=2)
        b = state['benchmarks']['x']
        assert pending(state, 'x', 'ar') == []
        b['screen'].update({'0': {'status': 'running'}, '1': {'status': 'completed', 'success': True},
                            '2': {'status': 'completed', 'success': True}})
        assert pending(state, 'x', 'dflash') == [] and b['selected_new'] is None
        b['screen']['0'] = {'status': 'completed', 'success': True}
        refresh_selection(state)
        assert b['selected_new'] == ['0', '1'] and pending(state, 'x', 'ar') == ['0', '1']
        assert pending(state, 'x', 'dflash') == []
        checks.append('First successful candidate ranks freeze only after earlier in-flight tasks finish; no fastest-completion selection')
        state = initial_state({'x': [{'task_id': str(i)} for i in range(3)]}, {'x': 0}, target=5)
        state['benchmarks']['x']['screen'] = {str(i): {'status': 'completed', 'success': i == 1} for i in range(3)}
        refresh_selection(state)
        assert state['benchmarks']['x']['selected_new'] == ['1']
        assert state['benchmarks']['x']['selection_reason'] == 'candidate_budget_exhausted'
        assert pending(state, 'x', 'eagle3') == ['1']
        checks.append('Finite pool exhaustion stops below target; failed candidates never enter AR/EAGLE verification')
        from concurrent.futures import ThreadPoolExecutor
        trial = directory(out / 'results', '# Scheduler smoke evidence\n\nSynthetic scheduler state and terminal fixture; no model calls or subdirectories.')
        write(trial / 'scheduler-state.json', initial_state({'x': [{'task_id': str(i)} for i in range(8)]}, {'x': 0}, target=8))
        with ThreadPoolExecutor(max_workers=4) as pool:
            claimed = list(pool.map(lambda i: claim(trial, 'x', 'dflash', f'worker-{i}'), range(8)))
        assert len(set(claimed)) == 8 and None not in claimed
        assert claim(trial, 'x', 'dflash', 'extra') is None
        checks.append('Concurrent claims are unique and cannot exceed the frozen candidate pool')
        # Confirm the exact generation/decoder settings already validated by existing GPU smoke.
        assert old['balrog']['run']['workers'] == old['alfworld']['run']['workers']
        assert all(w['target_split_layer'] == 16 and w['dtype'] == 'float32' for w in old['alfworld']['run']['workers'].values())
        smoke = read(ALF_SMOKE / 'summary.json')
        assert smoke['check_passed'] and smoke['exit_code'] == 0
        checks.append('Existing three-method GPU validation reused: unchanged FP32/16-32 workers and unchanged environment episode functions')
        write(out / 'candidate-audit.json', {'counts': {b: len(p) for b, p in pools.items()},
            'alfworld_splits': dict(Counter(s['split'] for s in pools['alfworld'])),
            'balrog_games': dict(Counter(s['game'] for s in pools['balrog'])),
            'inherited_successes': {b: len(v['successes']) for b, v in old.items()}})
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    write(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': 'smoke',
        'check_passed': code == 0, 'exit_code': code, 'state': 'completed' if code == 0 else 'failed',
        'source_hashes': run['source_hashes'], 'checks': checks, 'error': error,
        'model_calls': 0, 'logs': run['logs'], 'finished_at': now()})
    return code


def prepare(args):
    if args.mode == 'check-prepare':
        out, run = archive('smoke', 'success-screen-scheduler-check')
        run.update(purpose='Validate deterministic bounded one-method screening and selected-only verification scheduling',
            source_hashes=source_hashes(), budget={'model_calls': 0, 'gpu_count': 0, 'candidate_records': 474,
                                                'mock_claims': 9, 'automatic_retries': 0})
        seal_launcher(out, run, [sys.executable, '-B', '-u', SCRIPT, 'check', '--run-dir', out])
        code = subprocess.run(['bash', str(out / 'launch.sh')], cwd=ROOT).returncode
        print(json.dumps({'run_dir': str(out), 'exit_code': code}), flush=True)
        return code
    checked = read(args.check_summary)
    hashes = source_hashes()
    if not checked.get('check_passed') or checked.get('exit_code') != 0 or checked['source_hashes'] != hashes:
        raise ValueError('Current scheduler smoke is required')
    old = baseline()
    pools = candidates(old)
    out, run = archive('formal', 'dflash-success-screen-and-verify')
    workers = old['alfworld']['run']['workers']
    directory(out / 'workers', '# Frozen workers\n\nAR, EAGLE-3 and DFlash configurations copied from the completed formal experiment; no subdirectories.')
    for m, value in workers.items():
        write(out / 'workers' / (m + '.json'), value, exclusive=True)
    write(out / 'baseline.json', old, exclusive=True)
    for b, pool in pools.items():
        write(out / (b + '-candidates.json'), pool, exclusive=True)
    balconfig = read(SOURCES['balrog'] / 'config.json')
    balconfig['policy']['sampling'] = 'Fixed new candidate seed order; DFlash success-conditioned subset, not unbiased task success evaluation'
    write(out / 'balrog-config.json', balconfig, exclusive=True)
    (out / 'profiles.json').write_bytes((SOURCES['balrog'] / 'profiles.json').read_bytes())
    write(out / 'balrog-warmup.json', balconfig['warmup'], exclusive=True)
    warmup = deepcopy(read(ALF_SMOKE / 'check-requests.json')[0]); warmup['generation']['max_new_tokens'] = 8
    write(out / 'alfworld-warmup.json', warmup, exclusive=True)
    directory(out / 'results', '# Screening results\n\n[episodes](episodes/README.md) retains every attempted task, '
        '[workers](workers/README.md) raw tokens and cycles, [jobs](jobs/README.md) persistent GPU assignments, '
        '[restarts](restarts/README.md) bounded OOM recovery, [selection](selection/README.md) inherited and new chosen-task references.')
    for name, desc in [('episodes', 'Benchmark, then method, then task; failure results are retained.'),
                       ('workers', 'Raw worker outputs, unique process/session identity and actual exit status.'),
                       ('jobs', 'Immutable job specifications and terminal statuses per GPU pair launch.'),
                       ('restarts', 'At most three global CUDA OOM retries, preserving failed attempts.'),
                       ('selection', 'Frozen DFlash-conditioned subsets; source split, inherited results and verification outcomes remain explicit.')]:
        directory(out / 'results' / name, '# ' + name + '\n\n' + desc)
    for bench in SOURCES:
        directory(out / 'results/episodes' / bench, '# ' + bench + '\n\n' +
            '\n'.join(f'- [{m}]({m}/README.md): attempted {m} trajectories.' for m in METHODS))
        append_once(out / 'results/episodes/README.md', f'- [{bench}]({bench}/README.md): benchmark-specific trajectories.')
        for m in METHODS:
            directory(out / 'results/episodes' / bench / m, '# ' + m + '\n\nTask directories are created only when attempted; each contains original request/response evidence and a summary.')
    run.update(purpose='Expand BALROG and ALFWorld to at most 100 DFlash-successful tasks each, screening with DFlash only and verifying only selected new tasks with AR/EAGLE-3',
        authorization='User authorized both benchmarks, 300 new BALROG candidates, remaining 34 unseen + 140 seen ALFWorld candidates, then requested one-method screening and fastest overall workflow',
        questions=['How fast are the three decoders on a DFlash-success-conditioned task subset?',
                   'Do AR and EAGLE-3 preserve outcomes on the DFlash-selected tasks?'],
        budget={'candidates': {'balrog': 300, 'alfworld': 174}, 'target_successes_per_benchmark': 100,
            'max_screen_episodes': 474, 'max_verification_episodes': 238, 'max_new_episodes': 712,
            'gpu_count': 8, 'gpu_pairs': 4, 'max_turns': 64, 'max_new_tokens': 8192,
            'max_context_tokens': 65536, 'wall_seconds': None, 'request_seconds': None,
            'oom_restarts': 3, 'other_error_retries': 0, 'initialization_processes_per_benchmark': 4},
        selection_policy='DFlash only screens candidates in frozen rank order; inherit original 25/56 tasks successful under all methods. Freeze the first 75/44 additional DFlash successes only after preceding candidates finish. Retain all failed screening costs and any in-flight excess. Stop at target or finite pool exhaustion. AR/EAGLE verification failures never silently alter the frozen subset.',
        timing_scope='Reuse measured DFlash screening trajectories; run AR/EAGLE only on selected new tasks. Report success-conditioned selection bias, split, inherited placement segments and new uniform 16/32 timings separately. Model time includes prefill/decode, excludes loading/warmup; no end-to-end GPU-server speed ratio.',
        acceptance=['Bounded single-method screening exits with target reached or explicit budget exhaustion',
                    'Only selected new tasks receive AR/EAGLE verification; no failed screening candidates are measured with extra methods',
                    'All attempted episodes, raw outputs, real process exit statuses and frozen subset verification outcomes retained'],
        dataset=old['alfworld']['run']['dataset'], generation=old['alfworld']['run']['generation'], max_turns=64,
        methods=list(METHODS), workers=workers, groups=pair_devices('0,5;1,2;3,4;6,7'),
        source_hashes=hashes, baseline_sources={b: str(s) for b, s in SOURCES.items()},
        scheduler_check=str(args.check_summary.resolve()), worker_environment=base.worker_environment(ROOT),
        model_readiness=base.model_readiness(ROOT, workers),
        code_version=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        input_hashes={str(p.relative_to(out)): digest(p) for p in [*out.glob('*.json'), * (out / 'workers').glob('*.json')]})
    seal_launcher(out, run, [sys.executable, '-B', '-u', SCRIPT, 'execute', '--run-dir', out])
    append_once(out / 'README.md', '[Results](results/README.md) retains screening and verification evidence; [workers](workers/README.md) freezes model settings. Baseline manifests and candidate JSON files are immutable; initialized sample files are separately hashed.')
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}), flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check-prepare', 'check', 'prepare', 'execute', 'initialize', 'group'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--check-summary', type=Path)
    parser.add_argument('--benchmark', choices=tuple(SOURCES))
    parser.add_argument('--job-file', type=Path)
    args = parser.parse_args()
    if args.mode in ('prepare', 'check-prepare'):
        code = prepare(args)
    elif args.mode == 'check':
        code = check(args.run_dir)
    elif args.mode == 'execute':
        code = execute(args.run_dir)
    elif args.mode == 'initialize':
        initialize(args.run_dir, args.benchmark)
        code = 0
    else:
        code = group_execute(args.run_dir, args.job_file)
    raise SystemExit(code)
