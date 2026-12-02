"""Closed-loop agent trajectories of a new target model, frozen as replay requests for the method experiments.

prepare --benchmark balrog|crafter|sokoban|osworld --tasks N [--start K] [--gpus 0,1] [--run-type smoke|formal] [--model qwen25]
        [--source outputs/data/osworld/derived/<version>/selection.json]   (osworld only)
execute --run-dir DIR          (called by the launcher; one lane per GPU, one AR worker per lane)
freeze  --run-dir DIR          write outputs/data/<benchmark>-<model>/<run tag>/ (manifest.json, tasks/*.jsonl)

Why: the BALROG and Sokoban histories used so far were produced by Qwen2.5-VL; for Qwen3-VL they would be
off-policy. This script lets Qwen3-VL play the same tasks (BALROG cohort and Sokoban samples in their frozen
rank order; Crafter on new seeds) with the unchanged episode code (sdbench.stage2_balrog.run_episode,
sdbench.sokoban_agent.run_episode), so the replayed requests contain the model's own earlier replies.
Rollouts only fix the histories and are not timed: Qwen3-VL runs in BF16 on one GPU per lane (AR); Qwen2.5-VL
(needed for Crafter) repeats the FP32 cross-turn-cached AR setting of its earlier trajectories on GPU pairs.
Speed and acceptance are measured later on the frozen requests in FP32, where every output is checked
against AR. Episodes are 64 turns at most; finished episodes are kept and an interrupted run can resume.
Task queues are fixed per benchmark (samples_for); --start K plays queue positions K..K+N-1 only, so a new run can add
tasks after those of an earlier run. BALROG: the 100-task BabyAI/Baba cohort, then fresh tasks when more are needed (user
2026-11-12: main tables grow to 50 tasks per benchmark, covering more BALROG games than BabyAI): BabyAI, Baba Is AI and MiniHack
in turn (BALROG_FRESH_FAMILIES), seeds from BALROG_FRESH_SEED. The turn-62 request (a measured late turn) must fit the worker
check, prompt + 8192 reserved output tokens <= 65535, i.e. prompts of at most 57343 tokens, for both models (Qwen2.5-VL spends 315
tokens per MiniHack image, Qwen3-VL 248). NetHack (about 270K) and MiniHack Quest (72K) never fit. Boxoban, MazeWalk and Corridor-R3
do not fit for Qwen2.5-VL (58-65K, offline estimate within 0.1% of smoke 7ac1ce), so MiniHack is CorridorBattle-Dark only (55.5K).
freeze of an extended run writes a new data version <run tag>.<launch id>; earlier versions stay unchanged.
osworld (sdbench.osworld_replay): no simulator; observations are the recorded OSWorld-Verified screenshots of the
selection's evaluation tasks in order (scripts/method/build_osworld.py, at most 50 steps), and the model writes its
own reasoning replies over them (its actions are parsed but not executed).
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.run_context_policy import BALROG_RUN, SOKOBAN_SOURCE, SOKOBAN_ACTIONS
from scripts.method.run_method_screen import PYTHON, QWEN3VL, QWEN3VL_WORKER

MAX_TURNS, MAX_NEW_TOKENS, CRAFTER_SEED = 64, 8192, 20261108
BALROG_FRESH_SEED = 20261112
BALROG_FRESH_FAMILIES = (  # games of configs/balrog-easy-games.json; families in turn, games in turn within a family
    ('babyai-putnext', 'babyai-pickupseq', 'babyai-goto', 'babyai-pickup', 'babyai-open'),
    ('baba-goto-win-distr-obj', 'baba-make-win-distr-obj-rule', 'baba-two-room-goto-win', 'baba-two-room-make-win',
     'baba-two-room-break-stop-goto-win', 'baba-two-room-maybe-break-stop-goto-win', 'baba-goto', 'baba-make-win'),
    ('minihack-corridorbattle-dark',))  # the only MiniHack game whose turn-62 prompt fits both models (user 2026-11-12)
MAX_RESTARTS = 3  # worker restarts per lane after a CUDA fault
CONTROLLER = {'balrog': 'envs/balrog-nle/bin/python',  # balrog-games plus NLE/MiniHack; identical BabyAI/Baba episodes 'crafter': 'envs/balrog-games/bin/python', 'sokoban': 'envs/sokoban/bin/python',
              'osworld': 'envs/qwen-msd/bin/python'}
# model -> (worker config, worker interpreter, GPUs per lane). Qwen2.5-VL repeats the setting that produced its
# existing BALROG/Sokoban trajectories (FP32 AR with the cross-turn KV cache, decoder split over two GPUs).
MODELS = {'qwen3vl': (dict(QWEN3VL_WORKER, backend=QWEN3VL, method='ar', dtype='bfloat16', target_split_layer=None),
                      PYTHON[QWEN3VL], 1),
          'qwen25': (json.loads((SOKOBAN_SOURCE / 'run.json').read_text())['workers']['ar'], 'envs/qwen-msd/bin/python', 2)}


def samples_for(benchmark, n, source=None):
    if benchmark == 'osworld':
        tasks = json.loads(Path(source).read_text())['evaluation']
        if len(tasks) < n:
            raise ValueError(f'The selection holds {len(tasks)} evaluation tasks, fewer than {n}')
        return tasks[:n]
    if benchmark == 'balrog':
        manifest = json.loads(Path(json.loads((BALROG_RUN / 'run.json').read_text())['manifest']).read_text())
        keep = ('rank', 'task_id', 'game', 'seed', 'initial_signature')
        cohort = [{k: t[k] for k in keep} for t in manifest['tasks'][:n]]
        import random
        rng = random.Random(BALROG_FRESH_SEED)
        fresh = []
        for i in range(len(manifest['tasks']), n):  # beyond the cohort: fresh seeds, the families in turn
            j = i - len(manifest['tasks'])
            family = BALROG_FRESH_FAMILIES[j % len(BALROG_FRESH_FAMILIES)]
            game, seed = family[j // len(BALROG_FRESH_FAMILIES) % len(family)], rng.randrange(2**31)
            fresh.append(dict(rank=i, task_id=f'balrog-fresh-{game}-s{seed}', game=game, seed=seed))
        return cohort + fresh
    if benchmark == 'crafter':
        return [dict(rank=i, task_id=f'crafter-s{CRAFTER_SEED + i}', game='crafter', seed=CRAFTER_SEED + i) for i in range(n)]
    samples = json.loads((SOKOBAN_SOURCE / 'run.json').read_text())['samples']
    return sorted(samples, key=lambda s: s['rank'])[:n]


def lane(path, index):
    from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    gpus, prefix = run['lanes'][index], run['logs']['launcher'].removesuffix('.launcher.log')
    mine = [s for i, s in enumerate(run['samples']) if i % len(run['lanes']) == index]
    counts, code, error, worker = Counter(), 1, None, None

    def start(number):
        """Start (or restart) the worker; each restart writes its own log and trace files."""
        suffix = run.get('output_suffix', '') + ('' if number == 0 else f'.restart{number}')  # unique per launch and restart
        w = StreamWorkerClient(python=run['worker_python'], config=out / 'worker.json', gpu_uuid=gpus[0],
                               gpu_uuids=gpus if len(gpus) == 2 else None, cwd=ROOT,
                               request_timeout=run['budget']['request_timeout'], shutdown_timeout=60,
                               log_path=prefix + f'.lane{index}{suffix}.worker.log',
                               output_path=out / 'results' / f'lane{index}{suffix}.jsonl')
        w.__enter__()
        warm = json.loads((out / 'warmup.json').read_text())
        warm['request_id'] = f'{out.name}:lane{index}{suffix}:warmup'
        w.send(warm)
        return w

    try:
        worker = start(0)
        for sample in mine:
            episode = out / 'episodes' / sample['task_id']
            done = episode / 'summary.json'
            if done.exists() and json.loads(done.read_text())['termination'] not in ('running', 'infrastructure_error'):
                counts['resumed_done'] += 1
                continue
            while True:
                if episode.exists():  # unfinished episode (interrupted launch or worker fault): keep it aside, replay from turn 0
                    episode.rename(episode.with_name(episode.name + '.interrupted-' + time.strftime('%Y%m%d%H%M%S')))
                progress = lambda **kw: write(out / 'results' / f'lane{index}-live.json', dict(at=now(), **kw))
                try:
                    if run['benchmark'] == 'osworld':
                        from sdbench.osworld_replay import run_episode
                        result = run_episode(sample, worker.send, episode, max_turns=MAX_TURNS, max_new_tokens=MAX_NEW_TOKENS, progress=progress)
                    elif run['benchmark'] == 'sokoban':
                        from sdbench.sokoban_agent import run_episode
                        result = run_episode(sample, worker.send, episode, max_turns=MAX_TURNS, max_new_tokens=MAX_NEW_TOKENS, progress=progress)
                    else:
                        from sdbench.stage2_balrog import run_episode
                        result = run_episode(sample=sample, infer=worker.send, output_dir=episode, run_tag=out.name,
                                             run_type=run['run_type'], method='ar', max_turns=MAX_TURNS, max_new_tokens=MAX_NEW_TOKENS,
                                             repeat_final_lines=True, progress=progress)
                    break
                except WorkerError as exc:
                    # A CUDA fault poisons the worker's context; restart it and replay the episode from turn 0.
                    if counts['worker_restarts'] >= MAX_RESTARTS or (isinstance(exc, WorkerResponseError) and 'CUDA error' not in str(exc)):
                        raise
                    traceback.print_exc()
                    worker.close(graceful=False)
                    counts['worker_restarts'] += 1
                    worker = start(counts['worker_restarts'])
            s = result['summary']
            with (out / 'results' / f'lane{index}-episodes.jsonl').open('a') as f:
                f.write(json.dumps(dict(task_id=sample['task_id'], termination=s['termination'], success=s['success'],
                                        model_turns=s['model_turns'], at=now())) + '\n')
            counts['completed'] += 1
        worker.close()
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc)[:2000])
    finally:
        if worker is not None and not worker._closed:
            worker.close(graceful=False)
    write(out / 'results' / f'lane{index}-exit.json', dict(exit_code=code, error=error, finished_at=now(), **counts))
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
        for index in range(len(run['lanes'])):
            p = ctx.Process(target=lane, args=(str(out), index))
            p.start()
            children.append(p)
        for c in children:
            c.join()
        summaries = [json.loads(p.read_text()) for p in (out / 'episodes' / s['task_id'] / 'summary.json' for s in run['samples'])
                     if p.exists()]  # set-aside interrupted attempts are not counted
        result = dict(episodes=len(summaries), planned=len(run['samples']),
                      terminations=dict(Counter(s['termination'] for s in summaries)),
                      successes=sum(bool(s['success']) for s in summaries),
                      full_length=sum(s['model_turns'] >= MAX_TURNS for s in summaries))
        code = 0 if all(c.exitcode == 0 for c in children) and result['episodes'] == result['planned'] \
            and 'infrastructure_error' not in result['terminations'] else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for c in children:
            if c.is_alive():
                c.terminate()
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
              check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
              lane_exit_codes=[c.exitcode for c in children], **result))
    return code


def freeze(out):
    """Replay inputs in the format of the existing frozen data: one JSONL per task, one line per turn."""
    run = json.loads((out / 'run.json').read_text())
    if not json.loads((out / 'summary.json').read_text()).get('check_passed'):
        raise ValueError('Freeze only a completed rollout run')
    outputs = {}
    traces = [p for p in (out / 'results').glob('lane[0-9]*.jsonl')  # lane<i>[.<launch id>][.restart<k>].jsonl
              if not p.name.endswith('-episodes.jsonl')]
    for p in sorted(traces, key=lambda p: p.stat().st_mtime):  # a replayed episode reuses request ids; its newest output wins
        for line in p.open():
            r = json.loads(line)['response']
            outputs[r['request_id']] = dict(token_ids=r['output_token_ids'], text=r['output_text'], stop_reason=r['stop_reason'])
    base = directory(ROOT / 'outputs/data' / f'{run["benchmark"]}-{run["model"]}',
                     f'# {run["benchmark"]}-{run["model"]}\n\nFrozen closed-loop trajectories of {run["model"]} on {run["benchmark"]}, '
                     'one version per rollout run (built by scripts/method/rollout_agent.py freeze).')
    name = out.name if not (base / out.name).exists() else f'{out.name}.{run["launch_id"]}'  # an extended run: new version
    if (base / name).exists():
        raise FileExistsError(f'Data version {name} exists; freeze each launch once')
    version = directory(base / name, f'# {name}\n\nFrozen replay requests from rollout run {out.name}: '
                        '[manifest.json](manifest.json) lists the tasks, tasks/ holds one JSONL per task with one line per model turn '
                        '(the full-history request and the rollout output). Images stay in the run\'s episodes/ directories.')
    tasks_dir = directory(version / 'tasks', '# tasks\n\nOne JSONL per task; line k is model turn k.')
    tasks = []
    for sample in run['samples']:
        ep = out / 'episodes' / sample['task_id']
        summary = json.loads((ep / 'summary.json').read_text())
        lines = []
        for req in (json.loads(l) for l in (ep / 'requests.jsonl').open()):
            if req['request_id'] not in outputs:
                continue  # a request that hit the context limit has no output
            req = {k: v for k, v in req.items() if k != 'cache_namespace'}
            lines.append(dict(source_request_id=req['request_id'], conditions=dict(full_history=req), source_output=outputs[req['request_id']]))
        path = tasks_dir / (sample['task_id'] + '.jsonl')
        with path.open('x') as f:
            for line in lines:
                f.write(json.dumps(line, ensure_ascii=False) + '\n')
        actions = SOKOBAN_ACTIONS if run['benchmark'] == 'sokoban' else summary['metadata']['actions']
        sample = {k: v for k, v in sample.items() if k != 'steps'}  # osworld: screenshot paths stay in the requests
        tasks.append(dict(sample, benchmark=run['benchmark'], turns=len(lines), source_model_turns=summary['model_turns'],
                          source_success=bool(summary['success']), source_termination=summary['termination'],
                          allowed_actions=actions, task_file=str(path), task_file_sha256=digest(path),
                          source_episode=str(ep / 'summary.json')))
    write(version / 'manifest.json', dict(created_at=now(), model=run['model'], benchmark=run['benchmark'], source_run=str(out),
          worker=json.loads((out / 'worker.json').read_text()), tasks=tasks, task_count=len(tasks),
          full_length_tasks=sum(t['turns'] >= MAX_TURNS for t in tasks),
          note='Rollout outputs are BF16 and serve only as history; replay measurements regenerate every reply in FP32.'),
          exclusive=True)
    print(json.dumps(dict(data=str(version), tasks=len(tasks), full_length=sum(t['turns'] >= MAX_TURNS for t in tasks))))
    return 0


def prepare(run_type, benchmark, n_tasks, gpus, model='qwen3vl', source=None, start=0):
    config, python, per_lane = MODELS[model]
    if len(gpus) > 5 or len(gpus) % per_lane:
        raise ValueError(f'At most 5 GPUs in total (user limit), {per_lane} per lane for {model}')
    listing = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    table = {int(i): (u, int(m)) for i, u, m in (l.split(', ') for l in listing.strip().splitlines())}
    if any(table[g][1] > 500 for g in gpus):
        raise RuntimeError('Requested GPU busy: ' + str([g for g in gpus if table[g][1] > 500]))
    out, run = archive(run_type, f'rollout-{model}-{benchmark}', 'data')
    directory(out / 'episodes', '# episodes\n\nOne directory per task: requests.jsonl, events.jsonl, images/ and summary.json.')
    directory(out / 'results', '# results\n\nWorker traces per lane (full tokens), per-lane episode outcomes, live progress and exit records.')
    write(out / 'worker.json', config, exclusive=True)
    warm = json.loads((BALROG_RUN / 'run.json').read_text())['warmups'][0]  # a short BALROG development request
    write(out / 'warmup.json', warm, exclusive=True)
    if (benchmark == 'osworld') != (source is not None):
        raise ValueError('--source (a build_osworld.py selection.json) is required for osworld and only for it')
    samples = samples_for(benchmark, start + n_tasks, source)[start:]
    setting = 'BF16 AR, one GPU per lane' if model == 'qwen3vl' else 'FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories'
    kind = 'Replayed (recorded OSWorld-Verified screenshots, own replies)' if benchmark == 'osworld' else 'Closed-loop'
    run.update(purpose=f'{kind} {model} trajectories on {len(samples)} {benchmark} tasks (64 turns at most, {setting}); '
               'frozen afterwards as on-policy replay requests for the method experiments.',
               question=f'What does {model} do on these tasks, so that replayed histories contain its own replies?',
               model=model, benchmark=benchmark, source=str(source) if source else None, queue_start=start, samples=samples, gpu_indices=gpus, worker_python=python,
               lanes=[[table[g][0] for g in gpus[i:i + per_lane]] for i in range(0, len(gpus), per_lane)],
               controller_python=CONTROLLER[benchmark], seed=CRAFTER_SEED if benchmark == 'crafter' else None,
               budget=dict(gpu_count=len(gpus), max_turns=MAX_TURNS, max_new_tokens=MAX_NEW_TOKENS, request_timeout=3600,
                           wall_clock_limit=None, retries=0),
               acceptance='Every sample has a terminal episode summary; no infrastructure error.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'scripts/method/runs.py',
                              *sorted((ROOT / 'sdbench').rglob('*.py'))]})
    seal(out, run, [str(ROOT / CONTROLLER[benchmark]), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], samples=len(samples), gpus=gpus)))
    return 0


def extend(out, n_tasks, gpus=None):
    """Continue a stopped rollout run: more tasks of the same queue and/or other GPUs (lanes); same RUN_TAG, new
    LAUNCH_ID, logs and traces.

    Finished episodes are kept and skipped; an unfinished one is set aside and replayed from turn 0 (as after a fault).
    Tasks are dealt to lanes by index, so a new lane count only changes which lane plays the remaining tasks. The
    previous launch (logs, sample count, lanes, source hashes, summary) and the configuration change are recorded.
    """
    run = json.loads((out / 'run.json').read_text())
    if subprocess.run(['tmux', 'has-session', '-t', run['tmux_session']], capture_output=True).returncode == 0:
        raise RuntimeError('The run is still active: ' + run['tmux_session'])
    start = run.get('queue_start', 0)
    samples = samples_for(run['benchmark'], start + n_tasks, run.get('source'))[start:]
    if len(samples) < len(run['samples']) or samples[:len(run['samples'])] != run['samples'] or \
            (len(samples) == len(run['samples']) and gpus is None):
        raise ValueError('extend must append tasks to the same queue or change the GPUs')
    listing = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    table = {int(i): (u, int(m)) for i, u, m in (l.split(', ') for l in listing.strip().splitlines())}
    lanes = run['lanes']
    if gpus is not None:
        per_lane = MODELS[run['model']][2]
        if len(gpus) > 5 or len(gpus) % per_lane:
            raise ValueError(f'At most 5 GPUs in total (user limit), {per_lane} per lane')
        lanes = [[table[g][0] for g in gpus[i:i + per_lane]] for i in range(0, len(gpus), per_lane)]
    used = {u: m for u, m in table.values()}
    if any(used[u] > 500 for lane_gpus in lanes for u in lane_gpus):
        raise RuntimeError('A GPU of this run is busy')
    launch_id = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    prefix = Path(run['logs']['launcher']).parent / f'{out.name}.{launch_id}'
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'scripts/method/runs.py',
                                                           *sorted((ROOT / 'sdbench').rglob('*.py'))]}
    run.setdefault('launches', []).append(dict(launch_id=run['launch_id'], logs=run['logs'], tmux_session=run['tmux_session'],
        samples=len(run['samples']), lanes=run['lanes'], gpu_indices=run.get('gpu_indices'), source_hashes=run['source_hashes'],
        summary=json.loads((out / 'summary.json').read_text())))
    reason = 'Too few tasks reached the measured late turns; appended the next tasks of the same queue.' if len(samples) > len(run['samples']) \
        else 'More GPUs became free; the remaining tasks continue on more lanes.'
    run.setdefault('config_changes', []).append(dict(at=now(), launch_id=launch_id, samples=[len(run['samples']), len(samples)],
        lanes=[run['lanes'], lanes], changed_sources=sorted(k for k in hashes if run['source_hashes'].get(k) != hashes[k]), reason=reason))
    run.update(samples=samples, lanes=lanes, gpu_indices=gpus if gpus is not None else run.get('gpu_indices'), launch_id=launch_id, output_suffix='.' + launch_id, tmux_session=f'method-{out.name}-{launch_id[-6:]}',
               logs={'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'}, source_hashes=hashes)
    write(out / 'run.json', run)
    script = (out / 'launch.sh').read_text().replace(run['launches'][-1]['logs']['status'], run['logs']['status']) \
        .replace(run['launches'][-1]['logs']['launcher'], run['logs']['launcher'])
    path = out / f'launch-{launch_id}.sh'
    with path.open('x') as f:
        f.write(script)
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='prepared', check_passed=False,
                                     exit_code=None, logs=run['logs'], launches=len(run['launches']) + 1))
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(path)], check=True)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], samples=len(samples))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute', 'freeze', 'extend'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='formal')
    parser.add_argument('--benchmark', choices=['balrog', 'crafter', 'sokoban', 'osworld'])
    parser.add_argument('--source', type=Path, help='osworld only: selection.json written by build_osworld.py')
    parser.add_argument('--tasks', type=int, default=48)
    parser.add_argument('--start', type=int, default=0, help='prepare: first queue position to play (earlier ones belong to another run)')
    parser.add_argument('--model', choices=sorted(MODELS), default='qwen3vl')
    parser.add_argument('--gpus', default='0', help='comma-separated GPU indices, one lane each (at most 5 GPUs in total)')
    parser.add_argument('--change-gpus', action='store_true', help='extend: continue on --gpus instead of the run\'s GPUs')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.benchmark, args.tasks, [int(g) for g in args.gpus.split(',')], args.model, args.source, args.start))
    if args.action == 'extend':
        raise SystemExit(extend(args.run_dir, args.tasks, [int(g) for g in args.gpus.split(',')] if args.change_gpus else None))
    raise SystemExit(execute(args.run_dir) if args.action == 'execute' else freeze(args.run_dir))
