"""Prepare/launch Qwen3.5-9B paired FP32 baselines after resource and smoke checks."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import now, write, directory, digest, append_once
from scripts.method import runs
from scripts.method import qwen35_shards
from scripts.method.gemma_formal import CONTROLLERS, active_project_gpus, gpu_table, summarize_records
from scripts.method.run_method_screen import trajectory_turns
from sdbench.sokoban_agent import task_only_fixture

MATRIX = ROOT / 'configs/qwen35-9b-main.json'
PYTHON = ROOT / 'envs/qwen35/bin/python'
PLAN = 'docs/research/qwen35-feasibility.md#main-fp32'
FORMAL = ROOT / 'outputs/experiments/formal/agent-sd-method'
DEBUG = ROOT / 'outputs/experiments/debug/agent-sd-method'
SCRIPTS = [Path(__file__), ROOT / 'scripts/method/qwen35_baselines.py', ROOT / 'scripts/method/qwen35_feasibility.py',
           ROOT / 'scripts/method/qwen35_history.py', ROOT / 'scripts/method/qwen35_shards.py',
           ROOT / 'scripts/method/qwen35_rollout_check.py',
           ROOT / 'scripts/method/gemma_batch_queue.py',
           ROOT / 'scripts/method/gemma_formal.py', ROOT / 'scripts/method/run_method_screen.py',
           ROOT / 'sdbench/backends/eagle3_draft.py', ROOT / 'sdbench/stage2_balrog.py',
           ROOT / 'sdbench/sokoban_agent.py', ROOT / 'sdbench/osworld_replay.py',
           ROOT / 'sdbench/multimodal_stage2.py', MATRIX]


def read(p):
    return json.loads(Path(p).read_text())


def protocol():
    return {str(p.relative_to(ROOT)): digest(p) for p in SCRIPTS}


def rollout_check_plan(matrix, fixtures):
    early, late = fixtures
    cases = [[early['turn'],48],[early['turn']+1,96],[late['turn']-1,48],[late['turn'],48]]
    plan = dict(cases=cases, task_file=early['task_file'], validated_run=None)
    if early['task_file'] != late['task_file']:
        raise ValueError('Expected short and long development turns from the same trajectory')
    for path in sorted((ROOT/'outputs/experiments/smoke/agent-sd-method').glob('*-qwen35-thinking-dflash-history-*'),
                       reverse=True):
        job = read(path/'run.json')
        if (terminal(path) is True and job.get('matrix') == matrix and job.get('task_file') == early['task_file']
                and job.get('cases') == cases and all(digest(p)==h for p,h in job['source_hashes'].items())):
            plan['validated_run'] = str(path)
            break
    return plan


def prepare(receipt):
    matrix = read(MATRIX)
    if matrix['measurement_shard_requests'] < 1 or matrix['collection_method'] not in ('ar','dflash'):
        raise ValueError('Invalid Qwen3.5 collection or shard configuration')
    resources = read(receipt / 'run.json')
    if not resources.get('receipt_only') or {r['revision'] for r in resources['models']} != {
            r['revision'] for r in matrix['draft_downloads'].values()}:
        raise ValueError('Resource run does not match the baseline configuration')
    old = {p.parent.name: read(p) for p in DEBUG.glob('20261113-*qwen35-feasibility*/run.json')}
    dev = {(r['benchmark'], r['task_id']) for d in old.values() for r in d['requests']}
    fixtures = [r for d in old.values() if d.get('sample', 'stage-a') == 'stage-a' and 'recheck' not in d['run_tag']
                for r in d['requests'] if r['benchmark'] == 'sokoban']
    fixtures = [next(r for r in fixtures if r['phase'] == phase) for phase in ('early', 'late')]
    fixtures = [dict(r, task_file_sha256=digest(r['task_file'])) for r in fixtures]
    hashes = protocol()
    collection_check = rollout_check_plan(matrix, fixtures)
    children = {}
    for bench in matrix['benchmarks']:
        # Reuse the fixed task order and image/turn protocol, never another target's replies.
        template, = FORMAL.glob('20261115-*gemma-own-main-' + bench + '-*/run.json')
        base = read(template)
        samples = [s for s in base['samples'] if (bench, s['task_id']) not in dev]
        if len(samples) < matrix['heldout_tasks_per_benchmark']:
            raise ValueError(f'{bench} has only {len(samples)} eligible candidates before rollout')
        children[bench] = dict(benchmark=bench, samples=samples, source_task_order=str(template),
                               minimum_turns=base['minimum_turns'], max_turns=base['max_turns'])
    parent, run = runs.archive('formal', 'qwen35-fp32-main-queue', 'eval')
    out, smoke = runs.archive('smoke', 'qwen35-fp32-baselines', 'eval')
    shared = dict(matrix=matrix, plan=PLAN, source_hashes=hashes, resources=str(receipt),
                  environment=str(PYTHON.relative_to(ROOT)), seed=0,
                  target_dflash_receipt='outputs/tmp/debug/20261113-121500-qwen35-download/receipt.json',
                  code_version=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    smoke.update(shared, purpose='Check all four FP32 methods on two real multi-image development requests, '
                                 'including a long history, token equality, rejection rollback, precision and memory.',
                 fixtures=fixtures, collection_check=collection_check,
                 budget=dict(requests=2, max_new_tokens=48, gpu_count=2, retries=0,
                             extra_collection_check_calls=0 if collection_check['validated_run'] else 8,
                             collection_check_token_caps=collection_check['cases']))
    directory(out / 'results', '# Qwen3.5 baseline smoke\n\nPaired outputs, timings and memory peaks.')
    runs.seal(out, smoke, [PYTHON, '-B', '-u', __file__, 'smoke', '--run-dir', out])
    jobs = {}
    for bench, spec in children.items():
        dest, child = runs.archive('formal', 'qwen35-fp32-main-' + bench, 'eval')
        child.update(shared, **spec, purpose=f'Qwen3.5-9B FP32 {bench}: verified-prefix collection and sharded cold paired measurements.',
                     parent=str(parent), smoke=str(out), budget=dict(tasks=50, requests=400, measurements=1600,
                     candidates=len(spec['samples']), gpu_count=2, retries=0, wall_clock_limit=None),
                     acceptance='50 held-out trajectories, 8 midpoint requests each, complete four-method records, '
                                'positive finite times, token and stop agreement checked against AR.')
        directory(dest / 'results', '# Results\n\nFrozen request index, live progress, measurements and weighted table.')
        directory(dest / 'episodes', '# Episodes\n\nQwen3.5-generated histories and benchmark observations.')
        runs.seal(dest, child, [ROOT / CONTROLLERS[bench], '-B', '-u', __file__, 'execute', '--run-dir', dest])
        jobs[bench] = str(dest)
    run.update(shared, purpose='Schedule FP32 Qwen3.5-9B held-out trajectories and paired measurements on GPU 0–5.',
               jobs=jobs, smoke=str(out), budget=dict(gpu_pool=matrix['allowed_gpu_indices'], gpu_count_per_job=2,
               formal_tasks=200, formal_measurements=6400, retries=0, wall_clock_limit=None))
    run['logs']['wait'] = run['logs']['launcher'].removesuffix('.launcher.log') + '.wait.log'
    directory(parent / 'results', '# Queue\n\nstate.json tracks resource gates, GPU assignments and benchmark runs.')
    runs.seal(parent, run, [sys.executable, '-B', '-u', __file__, 'coordinate', '--run-dir', parent])
    runs.launch(parent, run)
    print(json.dumps(dict(parent=str(parent), session=run['tmux_session'], smoke=str(out), jobs=jobs), indent=2))


def terminal(out):
    run = read(out / 'run.json')
    p = Path(run['logs']['status'])
    if not p.is_file():
        return None
    return 'exit_code=0' in p.read_text().splitlines() and read(out/'summary.json').get('check_passed') is True


def worker_state(path):
    result = terminal(path)
    if result is None and subprocess.run(['tmux', 'has-session', '-t', read(path/'run.json')['tmux_session']],
                                         stderr=subprocess.DEVNULL).returncode != 0:
        result = terminal(path)
        if result is None:
            raise RuntimeError('Worker ended without exit status: ' + str(path))
    if result is False:
        raise RuntimeError('Job failed: ' + str(path))
    return result


def coordinate(out, r):
    smoke = Path(r['smoke'])
    resources = Path(r['resources'])
    jobs = [Path(v) for v in r['jobs'].values()]
    active, done = {}, ({smoke} if terminal(smoke) is True else set())
    frozen, assignments, next_offset = {}, {}, {}
    running_shards = {}
    # Gemma's scheduler immediately reassigns idle pairs to its pending OSWorld shards.
    # Only take its released pairs once all requested shards have been dispatched.
    osworld, = FORMAL.glob('20261115-*gemma-own-main-osworld-*')
    while len(done) < 1 + len(jobs):
        available = []
        resource_state = terminal(resources)
        if resource_state is False:
            raise RuntimeError('Pinned weight fetch failed: ' + str(resources))
        if resource_state is None and subprocess.run(
                ['tmux', 'has-session', '-t', read(resources/'run.json')['tmux_session']],
                stderr=subprocess.DEVNULL).returncode != 0 and terminal(resources) is not True:
            raise RuntimeError('Weight fetch disappeared without successful exit: ' + str(resources))
        for shard in list(running_shards):
            if worker_state(shard):
                del running_shards[shard]
        for job in list(active):
            if worker_state(job):
                done.add(job)
                del active[job]
            elif job in jobs and job not in frozen and (job/'results/data.json').is_file():
                frozen[job] = read(job/'results/requests.json')
                budget = read(job/'run.json')['budget']
                if len(frozen[job]) != budget['requests']:
                    raise ValueError('Incomplete frozen requests: ' + str(job))
                assignments[job], next_offset[job] = {}, 0
                active[job] = None  # collection worker has exited; the CPU controller joins its shards
        table = gpu_table()
        busy = active_project_gpus(table)
        shard_live = osworld / 'results/live.json'
        pending_gemma = (terminal(osworld) is None and
                         (not shard_live.exists() or read(shard_live).get('blocks_remaining', 1) > 0))
        if resource_state and not pending_gemma:
            allowed = r['budget']['gpu_pool']
            available = [pair for pair in [(0,1),(2,3),(4,5)] if all(
                g in allowed and g not in busy and table[g]['memory'] < 500 for g in pair)
                and pair not in active.values() and pair not in running_shards.values()]
            candidates = jobs if smoke in done else [smoke]
            pending = [p for p in candidates if p not in active and p not in done]
            for pair in available:
                if pending:
                    job = pending.pop(0)
                    write(job/'placement.json', dict(gpu_indices=pair, gpu_uuids=[table[g]['uuid'] for g in pair],
                                                     assigned_at=now()), exclusive=True)
                    runs.launch(job, read(job/'run.json'))
                    active[job] = pair
                    continue
                ready = [j for j in frozen if next_offset[j] < len(frozen[j])]
                if not ready:
                    break
                job = min(ready, key=lambda j:next_offset[j])
                offset = next_offset[job]
                dest, shard = qwen35_shards.prepare_shard(job, frozen[job], offset, pair, table, PYTHON, __file__)
                runs.launch(dest, shard)
                running_shards[dest] = pair
                assignments[job][offset] = str(dest)
                next_offset[job] += shard['budget']['requests']
                write(job/'results/measurement-shards.json', dict(assigned=next_offset[job],
                      total=len(frozen[job]), shards=assignments[job]))
        state = dict(at=now(), weights_ready=resource_state is True, gemma_has_queued_shards=pending_gemma,
                     gpu_memory_mib={g:table[g]['memory'] for g in r['budget']['gpu_pool']},
                     free_memory_used_threshold_mib=500, poll_seconds=30, available_pairs=available,
                     active={j.name:p for j,p in active.items()}, measuring={j.name:p for j,p in running_shards.items()},
                     completed=sorted(j.name for j in done))
        write(out/'results/state.json', state)
        with Path(r['logs']['wait']).open('a') as log:
            print(json.dumps(state), file=log)
        if len(done) < 1 + len(jobs):
            time.sleep(30)
    return dict(benchmarks={read(j/'run.json')['benchmark']:str(j/'results/main-table.json') for j in jobs})


def wait_for_shards(out, r):
    requests = read(out/'results/requests.json')
    path = out/'results/measurement-shards.json'
    finished = set()
    while True:
        if path.exists():
            plan = read(path)
            assigned = {int(k):Path(v) for k,v in plan['shards'].items()}
            for shard in set(assigned.values()) - finished:
                if worker_state(shard):
                    finished.add(shard)
            if plan['assigned'] == len(requests) and len(finished) == len(assigned):
                return qwen35_shards.finalize(out, requests, assigned)
            count = 0
            for shard in assigned.values():
                live = shard/'results/live.json'
                if live.exists():
                    count += read(live)['completed']
            write(out/'results/live.json', dict(at=now(),stage='measurement',completed=count,
                                                planned=r['budget']['measurements']))
        worker_state(Path(r['parent']))
        time.sleep(5)


def setup_gpu(out, r):
    place = read(out/'placement.json')
    if not set(place['gpu_indices']) <= set(r['matrix']['allowed_gpu_indices']):
        raise ValueError('GPU assignment outside requested pool')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(place['gpu_uuids'])
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    receipts = read(Path(r['resources']) / 'results/models.json')
    for m, spec in r['matrix']['draft_downloads'].items():
        entry, = [v for v in receipts if v['repo_id'] == spec['repo_id']]
        w, = [v for v in entry['files'] if v['path']=='model.safetensors']
        if entry['revision'] != spec['revision'] or w['sha256'] != spec['weight_sha256']:
            raise ValueError('Wrong weight receipt for ' + m)
        if (ROOT / entry['local_path'] / w['path']).stat().st_size != w['size']:
            raise ValueError('Incomplete weights: ' + m)
    return place


def measure(out, r, queries, smoke=False):
    from scripts.method.qwen35_baselines import Baselines, torch
    methods = list(r['matrix']['methods'])
    backend = Baselines(r['matrix'], methods)
    requests, records, cached = [], [], {}
    with (out/'results/measurements.jsonl').open('x') as f:
        for index, q in enumerate(queries):
            path = Path(q['task_file'])
            if path not in cached:
                if q.get('task_file_sha256') and digest(path) != q['task_file_sha256']:
                    raise ValueError('Frozen task file changed: ' + str(path))
                cached[path] = path.read_text().splitlines()
            frozen = json.loads(cached[path][q['turn']])
            request = frozen['conditions']['full_history']
            task_prompt_only = r['matrix'].get('task_prompt_only', False)
            final_action_line = r['matrix'].get('final_action_line', False)
            if smoke and task_prompt_only:
                request = task_only_fixture(request, final_action_line=final_action_line)
            elif not smoke and (frozen.get('task_prompt_only', False) != task_prompt_only
                                or frozen.get('final_action_line', False) != final_action_line):
                raise ValueError(f'Frozen prompt protocol differs from measurement configuration: {path}')
            assert request['task_id'] == q['task_id'] and request['turn_id'] == q['turn']
            if index == 0:
                warm = dict(request, generation=dict(request['generation'], max_new_tokens=4))
                for method in methods:
                    backend.generate(method, warm, q['benchmark'])
            request = dict(request, generation=dict(request['generation'], max_new_tokens=(
                r['budget']['max_new_tokens'] if smoke else r['matrix']['max_new_tokens'])))
            requests.append(q)
            offset = (r.get('global_offset', 0) + index) % len(methods)
            batch = {}
            for order, m in enumerate(methods[offset:] + methods[:offset]):
                row = dict(q, method=m, order=order, **backend.generate(m, request, q['benchmark']))
                if not all(math.isfinite(t) and t > 0 for t in row['timings'].values()):
                    raise ValueError(f'Invalid timing for {q["task_id"]} turn {q["turn"]}, {m}')
                records.append(row)
                f.write(json.dumps(row) + '\n')
                f.flush()
                batch[m] = row
            for m in methods[1:]:
                if smoke and any(batch[m][k] != batch['ar'][k] for k in ('tokens','stop_reason')):
                    raise ValueError(f'FP32 paired output differs: {q["task_id"]} turn {q["turn"]}, {m}')
            write(out/'results/live.json',dict(at=now(),stage='measurement',completed=len(records),
                                               planned=len(queries)*len(methods)))
    if smoke:
        if not all(any(row['rejected_cycles'] for row in records if row['method']==m) for m in methods[1:]):
            raise ValueError('The fixtures did not exercise rejection on every drafter')
        if max(row['input_tokens'] for row in records) < 16000:
            raise ValueError('Long-history fixture did not reach 16k input tokens')
    metrics = summarize_records(requests, records, methods)
    table = dict(run_type=r['run_type'], run_tag=out.name, metrics=metrics, dtype='float32',
                 enable_thinking=r['matrix']['enable_thinking'],
                 peak_gpu_bytes=[torch.cuda.max_memory_allocated(i) for i in (0,1)], raw_results='measurements.jsonl')
    write(out/'results/main-table.json', table, exclusive=True)
    return table


def rollout_worker(args):
    from scripts.method.qwen35_baselines import Baselines
    from scripts.method.qwen35_history import RolloutHistory
    from sdbench.stream_worker import serve
    cfg = read(args.config)
    class Rollout:
        def __init__(self, config):
            self.backend = Baselines(config['matrix'], [config['method']])
            self.history = RolloutHistory() if config['matrix'].get('collection_prefix_cache') else None
        def generate(self, request):
            row = self.backend.generate(cfg['method'], request, cfg['benchmark'], history=self.history,
                                        record_cycles=True)
            tokens = row['tokens']
            text = self.backend.visible_answer(tokens)
            metadata = {k:row[k] for k in ('reused_prompt_tokens','cached_images','input_images') if k in row}
            metadata.update(input_token_count=row['input_tokens'],enable_thinking=cfg['matrix']['enable_thinking'])
            return dict(request_id=request['request_id'], backend=cfg['backend'], model=cfg['model_id'], method=cfg['method'],
                        status='ok', stop_reason=row['stop_reason'], output_text=text, output_token_ids=tokens,
                        timings=row['timings'], metrics={}, metadata=metadata), row['cycles']
    with Path(args.output).open('x') as f:
        code = serve(sys.stdin, cfg, f, factory=Rollout, worker_session=args.worker_session)
    if code:
        # The episode controller treats a context-limit response as a normal task termination.
        # The general stream worker also counts these responses in its process exit code.
        good = 0
        with Path(args.output).open() as stream:
            for line in stream:
                response = json.loads(line)['response']
                if response['status'] == 'ok':
                    good += 1
                elif 'exceeds max_context_tokens' not in str(response.get('error')):
                    return code
        if good:
            return 0
    return code


def collect(out, r, place):
    from sdbench.client import StreamWorkerClient
    bench = r['benchmark']
    count = r['budget']['tasks']
    task_prompt_only = r['matrix'].get('task_prompt_only', False)
    final_action_line = r['matrix'].get('final_action_line', False)
    cfg = dict(backend='qwen35-fp32', method=r['matrix']['collection_method'], model_id='Qwen/Qwen3.5-9B',
               matrix=r['matrix'], benchmark=bench)
    write(out/'worker.json', cfg, exclusive=True)
    prefix = r['logs']['launcher'].removesuffix('.launcher.log')
    data_root = directory(ROOT/'outputs/data'/(bench+'-qwen35'), '# Qwen3.5-9B own-history data\n\nEach run freezes sampled requests, trajectories and image paths.')
    append_once(ROOT/'outputs/data/README.md', f'- [{data_root.name}]({data_root.name}/README.md) Qwen3.5-9B FP32 trajectories.')
    data = directory(data_root/out.name, '# Frozen Qwen3.5-9B data\n\n[Manifest](manifest.json) records tasks and selection.')
    append_once(data_root/'README.md', f'- [{out.name}]({out.name}/README.md) FP32 own-history {r["run_type"]} collection.')
    taskdir = directory(data/'tasks', '# Frozen tasks\n\nOne JSONL per attempted trajectory, in turn order.')
    worker = StreamWorkerClient(python=PYTHON, config=out/'worker.json', gpu_uuid=place['gpu_uuids'][0],
        gpu_uuids=place['gpu_uuids'], log_path=prefix+'.worker.log', output_path=out/'results/rollout.jsonl',
        cwd=ROOT, request_timeout=3600, shutdown_timeout=60)
    worker.command[3:5] = [str(Path(__file__).resolve()), 'rollout-worker']
    tasks, selected, queries = [], [], []
    with worker:
        for sample in r['samples']:
            task_id = sample['task_id']
            ep = out/'episodes'/task_id
            taskfile = taskdir/(task_id+'.jsonl')
            turns = 0
            with taskfile.open('x') as f:
                def infer(request):
                    nonlocal turns
                    rec = worker.send(request)
                    reply = rec['response']
                    if request['turn_id'] != turns:
                        raise ValueError('Nonconsecutive task history')
                    f.write(json.dumps(dict(task_prompt_only=task_prompt_only, final_action_line=final_action_line,
                        conditions=dict(full_history=request), source_output=dict(
                        token_ids=reply['output_token_ids'], text=reply['output_text'], stop_reason=reply['stop_reason'])))+'\n')
                    f.flush()
                    turns += 1
                    return rec
                kwargs = dict(max_turns=r['max_turns'], max_new_tokens=r['matrix']['max_new_tokens'],
                              task_prompt_only=task_prompt_only, final_action_line=final_action_line)
                if bench in ('sokoban','osworld'):
                    if bench == 'sokoban':
                        from sdbench.sokoban_agent import run_episode
                    else:
                        from sdbench.osworld_replay import run_episode
                    result = run_episode(sample, infer, ep, **kwargs)
                else:
                    from sdbench.stage2_balrog import run_episode
                    result = run_episode(sample=sample, infer=infer, output_dir=ep, run_tag=out.name, run_type=r['run_type'],
                                         method=cfg['method'], repeat_final_lines=not task_prompt_only, **kwargs)
            task = dict(task_id=task_id, task_file=str(taskfile), task_file_sha256=digest(taskfile), turns=turns,
                        source_termination=result['summary']['termination'], eligible=turns >= r['minimum_turns'])
            tasks.append(task)
            if task['eligible']:
                selected.append(task_id)
                bins = r['matrix']['midpoint_turns_per_trajectory']
                queries.extend(dict(task_id=task_id, task_file=str(taskfile), task_file_sha256=task['task_file_sha256'],
                                    benchmark=bench, turn=t, stratum=i, weight=turns/bins)
                               for i,t in enumerate(trajectory_turns(turns,bins)))
            write(data/'manifest.json', dict(run_type=r['run_type'], model='Qwen3.5-9B', dtype='float32',
                                            enable_thinking=r['matrix']['enable_thinking'], task_prompt_only=task_prompt_only,
                                            final_action_line=final_action_line,
                                            collection_method=cfg['method'], prefix_cache=r['matrix']['collection_prefix_cache'],
                                            source_run=str(out), tasks=tasks, selected_tasks=selected))
            write(out/'results/live.json', dict(at=now(),stage='rollout',eligible=len(selected),attempted=len(tasks)))
            if len(selected) == count:
                break
    if len(selected) != count or len(queries) != r['budget']['requests']:
        raise ValueError(f'Candidate budget exhausted, {len(selected)} eligible tasks, {len(queries)} requests')
    write(out/'results/requests.json', queries, exclusive=True)
    write(out/'results/data.json', dict(manifest=str(data/'manifest.json'), tasks=len(selected), requests=len(queries)),
          exclusive=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare','coordinate','smoke','execute','measure','ar-worker','rollout-worker'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--resources', type=Path)
    for key in ('config','output','worker-session'):
        p.add_argument('--'+key)
    args = p.parse_args()
    if args.action in ('ar-worker','rollout-worker'):
        return rollout_worker(args)
    if args.action == 'prepare':
        prepare(args.resources.resolve())
        return 0
    out = args.run_dir.resolve()
    r = read(out/'run.json')
    code, result = 0, {}
    try:
        if protocol() != r['source_hashes']:
            raise ValueError('Qwen3.5 baseline code or matrix changed since preparation')
        if args.action == 'coordinate':
            # Exclusive flock on the shared project filesystem needs a writable fd.
            with MATRIX.open('r+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = coordinate(out, r)
        else:
            place = setup_gpu(out, r)
            if args.action == 'smoke':
                qs = [dict(q, weight=1) for q in r['fixtures']]
                result = measure(out, r, qs, smoke=True)
                plan = r['collection_check']
                if plan['validated_run']:
                    if terminal(Path(plan['validated_run'])) is not True:
                        raise ValueError('Referenced rollout check failed')
                    result['collection_check'] = plan['validated_run']
                else:
                    # Target-layer hooks retain a reference to the measurement backend.
                    # Release that model before loading the collection backend on this pair.
                    import gc
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                    from scripts.method.qwen35_rollout_check import check
                    result['collection_check'] = check(out, {**r, **plan})
            elif args.action == 'execute':
                if terminal(Path(r['smoke'])) is not True:
                    raise ValueError('FP32 smoke has not passed')
                collect(out, r, place)
                result = wait_for_shards(out, r)
                write(out/'results/live.json', dict(at=now(),stage='measurement',completed=r['budget']['measurements'],
                                                    planned=r['budget']['measurements']))
            else:
                if digest(out/'results/requests.json') != r['input_sha256'] or terminal(Path(r['smoke'])) is not True:
                    raise ValueError('Missing smoke approval or changed shard input')
                result = measure(out, r, read(out/'results/requests.json'))
    except BaseException as exc:
        traceback.print_exc()
        code, result = 1, dict(error=str(exc))
    write(out/'summary.json', dict(run_tag=out.name, run_type=r['run_type'], state='completed' if not code else 'failed',
          finished_at=now(), check_passed=code==0, exit_code=code, logs=r['logs'], **{
              k:v for k,v in result.items() if k not in ('run_tag','run_type')}))
    append_once(ROOT/'outputs/README.md', f'- `{out.name}` {r["run_type"]} exit={code}. '
                f'[Summary]({out.relative_to(ROOT/"outputs")}/summary.json).')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
