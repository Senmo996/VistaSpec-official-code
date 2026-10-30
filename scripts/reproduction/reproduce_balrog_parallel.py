#!/usr/bin/env python3
"""Run the frozen BALROG protocol on independent pairs of 48 GB GPUs."""
from datetime import datetime, timedelta
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction.check_reproduction_decode import build_requests
from sdbench.formal_run import BudgetExpired, RunInterrupted, _signals


def pair_devices(specification):
    groups = [[base.resolve_gpu(value.strip()) for value in group.split(',')]
              for group in specification.split(';')]
    ids = [device['uuid'] for group in groups for device in group]
    if (not groups or len(groups) > 4 or any(len(group) != 2 for group in groups)
            or len(ids) != len(set(ids))):
        raise ValueError('Use one to four disjoint GPU pairs, e.g. 0,5;1,2;3,4;6,7')
    if any(device['memory_mib'] < 44000 for group in groups for device in group):
        raise ValueError('Each paired GPU must provide at least 44000 MiB total VRAM')
    return groups


def jobs_for(samples):
    from sdbench.balrog_formal import schedule
    return [{'key': f'block-{block["block"]:02d}-{method}', 'block': block['block'],
             'method': method, 'task_ids': [sample['task_id'] for sample in block['samples']]}
            for block in schedule(samples) for method in block['methods']]


def remaining_jobs(jobs, completed, max_tasks=5):
    """Spread the unfinished tail across the existing independent GPU pairs."""
    result = []
    for job in jobs:
        tasks = [task for task in job['task_ids'] if job['method'] + '/' + task not in completed]
        for start in range(0, len(tasks), max_tasks):
            result.append({**job, 'key': job['key'] + f'-part-{start // max_tasks:02d}',
                           'task_ids': tasks[start:start + max_tasks]})
    return result


def check_requests():
    requests = build_requests(ROOT)
    requests.append({'request_id': 'reproduction-long-text', 'benchmark': 'synthetic-reproduction',
        'task_id': 'long-text', 'turn_id': 0,
        'messages': [{'role': 'user', 'content': 'Read the following repeated observations, then explain their common theme.\n'
                      + 'The agent sees a red ball beside a blue door.\n' * 1400}],
        'generation': {'max_new_tokens': 32, 'temperature': 0.0, 'repetition_penalty': 1.0}})
    return requests


def continuation_plan(source, proof, workers, groups, *, no_time_limit=False):
    source = source.resolve()
    old = json.loads((source / 'run.json').read_text())
    summary = json.loads((source / 'summary.json').read_text())
    if old.get('run_type') != 'formal' or summary.get('exit_code') in (None, 0):
        raise ValueError('Continuation requires an archived failed formal campaign')
    if not Path(old['logs']['status']).is_file():
        raise ValueError('Source campaign has no terminal status')
    if old['groups'] != groups:
        raise ValueError('Continuation must retain the same four GPU pairs')
    for name, digest in json.loads((source / 'seal.json').read_text()).items():
        if base.sha256(source / name) != digest:
            raise ValueError('Source campaign input changed: ' + name)
    for key in ('protocol_hashes', 'controller_environment', 'worker_environment'):
        if old[key] != proof[key]:
            raise ValueError('Continuation protocol/environment changed: ' + key)
    for method, worker in workers.items():
        previous = old['workers'][method]
        if {k:v for k,v in previous.items() if k != 'target_split_layer'} != {k:v for k,v in worker.items() if k != 'target_split_layer'}:
            raise ValueError('Only decoder placement may change during this recovery')
    deadline = old['budget']['deadline']
    if not no_time_limit and deadline is not None and datetime.fromisoformat(deadline) <= base.now():
        raise ValueError('Original campaign deadline expired; continuation cannot enlarge it')
    completed, unfinished, snapshot = {}, {}, {}
    for name in ('run.json', 'summary.json', 'seal.json'):
        snapshot[str(source / name)] = base.sha256(source / name)
    terminal = ('environment_terminated', 'environment_step_limit', 'turn_limit', 'output_token_limit', 'context_token_limit', 'model_error')
    expected = {(job['method'], task) for job in old['jobs'] for task in job['task_ids']}
    expected.update(tuple(key.split('/', 1)) for key in (old.get('continuation') or {}).get('inherited_completed', {}))
    for path in sorted((source / 'results/episodes').glob('*/*/episode-summary.json')):
        episode = json.loads(path.read_text())
        identity = (episode['method'], episode['task_id'])
        if identity not in expected or path.parent.name != identity[1] or path.parent.parent.name != identity[0]:
            raise ValueError('Unexpected source episode')
        key = '/'.join(identity)
        if episode['termination'] in terminal:
            completed[key] = str(path.parent)
        elif episode['termination'] in ('interrupted', 'infrastructure_error', 'budget_exhausted'):
            unfinished[key] = str(path.parent)
        else:
            raise ValueError('Source episode is not terminal')
        names = ['episode-summary.json', 'responses.jsonl', 'events.jsonl']
        if key in unfinished:
            names.append('requests.jsonl')
        for name in names:
            snapshot[str(path.parent / name)] = base.sha256(path.parent / name)
    if len(completed) != summary['completed_episodes'] or len(completed) + len(unfinished) != summary['started_episodes']:
        raise ValueError('Source summary does not match archived episodes')
    segments = dict((old.get('continuation') or {}).get('execution_segments', {}))
    segments[old['run_tag']] = old['workers']
    return {'source_run': str(source), 'source_run_tag': old['run_tag'], 'original_deadline': deadline,
            'remove_time_limit': no_time_limit,
            'time_limit_authorization': 'User explicitly requested no fixed runtime limit on 2026-10-24' if no_time_limit else None,
            'inherited_completed': completed, 'resume_from': unfinished, 'source_snapshot': snapshot,
            'previous_workers': old['workers'], 'previous_error': summary.get('error'), 'execution_segments': segments,
            'policy': 'Reuse terminal episodes; replay saved actions to restore unfinished turns; retain every previous response and failure cost'}


def validate_capacity(path, workers, proof):
    checked = json.loads(path.read_text())
    run = json.loads((path.parent / 'run.json').read_text())
    comparison = checked.get('comparison') or {}
    if (checked.get('check_passed') is not True or checked.get('exit_code') != 0
            or checked.get('responses') != 6 or not comparison.get('passed')
            or comparison.get('request_count') != 2 or len(comparison.get('comparisons', [])) != 4
            or run.get('workers') != workers):
        raise ValueError('Successful 57/64-image capacity evidence is required')
    # The episode recovery driver can change independently of model arithmetic.
    for name, digest in proof['source_hashes'].items():
        if name.startswith('sdbench/backends/') or name in ('sdbench/runtime.py', 'sdbench/worker.py', 'sdbench/stream_worker.py', 'sdbench/client.py'):
            if run['source_hashes'].get(name) != digest:
                raise ValueError('Capacity evidence backend changed: ' + name)
    for key in ('protocol_hashes', 'worker_environment', 'controller_environment'):
        if run[key] != proof[key]:
            raise ValueError('Capacity evidence is stale: ' + key)


def prepare(*, mode, pairs, hours=None, cpu_summary=None, gpu_summary=None, split_layer=24,
            continue_from=None, capacity_summary=None, recovery_summary=None, reference_check=None,
            no_time_limit=False):
    if no_time_limit and (mode != 'formal' or hours is not None):
        raise ValueError('No time limit is a formal setting and cannot be combined with hours')
    if hours is not None and (isinstance(hours, bool) or not math.isfinite(hours) or hours <= 0):
        raise ValueError('Hours must be a positive finite number or omitted')
    if mode == 'check' and (hours is None or hours > 1):
        raise ValueError('Check budget must be positive and at most 1 hour')
    groups = pair_devices(pairs)
    if split_layer not in (12, 16, 20, 24):
        raise ValueError('Unsupported explicit decoder-layer split')
    protocol, samples, workers = base.load_protocol(ROOT)
    proof = base.evidence(ROOT)
    for worker in workers.values():
        worker['target_split_layer'] = split_layer
    continuation = None
    if continue_from is not None:
        if mode != 'formal':
            raise ValueError('Continuation is only a formal operation')
        continuation = continuation_plan(continue_from, proof, workers, groups, no_time_limit=no_time_limit)
        if recovery_summary is None:
            raise ValueError('Continuation requires a saved CPU state-replay check')
        restored = json.loads(recovery_summary.read_text())
        if (restored.get('check_passed') is not True or restored.get('exit_code') != 0
                or restored.get('source_run') != continuation['source_run']
                or restored.get('source_summary_sha256') != base.sha256(continue_from / 'summary.json')
                or {c['key'] for c in restored.get('checks', []) if c.get('passed')} != set(continuation['resume_from'])):
            raise ValueError('Recovery state evidence does not match the failed campaign')
        for key, value in proof.items():
            if restored.get(key) != value:
                raise ValueError('Recovery state evidence is stale: ' + key)
    if mode == 'formal':
        if cpu_summary is None or gpu_summary is None:
            raise ValueError('CPU and paired GPU validation summaries are required')
        base.validate_validation(json.loads(cpu_summary.read_text()), proof)
        checked = json.loads(gpu_summary.read_text())
        expected = {'check_passed': True, 'exit_code': 0, 'run_type': 'smoke',
                    'groups': groups, 'workers': workers, 'models_full_sha256_verified': True,
                    'source_hashes': proof['source_hashes'], 'protocol_hashes': proof['protocol_hashes'],
                    'controller_environment': proof['controller_environment'],
                    'worker_environment': proof['worker_environment'],
                    'model_manifest_sha256': base.sha256(ROOT / 'models/manifest.json')}
        for key, value in expected.items():
            if checked.get(key) != value:
                raise ValueError('GPU evidence is stale or incompatible: ' + key)
        comparison = checked.get('comparison', {})
        if (comparison.get('passed') is not True or comparison.get('request_count') != 4
                or comparison.get('worker_count') != len(groups) * 3
                or len(comparison.get('comparisons', [])) != (len(groups) * 3 - 1) * 4):
            raise ValueError('Incomplete multi-pair decode validation')
        if split_layer != 24:
            if capacity_summary is None:
                raise ValueError('Rebalanced formal placement requires capacity evidence')
            validate_capacity(capacity_summary, workers, proof)
            reference = checked.get('placement_reference_comparison') or {}
            if reference.get('passed') is not True or len(reference.get('comparisons', [])) != 4:
                raise ValueError('Rebalanced placement must match the original validated outputs')
    run_type = 'smoke' if mode == 'check' else 'formal'
    tag = base.new_tag('balrog-paired-' + mode)
    out, launch_id, logs = base.create_archive(ROOT, run_type, tag)
    temporary = base.temporary_directory(ROOT, run_type, tag)
    for name in ('workers', 'results', 'results/workers', 'results/claims', 'results/groups'):
        base.directory(out / name, 'Paired-run artifacts; see the parent run.json for inputs and ownership.')
    if mode == 'formal':
        base.directory(out / 'results/episodes', 'Method directories contain frozen task episodes and observations.')
    for name in ('profiles.json', 'samples.jsonl', 'sample-audit.json'):
        shutil.copyfile(ROOT / 'repro/balrog' / name, out / name)
    config = base.materialize_config(protocol, root=ROOT, gpu_uuid=groups[0][0]['uuid'], budget_hours=hours)
    if continuation and not no_time_limit and continuation['original_deadline'] is not None:
        if config['absolute_deadline'] is None or datetime.fromisoformat(config['absolute_deadline']) > datetime.fromisoformat(continuation['original_deadline']):
            config['absolute_deadline'] = continuation['original_deadline']
    config['profiles_path'] = str(out / 'profiles.json')
    base.write_json(out / 'config.json', config, exclusive=True)
    for method, worker in workers.items():
        base.write_json(out / 'workers' / (method + '.json'), worker, exclusive=True)
    if mode == 'check':
        with (out / 'requests.jsonl').open('x') as stream:
            for request in check_requests():
                stream.write(json.dumps(request) + '\n')
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)]
    jobs = jobs_for(samples)
    if continuation:
        jobs = remaining_jobs(jobs, continuation['inherited_completed'])
        base.directory(out / 'results/episodes', 'Terminal episodes link to the source campaign; unfinished episodes are restored into new directories.')
        for key, source_episode in continuation['inherited_completed'].items():
            destination = out / 'results/episodes' / key
            base.directory(destination.parent, 'One directory per task. Source campaign symlinks retain completed results without repeating inference.')
            destination.symlink_to(Path(source_episode), target_is_directory=True)
    run = {'run_tag': tag, 'run_type': run_type, 'mode': mode, 'created_at': base.now().isoformat(),
           'purpose': 'Verify paired FP32 decoding on every pair' if mode == 'check' else
                      'Repeat the frozen 300 BALROG trajectories using four independent GPU pairs',
           'question': 'Compare AR/EAGLE-3/DFlash acceptance and timing under unchanged precision and task budgets',
           'command': command, 'groups': groups, 'workers': workers, 'jobs': jobs,
           'config_snapshot': 'config.json', 'source_versions': base.repository_versions(ROOT),
           'model_manifest_sha256': base.sha256(ROOT / 'models/manifest.json'),
           'budget': {'wall_hours': hours, 'deadline': config['absolute_deadline'], 'automatic_retries': 0,
                      'gpu_count': len(groups) * 2, 'max_episodes': 300 if mode == 'formal' else 0,
                      'check_requests': len(groups) * 12 if mode == 'check' else 0,
                      'check_output_tokens_per_request': 32 if mode == 'check' else None},
           'seed': protocol['sampler_seed'], 'validation': {'cpu': str(cpu_summary), 'gpu': str(gpu_summary), 'capacity': str(capacity_summary), 'recovery': str(recovery_summary)},
           'metrics': 'All responses including failures/truncation; aggregate counts, not averages of rates',
           'acceptance': 'All paired exact-output comparisons pass' if mode == 'check' else
                         'All 300 distinct method/task episodes terminal; workers and controller exit successfully',
           'hardware_change': 'Two contiguous decoder partitions, FP32 target/draft and BF16 vision retained',
           'scheduling_change': '15 original 20-task method blocks claimed once by idle GPU pairs; concurrent blocks',
           'logs': logs, 'launch_id': launch_id, 'temporary_directory': str(temporary),
           'tmux_session': 'paired-' + tag, **proof}
    if reference_check is not None:
        reference_check = reference_check.resolve()
        checked = json.loads(reference_check.read_text())
        if not checked.get('check_passed') or checked.get('exit_code') != 0:
            raise ValueError('Original placement reference must have passed')
        for name, digest in proof['source_hashes'].items():
            if name.startswith('sdbench/backends/') and checked['source_hashes'].get(name) != digest:
                raise ValueError('Original reference backend source changed')
        run['reference_check'] = str(reference_check)
        run['reference_sha256'] = base.sha256(reference_check)
    if continuation:
        run['continuation'] = continuation
        run['scheduling_change'] = 'Remaining tasks retain original block/method order and use chunks of at most five tasks claimed by idle GPU pairs'
        run['budget']['inherited_completed_episodes'] = len(continuation['inherited_completed'])
        run['budget']['max_new_episodes'] = sum(len(job['task_ids']) for job in jobs)
        run['budget']['wall_hours'] = None if config['absolute_deadline'] is None else (datetime.fromisoformat(config['absolute_deadline']) - base.now()).total_seconds() / 3600
        run['purpose'] = 'Complete remaining frozen BALROG trajectories from archived terminal results and restored unfinished states'
        run['metrics'] += '; report original and recovered placement segments separately'
        base.write_json(continue_from / 'continuation-owner.json', {'run_dir': str(out), 'run_tag': tag,
            'created_at': base.now().isoformat()}, exclusive=True)
    base.write_json(out / 'run.json', run, exclusive=True)
    launcher = ('#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
        + 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
        + 'export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg\n'
        + 'export TMPDIR=' + shlex.quote(str(temporary)) + '\n'
        + 'export MPLCONFIGDIR=' + shlex.quote(str(temporary / 'matplotlib')) + '\n'
        + 'exec bash scripts/launch_job.sh ' + shlex.join([tag, logs['status'], *command])
        + ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n')
    (out / 'launch.sh').write_text(launcher)
    frozen = ['run.json', 'config.json', 'profiles.json', 'samples.jsonl', 'sample-audit.json', 'launch.sh']
    frozen += [f'workers/{method}.json' for method in workers]
    if mode == 'check':
        frozen.append('requests.jsonl')
    base.write_json(out / 'seal.json', {name: base.sha256(out / name) for name in frozen}, exclusive=True)
    base.write_json(out / 'summary.json', {'run_tag': tag, 'run_type': run_type,
                                          'state': 'prepared', 'exit_code': None}, exclusive=True)
    base.index_run(ROOT, out, run_type, logs)
    return out


def verify(out):
    run = json.loads((out / 'run.json').read_text())
    for name, digest in json.loads((out / 'seal.json').read_text()).items():
        if base.sha256(out / name) != digest:
            raise ValueError('Frozen input changed: ' + name)
    current = base.evidence(ROOT)
    for key in ('source_hashes', 'protocol_hashes', 'controller_environment', 'worker_environment'):
        if run[key] != current[key]:
            raise ValueError('Environment or source changed: ' + key)
    if run['budget']['deadline'] is not None and datetime.fromisoformat(run['budget']['deadline']) <= base.now():
        raise ValueError('Run budget has expired')
    for path, digest in (run.get('continuation') or {}).get('source_snapshot', {}).items():
        if base.sha256(path) != digest:
            raise ValueError('Continuation source artifact changed: ' + path)
    return run


def group_execute(out, group_index):
    from scripts.decode.run_decode_matrix import wait_gpu
    from sdbench.balrog_formal import run_episode
    from sdbench.client import StreamWorkerClient
    run = verify(out)
    pair = run['groups'][group_index]
    uuids = [device['uuid'] for device in pair]
    config = json.loads((out / 'config.json').read_text())
    samples = {sample['task_id']: sample for sample in
               (json.loads(line) for line in (out / 'samples.jsonl').read_text().splitlines())}
    group_name = f'group-{group_index}'
    progress_path = out / f'live-{group_name}.json'
    def progress(**values):
        base.write_json(progress_path, dict(values, group=group_index, gpu_uuids=uuids, updated_at=base.now().isoformat()))
    seconds = 0 if run['budget']['deadline'] is None else datetime.fromisoformat(run['budget']['deadline']).timestamp() - time.time()
    code, error, jobs_done = 1, None, []
    try:
        with _signals(seconds):
            jobs = ([{'key': f'{group_name}-{method}', 'method': method} for method in base.METHODS]
                    if run['mode'] == 'check' else run['jobs'])
            for job in jobs:
                key, method = job['key'], job['method']
                claim = out / 'results/claims' / (key + '.json')
                try:
                    base.write_json(claim, {'group': group_index, 'pid': os.getpid(), 'job': job}, exclusive=True)
                except FileExistsError:
                    continue
                progress(stage='waiting_gpu', job=key)
                prefix = run['logs']['launcher'].removesuffix('.launcher.log') + '.' + key
                with Path(prefix + '.wait.log').open('x') as wait_log:
                    for device_uuid in uuids:
                        wait_gpu(device_uuid, 42000, 300, wait_log)
                client = StreamWorkerClient(python='envs/gemma/bin/python', config=out / 'workers' / (method + '.json'),
                    gpu_uuid=uuids[0], gpu_uuids=uuids, log_path=prefix + '.worker.log',
                    output_path=out / 'results/workers' / (key + '.jsonl'), cwd=ROOT,
                    request_timeout=900 if run['mode'] == 'check' else None)
                expected_errors = 0
                client.__enter__()
                try:
                    base.write_json(out / 'results/workers' / (key + '.process.json'),
                        {'pid': client.process.pid, 'command': client.command,
                         'worker_session': client.worker_session}, exclusive=True)
                    progress(stage='loading', job=key, worker_pid=client.process.pid)
                    if run['mode'] == 'check':
                        for request in check_requests():
                            client.send(request)
                            progress(stage='checked', job=key, request_id=request['request_id'], worker_pid=client.process.pid)
                    else:
                        warmup = json.loads(json.dumps(config['warmup']))
                        warmup['request_id'] = run['run_tag'] + ':' + key + ':warmup'
                        client.send(warmup)
                        consecutive_errors = 0
                        for task_id in job['task_ids']:
                            base.directory(out / 'results/episodes' / method, 'One directory per frozen task, with observations and metrics.')
                            episode = run_episode(sample=samples[task_id], config=config, infer=client.send,
                                output_dir=out / 'results/episodes' / method / task_id,
                                run_tag=run['run_tag'], method=method,
                                worker_output=out / 'results/workers' / (key + '.jsonl'), progress=progress,
                                resume_from=(run.get('continuation') or {}).get('resume_from', {}).get(method + '/' + task_id))
                            if episode['termination'] in ('model_error', 'context_token_limit'):
                                expected_errors += 1
                            consecutive_errors = consecutive_errors + 1 if episode['termination'] == 'model_error' else 0
                            if consecutive_errors >= 3:
                                raise RuntimeError('Three consecutive model errors; diagnosis required')
                finally:
                    worker_code = client.close()
                    base.write_json(out / 'results/workers' / (key + '.exit.json'),
                        {'exit_code': worker_code, 'expected_response_errors': expected_errors,
                         'finished_at': base.now().isoformat(), 'group': group_index})
                if worker_code != 0 and not (worker_code == 1 and expected_errors):
                    raise RuntimeError(f'Unexpected worker exit: {worker_code}')
                jobs_done.append(key)
            code = 0
    except BaseException as exc:
        code = 75 if isinstance(exc, BudgetExpired) else 130 if isinstance(exc, (RunInterrupted, KeyboardInterrupt)) else 1
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
    finally:
        base.write_json(out / 'results/groups' / (group_name + '.json'),
            {'group': group_index, 'exit_code': code, 'jobs_done': jobs_done,
             'finished_at': base.now().isoformat(), 'error': error})
        progress(stage='completed' if code == 0 else 'failed', exit_code=code, error=error)
    return code


def cleanup_owned_workers(out):
    """Reap workers after group shutdown, matching their unique session argv."""
    for path in (out / 'results/workers').glob('*.process.json'):
        saved = json.loads(path.read_text())
        pid = saved['pid']
        try:
            argv = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
            if argv != saved['command'] or saved['worker_session'] not in argv:
                continue
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass


def execute(out):
    from sdbench.balrog_formal import summarize_run
    run = verify(out)
    base.write_json(out / 'started.json', {'pid': os.getpid(), 'started_at': base.now().isoformat()}, exclusive=True)
    processes, handles = [], []
    code, error, comparison, verified_models, placement_comparison = 1, None, None, False, None
    try:
        if run['mode'] == 'check':
            from scripts.reproduction.bootstrap_reproduction import verify as verify_resources
            base.write_json(out / 'resource-verification.json', verify_resources(ROOT), exclusive=True)
            verified_models = True
        seconds = 0 if run['budget']['deadline'] is None else datetime.fromisoformat(run['budget']['deadline']).timestamp() - time.time()
        with _signals(seconds):
            for group_index in range(len(run['groups'])):
                path = run['logs']['launcher'].removesuffix('.launcher.log') + f'.group-{group_index}.log'
                handle = Path(path).open('x', buffering=1)
                handles.append(handle)
                command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'group',
                           '--run-dir', str(out), '--group-index', str(group_index)]
                processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
            while any(process.poll() is None for process in processes):
                failed = [process.returncode for process in processes if process.poll() not in (None, 0)]
                if failed:
                    raise RuntimeError('A paired group failed; stopping the campaign for diagnosis')
                base.write_json(out / 'live.json', {'stage': 'running', 'updated_at': base.now().isoformat(),
                    'groups': [json.loads(p.read_text()) for p in sorted(out.glob('live-group-*.json'))]})
                if run['mode'] == 'formal':
                    summarize_run(out, run, state='running')
                time.sleep(5)
            if any(process.returncode != 0 for process in processes):
                raise RuntimeError('A paired group did not exit successfully')
        if run['mode'] == 'check':
            from sdbench.runner import compare_matrix
            records, configs, references = {}, {}, {}
            for group_index in range(len(run['groups'])):
                for method in base.METHODS:
                    name = f'group-{group_index}-{method}'
                    records[name] = [json.loads(line) for line in (out / 'results/workers' / (name + '.jsonl')).read_text().splitlines()]
                    configs[name] = run['workers'][method]
                    if method != 'ar':
                        references[name] = f'group-{group_index}-ar'
                    elif group_index:
                        references[name] = 'group-0-ar'
            comparison = compare_matrix(check_requests(), records, references, worker_configs=configs)
            if not comparison['passed']:
                raise RuntimeError('Paired AR/SD or cross-pair exact-output comparison failed')
            if run.get('reference_check'):
                reference_path = Path(run['reference_check'])
                if base.sha256(reference_path) != run['reference_sha256']:
                    raise ValueError('Original placement reference changed')
                previous = [json.loads(line) for line in (reference_path.parent / 'results/workers/group-0-ar.jsonl').read_text().splitlines()]
                current = json.loads(json.dumps(records['group-0-ar']))
                # Keep original artifacts intact; ignore only the intentional device-placement metadata difference.
                for row in previous + current:
                    row['response']['metadata']['comparison'].pop('target_placement', None)
                placement_comparison = compare_matrix(check_requests(), {'previous': previous, 'current': current},
                    {'current': 'previous'})
                if not placement_comparison['passed']:
                    raise RuntimeError('Rebalanced placement differs from original FP32 outputs')
        code = 0
    except BaseException as exc:
        code = 75 if isinstance(exc, BudgetExpired) else 130 if isinstance(exc, (KeyboardInterrupt, RunInterrupted)) else 1
        error = {'type': type(exc).__name__, 'message': str(exc)}
        traceback.print_exc()
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        cleanup_owned_workers(out)
        for handle in handles:
            handle.close()
        if run['mode'] == 'check':
            summary = {**{key: run[key] for key in ('run_tag', 'run_type', 'groups', 'workers', 'source_hashes',
                'protocol_hashes', 'controller_environment', 'worker_environment', 'model_manifest_sha256')},
                'check_passed': code == 0, 'exit_code': code, 'comparison': comparison,
                'models_full_sha256_verified': verified_models, 'error': error, 'logs': run['logs'],
                'placement_reference_comparison': placement_comparison,
                'finished_at': base.now().isoformat()}
            base.write_json(out / 'summary.json', summary)
        else:
            summary = summarize_run(out, run, state='completed' if code == 0 else 'diagnosis_required', exit_code=code, error=error)
            if code == 0 and summary['completed_episodes'] != 300:
                code = 1
                summarize_run(out, run, state='diagnosis_required', exit_code=code, error='Incomplete 300-episode matrix')
        base.write_json(out / 'live.json', {'stage': 'completed' if code == 0 else 'failed', 'exit_code': code,
                                           'finished_at': base.now().isoformat()})
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'formal', 'launch', 'execute', 'group'))
    parser.add_argument('--pairs', default='0,5;1,2;3,4;6,7')
    parser.add_argument('--hours', type=float, help='Optional explicit formal runtime limit; checks default to one hour')
    parser.add_argument('--no-time-limit', action='store_true', help='Remove an inherited deadline after explicit user authorization')
    parser.add_argument('--cpu-summary', type=Path)
    parser.add_argument('--gpu-summary', type=Path)
    parser.add_argument('--capacity-summary', type=Path)
    parser.add_argument('--split-layer', type=int, default=24)
    parser.add_argument('--continue-from', type=Path)
    parser.add_argument('--recovery-summary', type=Path)
    parser.add_argument('--reference-check', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--group-index', type=int)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    if args.mode in ('execute', 'group', 'launch'):
        if args.run_dir is None:
            parser.error('--run-dir is required')
        out = args.run_dir.resolve()
    else:
        out = prepare(mode=args.mode, pairs=args.pairs,
                      hours=args.hours if args.hours is not None else (1 if args.mode == 'check' else None),
                      cpu_summary=args.cpu_summary, gpu_summary=args.gpu_summary, split_layer=args.split_layer,
                      continue_from=args.continue_from, capacity_summary=args.capacity_summary,
                      recovery_summary=args.recovery_summary, reference_check=args.reference_check,
                      no_time_limit=args.no_time_limit)
    if args.mode == 'execute':
        return execute(out)
    if args.mode == 'group':
        if args.group_index is None or not 0 <= args.group_index < len(verify(out)['groups']):
            parser.error('--group-index must select a configured group')
        return group_execute(out, args.group_index)
    run = verify(out)
    if args.launch or args.mode == 'launch':
        if (out / 'started.json').exists() or Path(run['logs']['launcher']).exists():
            raise ValueError('This run was already launched; create a new run')
        subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                        'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'summary': str(out / 'summary.json'),
                      'tmux_session': run['tmux_session'], 'logs': run['logs']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
