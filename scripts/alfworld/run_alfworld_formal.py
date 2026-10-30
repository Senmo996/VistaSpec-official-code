#!/usr/bin/env python3
"""Queue a frozen 100-task ALFWorld experiment behind successful prerequisites."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, append_once, archive, directory, digest, launch, now, prepare_launcher, write
from scripts.alfworld.alfworld_text import open_game, signature
from scripts.alfworld.alfworld_formal import METHODS, read, select_samples, jobs_for, exit_status, completion_gate, episode, summarize
sys.path.insert(0, str(ROOT))
from sdbench.client import StreamWorkerClient, WorkerResponseError
from sdbench.crafter_worker import normalize_worker_record
from sdbench.formal_run import _signals
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction.reproduce_balrog_parallel import pair_devices, cleanup_owned_workers
from scripts.decode.run_decode_matrix import wait_gpu


def controller_sources():
    return {str(p.relative_to(ROOT)): digest(p) for p in
        [Path(__file__).resolve(), ROOT / 'scripts/alfworld/alfworld_formal.py', ROOT / 'scripts/alfworld/alfworld_text.py', ROOT / 'scripts/common/alfworld_runs.py']}


def initialize_sample(value):
    sample, dataset = value
    env, _, obs = open_game(sample, dataset)
    try:
        return {**sample, 'initial_signature': signature(obs), 'initial_observation': obs}
    finally:
        env.close()


def inspect_prerequisites(run):
    supervisor = Path(run['prerequisites']['balrog_supervisor'])
    info = read(supervisor / 'live.json') if (supervisor / 'live.json').exists() else {}
    balrog = Path(info.get('active_run') or run['prerequisites']['balrog_run'])
    bmeta, bsummary = read(balrog / 'run.json'), read(balrog / 'summary.json')
    bcode = exit_status(bmeta['logs']['status'])
    # A failed child can still be replaced by the already-authorized supervisor.
    if bcode not in (None, 0):
        supervisor_meta = read(supervisor / 'run.json')
        supervisor_code = exit_status(supervisor_meta['logs']['status'])
        if supervisor_code is None:
            alive = subprocess.run(['tmux', 'has-session', '-t', supervisor_meta['tmux_session']], capture_output=True).returncode == 0
            if not alive:
                raise RuntimeError('BALROG supervisor disappeared without final status')
            bready = False
        else:
            raise RuntimeError('BALROG failed and its recovery supervisor has stopped')
    else:
        bready = completion_gate(bsummary, bcode, 'balrog')
    smoke = Path(run['prerequisites']['alfworld_smoke'])
    smeta, ssummary = read(smoke / 'run.json'), read(smoke / 'summary.json')
    scode = exit_status(smeta['logs']['status'])
    sready = completion_gate(ssummary, scode, 'alfworld')
    for ready, meta, kind in ((bready, bmeta, 'BALROG'), (sready, smeta, 'ALFWorld smoke')):
        if not ready and exit_status(meta['logs']['status']) is None:
            if subprocess.run(['tmux', 'has-session', '-t', meta['tmux_session']], capture_output=True).returncode != 0:
                raise RuntimeError(kind + ' session disappeared without final status')
    return bready and sready, {'balrog_run': str(balrog), 'balrog_ready': bready,
        'balrog_completed': bsummary.get('completed_episodes'), 'alfworld_ready': sready,
        'alfworld_state': ssummary.get('state'), 'alfworld_completed_methods': list(ssummary.get('episodes', {})),
        'summary_paths': [str(balrog / 'summary.json'), str(smoke / 'summary.json')],
        'status_paths': [bmeta['logs']['status'], smeta['logs']['status']]}


def verify(out, run):
    for name, sha in run['source_hashes'].items():
        if digest(ROOT / name) != sha:
            raise ValueError('Frozen source changed: ' + name)
    for name, sha in run['input_hashes'].items():
        if digest(name) != sha:
            raise ValueError('Frozen input changed: ' + name)
    if digest(Path(run['dataset']) / 'manifest.json') != run['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest changed')
    if base.controller_environment() != run['controller_environment'] or base.worker_environment(ROOT) != run['worker_environment']:
        raise ValueError('CPU or GPU environment changed while waiting')


def prepare(args):
    check = read(args.check_summary)
    if check.get('check_passed') is not True or check.get('exit_code') != 0 or check.get('controller_sources') != controller_sources():
        raise ValueError('Current formal harness requires a passing CPU protocol/gate check')
    smoke, balrog, supervisor = args.smoke_run.resolve(), args.balrog_run.resolve(), args.supervisor.resolve()
    smeta = read(smoke / 'run.json')
    dataset = Path(smeta['dataset'])
    samples, audit = select_samples(dataset)
    workers = {m: read(smoke / 'workers' / (m + '.json')) for m in METHODS}
    groups = pair_devices('0,5;1,2;3,4;6,7')
    out, run = archive('alfworld-100-paired-formal', run_type='formal')
    frozen = directory(out / 'workers', '# Worker configurations\n\nAR, EAGLE-3 and DFlash configurations are copied from the successful development protocol.')
    for m in METHODS:
        write(frozen / (m + '.json'), workers[m], exclusive=True)
    write(out / 'selected-samples.json', samples, exclusive=True)
    write(out / 'sampling-audit.json', audit, exclusive=True)
    tmp = directory(ROOT / 'outputs/tmp/formal' / out.name, '# Formal ALFWorld temporary files\n\nNative environment scratch files are isolated by this RUN_TAG; no experiment outputs belong here.')
    source_hashes = {**base.source_hashes(ROOT), **controller_sources(), 'scripts/alfworld/run_alfworld_text.py': digest(ROOT / 'scripts/alfworld/run_alfworld_text.py')}
    cpu_environment = base.controller_environment()
    run.update(purpose='Measure AR/EAGLE-3/DFlash on the same 100 fixed ALFWorld unseen text tasks after BALROG and ALFWorld development checks finish',
        authorization='User requested immediate automatic start after BALROG completion and ALFWorld test completion, with 100 tasks',
        questions=['How do decode acceptance and model latency change over a text Agent trajectory?',
                   'Do the methods retain task outcomes under identical target model, input task and generation protocol?'],
        dataset=str(dataset), dataset_manifest_sha256=digest(dataset / 'manifest.json'), sampler_seed=20261024,
        sampling=audit, generation=smeta['generation'], max_turns=smeta['max_turns'], methods=list(METHODS), groups=groups,
        workers=workers, jobs=jobs_for(samples),
        budget={'tasks': 100, 'episodes': 300, 'gpu_count': 8, 'gpu_pairs': 4, 'max_turns': 64,
                'max_new_tokens': 8192, 'max_context_tokens': 65536, 'wall_seconds': None,
                'request_seconds': None, 'oom_restarts': 3, 'other_error_retries': 0, 'poll_seconds': 5,
                'preparation_cpu_processes': 4, 'threads_per_process': 2},
        prerequisites={'balrog_run': str(balrog), 'balrog_supervisor': str(supervisor), 'alfworld_smoke': str(smoke),
                       'controller_check': str(args.check_summary.resolve())},
        acceptance=['Both prerequisites successfully exited with complete accepted artifacts',
                    'Exactly 100 unique unseen tasks and 300 unique terminal task-method results',
                    'All four GPU groups exit successfully; summaries, raw traces and status are archived'],
        metrics=['task success and termination reasons', 'completion tokens', 'model/prefill/decode and episode seconds',
                 'aggregated speculative acceptance counts and mean accepted length'],
        metric_policy='Include failed, invalid and truncated attempts; count-based acceptance aggregation; exclude loading/warmup from model latency; do not infer equal-work speedup for divergent trajectories',
        model_readiness=base.model_readiness(ROOT, workers), source_hashes=source_hashes,
        code_version=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        code_state='Working tree changes identified by the frozen source_hashes',
        controller_environment=cpu_environment, worker_environment=base.worker_environment(ROOT),
        input_hashes={str(p): digest(p) for p in [out / 'selected-samples.json', out / 'sampling-audit.json',
            args.check_summary.resolve(), smoke / 'run.json', *frozen.glob('*.json')]})
    (out / 'controller-environment.lock').write_text('\n'.join(cpu_environment['packages']) + '\n')
    prepare_launcher(out, run, [sys.executable, '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out],
        {'OMP_NUM_THREADS': 2, 'OPENBLAS_NUM_THREADS': 2, 'HF_HUB_OFFLINE': 1, 'TRANSFORMERS_OFFLINE': 1,
         'ALFWORLD_DATA': dataset, 'TMPDIR': tmp})
    launch(out, run)


class FormalWorker:
    def __init__(self, out, run, group_index, job, progress):
        self.out, self.run, self.group_index, self.job, self.progress = out, run, group_index, job, progress
        self.client, self.attempt, self.retry_rows = None, 0, []
        self.previous_oom_request = None

    def start(self):
        key = self.job['key'] + f'.attempt-{self.attempt}'
        prefix = self.run['logs']['launcher'].removesuffix('.launcher.log') + '.' + key
        devices = self.run['groups'][self.group_index]
        with Path(prefix + '.wait.log').open('x') as log:
            for device in devices:
                wait_gpu(device['uuid'], 42000, 300, log)
        self.output = self.out / 'results/workers' / (key + '.jsonl')
        self.client = StreamWorkerClient(python=ROOT / 'envs/gemma/bin/python', config=self.out / 'workers' / (self.job['method'] + '.json'),
            gpu_uuid=devices[0]['uuid'], gpu_uuids=[d['uuid'] for d in devices], log_path=prefix + '.worker.log',
            output_path=self.output, cwd=ROOT, request_timeout=None)
        self.client.__enter__()
        write(self.output.with_suffix('.process.json'), {'pid': self.client.process.pid, 'command': self.client.command,
            'worker_session': self.client.worker_session, 'group': self.group_index, 'job': self.job['key'], 'started_at': now()}, exclusive=True)
        self.progress(stage='loading', job=self.job['key'], method=self.job['method'], worker_pid=self.client.process.pid)

    def send(self, request, recover=True):
        while True:
            begin = time.perf_counter()
            try:
                record = self.client.send(request)
                return record, time.perf_counter() - begin, str(self.output)
            except WorkerResponseError as exc:
                detail = (exc.record or {}).get('response', {}).get('error', {})
                message = str(detail.get('message', '')).lower()
                oom = 'out of memory' in message and ('cuda' in message or 'outofmemoryerror' in str(detail).lower())
                if not (recover and oom) or self.previous_oom_request == request['request_id']:
                    raise
                retry = None
                for n in range(self.run['budget']['oom_restarts']):
                    path = self.out / 'results/restarts' / f'{n}.json'
                    try:
                        write(path, {'job': self.job['key'], 'request_id': request['request_id'], 'group': self.group_index,
                                     'source_worker': str(self.output), 'created_at': now()}, exclusive=True)
                        retry = n
                        break
                    except FileExistsError:
                        pass
                if retry is None:
                    raise
                row = normalize_worker_record(exc.record or {}, time.perf_counter() - begin, [])
                row.pop('raw_worker_record')
                row.update(request_id=request['request_id'], worker_output=str(self.output), retry=True)
                self.retry_rows.append(row)
                write(self.out / 'results/restarts' / f'{retry}.response.json', row, exclusive=True)
                self.previous_oom_request = request['request_id']
                self.close(failed=True)
                self.attempt += 1
                self.start()

    def close(self, failed=False):
        if self.client:
            code = self.client.close(graceful=not failed)
            write(self.output.with_suffix('.status.json'), {'exit_code': code, 'finished_at': now()}, exclusive=True)
            self.client = None
            if not failed and code != 0:
                raise RuntimeError('Worker exited with nonzero code: ' + str(code))


def group_execute(out, index):
    run = read(out / 'run.json')
    verify(out, run)
    seal = read(out / 'prepared-inputs.json')
    if digest(out / 'samples.json') != seal['samples_sha256']:
        raise ValueError('Initialized samples changed')
    samples = {s['task_id']: s for s in read(out / 'samples.json')}
    smoke = Path(run['prerequisites']['alfworld_smoke'])
    warmup = deepcopy(read(smoke / 'check-requests.json')[0])
    warmup['generation']['max_new_tokens'] = 8
    def progress(**values):
        write(out / f'live-group-{index}.json', {**values, 'group': index, 'updated_at': now()})
    code, error, current, completed_jobs = 1, None, None, []
    try:
        with _signals(0):
            for job in run['jobs']:
                try:
                    write(out / 'results/claims' / (job['key'] + '.json'), {'group': index, 'job': job, 'pid': os.getpid(), 'claimed_at': now()}, exclusive=True)
                except FileExistsError:
                    continue
                current = FormalWorker(out, run, index, job, progress)
                current.start()
                warmup['request_id'] = run['run_tag'] + ':' + job['key'] + ':warmup'
                current.send(warmup, recover=False)
                errors = 0
                for task_id in job['task_ids']:
                    result = episode(output_dir=out / 'results/episodes' / job['method'] / task_id,
                        run=run, sample=samples[task_id], method=job['method'], worker=current, progress=progress)
                    errors = errors + 1 if result['termination'] == 'model_error' else 0
                    if errors >= 3:
                        raise RuntimeError('Three consecutive model errors; diagnosis required')
                current.close(); current = None
                completed_jobs.append(job['key'])
                progress(stage='job_completed', job=job['key'], method=job['method'])
            code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    finally:
        if current:
            current.close(failed=True)
        result = {'group': index, 'exit_code': code, 'error': error, 'completed_jobs': completed_jobs, 'finished_at': now()}
        write(out / 'results/groups' / f'{index}.json', result, exclusive=True)
        progress(stage='completed' if code == 0 else 'failed', **result)
    return code


def execute(out):
    run = read(out / 'run.json')
    write(out / 'started.json', {'pid': os.getpid(), 'started_at': now()}, exclusive=True)
    code, error, processes, handles = 1, None, [], []
    initialized = False
    try:
        verify(out, run)
        results = directory(out / 'results', '# Formal ALFWorld results\n\n[episodes](episodes/README.md), [workers](workers/README.md), '
            '[claims](claims/README.md), [groups](groups/README.md), [restarts](restarts/README.md).')
        for name, desc in [('episodes', 'One directory per method and task; all raw outcomes are retained.'),
                           ('workers', 'Raw tokens/cycles, process identity and final exit status per job/attempt.'),
                           ('claims', 'Exclusive job claims prevent duplicate task-method execution.'),
                           ('groups', 'Final status per GPU pair.'), ('restarts', 'Global bounded CUDA OOM recovery claims and failed response metrics.')]:
            directory(results / name, '# ' + name + '\n\n' + desc)
        for method in METHODS:
            directory(results / 'episodes' / method, '# ' + method + ' episodes\n\nEach frozen task owns requests, responses, events and episode-summary.json.')
            append_once(results / 'episodes/README.md', f'- [{method}]({method}/README.md): frozen task episodes.')
        with _signals(0):
            write(out / 'live.json', {'stage': 'preparing_initial_states', 'updated_at': now(), 'gpu_processes_started': 0})
            selected = read(out / 'selected-samples.json')
            with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
                samples = list(pool.map(initialize_sample, [(s, run['dataset']) for s in selected]))
            write(out / 'samples.json', samples, exclusive=True)
            write(out / 'prepared-inputs.json', {'samples_sha256': digest(out / 'samples.json'), 'samples': len(samples),
                'model_calls': 0, 'prepared_at': now()}, exclusive=True)
            initialized = True
            summarize(out, run, 'waiting_prerequisites', exit_code=None)
            with Path(run['logs']['wait']).open('x') as wait_log:
                while True:
                    ready, evidence = inspect_prerequisites(run)
                    live = {'stage': 'prerequisites_ready' if ready else 'waiting_prerequisites', **evidence, 'updated_at': now(), 'poll_seconds': 5}
                    write(out / 'live.json', live)
                    wait_log.write(json.dumps(live) + '\n'); wait_log.flush()
                    if ready:
                        evidence['artifacts_sha256'] = {p: digest(p) for p in evidence['summary_paths'] + evidence['status_paths']}
                        write(out / 'prerequisite-evidence.json', evidence, exclusive=True)
                        break
                    time.sleep(5)
            verify(out, run)
            write(out / 'formal-started.json', {'started_at': now(), 'prerequisites': evidence}, exclusive=True)
            for index in range(4):
                log = Path(run['logs']['launcher'].removesuffix('.launcher.log') + f'.group-{index}.log')
                handle = log.open('x', buffering=1); handles.append(handle)
                command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'group', '--run-dir', str(out), '--group-index', str(index)]
                processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None, 0) for p in processes):
                    raise RuntimeError('A GPU group failed; stopping for diagnosis')
                summary = summarize(out, run, 'running', exit_code=None)
                write(out / 'live.json', {'stage': 'running', 'completed_episodes': summary['completed_episodes'],
                    'groups': [read(p) for p in sorted(out.glob('live-group-*.json'))], 'updated_at': now()})
                time.sleep(5)
            if any(p.returncode != 0 for p in processes):
                raise RuntimeError('A GPU group did not exit successfully')
            result = summarize(out, run, 'verifying_completion', exit_code=None)
            if result['completed_episodes'] != 300 or any(result['per_method'][m]['completed_episodes'] != 100 for m in METHODS):
                raise RuntimeError('Expected exactly 100 completed episodes per method')
            code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL); p.wait(timeout=10)
        cleanup_owned_workers(out)
        for h in handles:
            h.close()
        if initialized:
            summarize(out, run, 'completed' if code == 0 else 'diagnosis_required', exit_code=code, error=error, finished_at=now())
        else:
            write(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': 'formal', 'state': 'preparation_failed',
                'exit_code': code, 'error': error, 'completed_episodes': 0, 'finished_at': now(), 'logs': run['logs']})
        write(out / 'live.json', {'stage': 'completed' if code == 0 else 'failed', 'exit_code': code, 'error': error, 'finished_at': now()})
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'execute', 'group'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--group-index', type=int)
    p.add_argument('--check-summary', type=Path)
    p.add_argument('--smoke-run', type=Path)
    p.add_argument('--balrog-run', type=Path)
    p.add_argument('--supervisor', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a)
    elif a.mode == 'execute':
        raise SystemExit(execute(a.run_dir.resolve()))
    else:
        raise SystemExit(group_execute(a.run_dir.resolve(), a.group_index))
