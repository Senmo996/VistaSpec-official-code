"""Checked handover of unfinished Gemma collection to the cached worker; preserve cold timings."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method import gemma_formal as formal, runs

PRODUCTION = ['scripts/method/gemma_cached_backend.py', 'scripts/method/gemma_cache_worker.py',
              'scripts/method/gemma_cache_rollout.py']


def prepare(parent, long_gate, stream_gate):
    out, run = runs.archive('debug', 'gemma-cache-handover', 'profile')
    directory(out / 'results', '# Cache handover evidence\n\nplan.json records the exact formal runs and unchanged '
        'measurement configuration; result.json records launch IDs and resources. No subdirectories.')
    run.update(purpose='After bounded cache validation, resume unfinished formal collections with verified prefix '
        'reuse and three GPU pairs; retain original BF16 five-method cold-request measurement.',
        parent=str(parent.resolve()), validation_runs=[str(long_gate.resolve()), str(stream_gate.resolve())],
        budget=dict(project_gpu_limit=7, assigned_gpu_pool=[0, 1, 2, 3, 4, 5], extra_gpus_authorized=2,
                    new_samples=0, automatic_retries=0, wall_clock_limit=None),
        acceptance='Both cache gates succeed with matching production sources, BF16 configs stay fixed, all '
            'previous histories are preserved, renewed coordinator dispatches three owned GPU pairs.',
        source_hashes={p: digest(ROOT / p) for p in [*PRODUCTION, str(Path(__file__).relative_to(ROOT))]})
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    run['logs']['wait'] = prefix + '.wait.log'
    runs.seal(out, run, ['/usr/bin/python3', '-B', '-u', __file__, 'execute', '--run-dir', out])
    runs.launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


def wait_gate(out, wait):
    run = formal.read(out / 'run.json')
    while not Path(run['logs']['status']).exists():
        if subprocess.run(['tmux', 'has-session', '-t', '=' + run['tmux_session']], capture_output=True).returncode:
            raise RuntimeError('Validation disappeared without status: ' + str(out))
        wait.write(now() + ' waiting for ' + out.name + '; interval_s=30\n'); wait.flush()
        time.sleep(30)
    summary = formal.read(out / 'summary.json')
    if not summary.get('adoption_ready') or not summary.get('check_passed') or \
            'exit_code=0\n' not in Path(run['logs']['status']).read_text():
        raise RuntimeError('Validation not accepted: ' + str(out))
    for p in PRODUCTION:
        if p in run['source_hashes'] and digest(ROOT / p) != run['source_hashes'][p]:
            raise RuntimeError('Validated production source changed: ' + p)
    return run


def stop_controller(out, action):
    run = formal.read(out / 'run.json')
    if subprocess.run(['tmux', 'has-session', '-t', '=' + run['tmux_session']], capture_output=True).returncode:
        return
    found = []
    for line in subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()[1:]:
        pid, command = line.strip().split(None, 1)
        if ('/scripts/method/gemma_formal.py ' + action + ' --run-dir ' + str(out)) in command and \
                'scripts/launch_job.sh' not in command:
            found.append(int(pid))
    if len(found) != 1:
        raise RuntimeError('Expected one owned controller: ' + str(found))
    print(now(), 'SIGINT controlled handover', action, out.name, found[0], flush=True)
    os.kill(found[0], signal.SIGINT)
    # Finite shutdown diagnostic, not an experiment wall-clock limit.
    for _ in range(90):
        alive = subprocess.run(['tmux', 'has-session', '-t', '=' + run['tmux_session']], capture_output=True).returncode == 0
        if not alive and Path(run['logs']['status']).exists():
            print(now(), 'controller exited', out.name, Path(run['logs']['status']).read_text().strip(), flush=True)
            return
        time.sleep(1)
    raise RuntimeError('Controlled shutdown not confirmed: ' + str(out))


def execute(out):
    audit = formal.read(out / 'run.json'); code, error, result = 1, None, {}
    try:
        for p, sha in audit['source_hashes'].items():
            if digest(ROOT / p) != sha:
                raise ValueError('Handover source changed: ' + p)
        with Path(audit['logs']['wait']).open('x') as wait:
            for value in audit['validation_runs']:
                wait_gate(Path(value), wait)
        parent = Path(audit['parent']); run = formal.read(parent / 'run.json')
        plan = []
        for value in run['jobs']['formal']:
            child = Path(value); job = formal.read(child / 'run.json'); formal.check_sources(job)
            if job['rollout_config']['dtype'] != 'bfloat16' or any(c['dtype'] != 'bfloat16' for c in job['configs'].values()):
                raise ValueError('User-selected BF16 config changed')
            plan.append(dict(run_dir=value, benchmark=job['benchmark'],
                preserve_measurement=(child / 'results/data.json').exists(),
                configs=job['configs'], budget=job['budget'], launch_id=job['launch_id']))
        write(out / 'results/plan.json', plan, exclusive=True)
        stop_controller(parent, 'coordinate')
        reason = 'User-authorized BF16 collection prefix reuse after long-cache and stream-trajectory checks; '
        reason += 'numerical output differences reported only. Extra GPU pair 4/5 authorized 2026-11-17. '
        reason += 'Five-method cold-request measurement inputs/configs remain unchanged.'
        for entry in plan:
            child = Path(entry['run_dir'])
            # Recheck at handover: never interrupt an already-started formal measurement.
            if (child / 'results/data.json').exists():
                result[child.name] = dict(preserved_measurement=True)
                continue
            stop_controller(child, 'execute')
            job = formal.read(child / 'run.json')
            if (child / 'results/data.json').exists():
                raise RuntimeError('Collection transitioned to measurement during shutdown; diagnose before restarting')
            data = ROOT / 'outputs/data' / (job['benchmark'] + '-gemma4') / child.name
            if (data / 'manifest.json').exists():
                snapshot = data / ('manifest.' + job['launch_id'] + '.json')
                write(snapshot, formal.read(data / 'manifest.json'), exclusive=True)
                job.setdefault('preserved_manifests', []).append(dict(path=str(snapshot), sha256=digest(snapshot)))
            job['rollout_config'] = dict(job['rollout_config'], collection_cache='verified_prompt_prefix_v1')
            job['collection_optimization'] = dict(validation_runs=audit['validation_runs'],
                adoption_run=str(out), applied_at=now(), dtype='bfloat16',
                equality_policy='User explicitly accepts numerical output differences; exact prefix/image identity remains required.')
            job['command'][3] = str(ROOT / 'scripts/method/gemma_cache_rollout.py')
            job.update(gpu=None, gpu_uuid=None, gpu_indices=[], gpu_uuids=[])
            job['budget']['project_gpu_limit'] = 7
            formal.renew_launch(child, job, reason)
            job['source_hashes'].update({p: digest(ROOT / p) for p in PRODUCTION})
            assert job['configs'] == entry['configs']
            write(child / 'run.json', job); write(child / 'worker.json', job['rollout_config'])
            result[child.name] = dict(launch_id=job['launch_id'], tmux_session=job['tmux_session'], logs=job['logs'])
        run.update(gpu_pool=[2, 3, 0, 1, 4, 5], gpu_pair_candidates=[[2, 3], [0, 1], [4, 5]],
            gpus_per_job=2, collection_optimization=dict(adoption_run=str(out), validation_runs=audit['validation_runs']))
        run['budget'].update(project_gpu_limit=7, active_benchmark_jobs=3, gpus_per_benchmark=2)
        for value in audit['validation_runs']:
            if formal.read(Path(value) / 'run.json')['run_type'] == 'smoke' and value not in run['jobs']['smoke']:
                run['jobs']['smoke'].append(value)
        formal.renew_launch(parent, run, reason)
        run['source_hashes'].update({p: digest(ROOT / p) for p in PRODUCTION})
        write(parent / 'run.json', run)
        formal.launch_job(parent, run)
        result['coordinator'] = dict(run_dir=str(parent), tmux_session=run['tmux_session'], logs=run['logs'])
        write(out / 'results/result.json', result, exclusive=True)
        print(now(), 'cached collection coordinator started', json.dumps(result), flush=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='debug', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=audit['logs'], error=error,
        result=result, note='Completion means configuration handover and coordinator launch; verify new worker responses separately.'))
    append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: ' + ('completed' if code == 0 else 'failed') +
                f'; [summary]({out.relative_to(ROOT / "outputs")}/summary.json).')
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--long-gate', type=Path)
    parser.add_argument('--stream-gate', type=Path)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.parent, args.long_gate, args.stream_gate)
    else:
        raise SystemExit(execute(args.run_dir))
