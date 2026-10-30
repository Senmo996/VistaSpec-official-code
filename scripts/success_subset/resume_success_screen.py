#!/usr/bin/env python3
"""Archive and validate a stopped success-screening run before bounded continuation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.success_subset import screen_success_tasks as screen
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.alfworld.alfworld_formal import read
from scripts.success_subset.screening_recovery import rows
from sdbench.client import WorkerResponseError

SCRIPT = Path(__file__).resolve()


def inventory(source):
    run, summary, state = [read(source / name) for name in ('run.json', 'summary.json', 'scheduler-state.json')]
    if summary['state'] != 'failed' or summary['exit_code'] != 1 or 'exit_code=1\n' not in Path(run['logs']['status']).read_text():
        raise ValueError('Continuation requires an archived failed controller')
    if subprocess.run(['tmux', 'has-session', '-t', run['tmux_session']], capture_output=True).returncode == 0:
        raise ValueError('Source controller is still active')
    retries = list((source / 'results/restarts').glob('[0-9]*.json'))
    snapshot = {str(source / name): digest(source / name) for name in ('run.json', 'summary.json', 'scheduler-state.json')}
    snapshot[run['logs']['status']] = digest(run['logs']['status'])
    unfinished, completed = [], []
    for bench, b in state['benchmarks'].items():
        for method, table in [('dflash', b['screen']), *b['verify'].items()]:
            for task, entry in table.items():
                folder = source / 'results/episodes' / bench / method / task
                summary_path = Path(entry.get('summary', folder / 'episode-summary.json'))
                ep = read(summary_path)
                snapshot[str(summary_path)] = digest(summary_path)
                item = dict(benchmark=bench, method=method, task_id=task, source=str(folder))
                if entry['status'] == 'completed':
                    completed.append(item)
                    continue
                for name in ('requests.jsonl', 'responses.jsonl', 'events.jsonl'):
                    snapshot[str(folder / name)] = digest(folder / name)
                responses = rows(folder / 'responses.jsonl')
                last = responses[-1] if responses else {}
                oom = last.get('status') == 'error' and 'out of memory' in json.dumps(last).lower()
                if oom:
                    matching = [p for p in retries if not p.name.endswith('.response.json') and read(p)['request_id'] == last['request_id']]
                    if len(matching) != 1 or read(matching[0])['source_worker'] == last['worker_output']:
                        raise ValueError('Resource exclusion requires the same request failing in a fresh worker')
                    item.update(disposition='resource_exhausted', retry_evidence=str(matching[0]), request_id=last['request_id'])
                else:
                    item['disposition'] = 'resume'
                unfinished.append(item)
    for p in retries:
        snapshot[str(p)] = digest(p)
    return dict(source=str(source), source_snapshot=snapshot, unfinished=unfinished, completed=completed,
                used_retry_slots=sum(not p.name.endswith('.response.json') for p in retries))


def request_equivalent(request):
    value = deepcopy(request)
    value.pop('request_id', None)
    for message in value['messages']:
        if isinstance(message.get('content'), list):
            for block in message['content']:
                if block.get('type') == 'image':
                    if digest(block['path']) != block['sha256']:
                        raise ValueError('Replay observation image changed')
                    block.pop('path')
    return value


def check_prefix(out, bench):
    meta, audit = read(out / 'run.json'), read(out / 'recovery-inventory.json')
    source = Path(audit['source'])
    run = deepcopy(read(source / 'run.json'))
    run.update(run_tag=meta['run_tag'], run_type='smoke')
    run['continuation'] = {'resume_from': {'/'.join((i['benchmark'], i['method'], i['task_id'])): i['source']
        for i in audit['unfinished'] if i['disposition'] == 'resume'}}
    checks = []
    class BoundaryReached(Exception):
        pass
    for item in audit['unfinished']:
        if item['benchmark'] != bench or item['disposition'] != 'resume':
            continue
        prior = Path(item['source'])
        pending = rows(prior / 'requests.jsonl')[-1]
        sample = next(s for s in read(source / (bench + '-samples.json')) if s['task_id'] == item['task_id'])
        class Probe:
            retry_rows, completed_requests = [], {}
            output = out / 'results' / 'no-model-invoked.jsonl'
            def send(self, request, recover=True):
                if request_equivalent(request) != request_equivalent(pending):
                    raise ValueError('Resumed model request differs from the pending request')
                raise BoundaryReached('CPU replay reached the exact pending model request')
            infer = send
        try:
            screen.run_one(out, run, bench, item['method'], sample, Probe(), lambda **kw: None)
        except BoundaryReached:
            pass
        else:
            raise ValueError('Replay did not reach the model boundary')
        restored = out / 'results/episodes' / bench / item['method'] / item['task_id']
        summary = read(restored / 'episode-summary.json')
        if summary['resume']['start_turn'] != pending['turn_id']:
            raise ValueError('Resume turn differs')
        before, after = rows(prior / 'responses.jsonl'), rows(restored / 'responses.jsonl')
        if len(before) != len(after) or any(a['request_id'] != b['request_id'] for a, b in zip(before, after)):
            raise ValueError('Replay changed the measured model response prefix')
        checks.append({**item, 'pending_turn': pending['turn_id'] + 1, 'preserved_responses': len(before), 'passed': True})
    write(out / (bench + '-replay-check.json'), {'checks': checks, 'model_calls': 0, 'exit_code': 0}, exclusive=True)


def structure(out):
    directory(out / 'results', '# Continuation evidence\n\n[episodes](episodes/README.md): benchmark/method/task records; '
        '[workers](workers/README.md): raw workers; [jobs](jobs/README.md): GPU jobs; '
        '[restarts](restarts/README.md): cumulative retries; [selection](selection/README.md): frozen subsets.')
    for name in ('episodes', 'workers', 'jobs', 'restarts', 'selection'):
        directory(out / 'results' / name, '# ' + name + '\n\nFiles retain original evidence and process status. Task records are grouped by benchmark and method.')
    for bench in screen.SOURCES:
        directory(out / 'results/episodes' / bench, '# ' + bench + '\n\n' + '\n'.join(f'- [{m}]({m}/README.md): {m} task records.' for m in screen.METHODS))
        append_once(out / 'results/episodes/README.md', f'- [{bench}]({bench}/README.md): environment-specific trajectories.')
        for m in screen.METHODS:
            directory(out / 'results/episodes' / bench / m, '# ' + m + '\n\nEach attempted task has an archive. Inherited completed directories are read-only references to the failed source run.')


def control_check(out):
    trial = directory(out / 'results/control-check', '# Fault isolation check\n\nSynthetic two-task scheduler, summaries and true worker exit handling; no models.')
    meta = {'run_tag': out.name, 'run_type': 'smoke', 'continuation': {}}
    write(trial / 'run.json', meta)
    pool = [{'task_id': 'oom'}, {'task_id': 'next'}]
    write(trial / 'alfworld-samples.json', pool)
    write(trial / 'alfworld-initialization.json', {'samples_sha256': digest(trial / 'alfworld-samples.json')})
    write(trial / 'alfworld-warmup.json', {'request_id': 'warmup'})
    write(trial / 'scheduler-state.json', screen.initial_state({'alfworld': pool}, {'alfworld': 0}, target=1))
    job = trial / 'job.json'
    write(job, {'benchmark': 'alfworld', 'method': 'dflash', 'group': 0, 'key': 'probe'})
    error = WorkerResponseError('CUDA out of memory', record={'response': {'request_id': 'oom', 'error': {'message': 'CUDA out of memory'}}})
    class Worker:
        retry_rows = []
        output = trial / 'raw.jsonl'
        def __init__(self, *a): pass
        def start(self): pass
        def send(self, *a, **kw): pass
        def close(self, **kw): pass
    def one(out, run, bench, method, sample, worker, progress):
        folder = directory(out / 'results/episodes' / bench / method / sample['task_id'], '# Synthetic task\n\nFault-isolation fixture.')
        value = {'termination': 'infrastructure_error' if sample['task_id'] == 'oom' else 'environment_terminated',
                 'success': sample['task_id'] != 'oom'}
        write(folder / 'episode-summary.json', value)
        if sample['task_id'] == 'oom': raise error
        return value
    with patch.object(screen, 'verify'), patch.object(screen, 'ScreeningWorker', Worker), patch.object(screen, 'run_one', one):
        assert screen.group_execute(trial, job) == 0
    state = read(trial / 'scheduler-state.json')['benchmarks']['alfworld']
    assert state['screen']['oom']['termination'] == 'resource_exhausted'
    assert state['selected_new'] == ['next']
    assert not screen.is_cuda_oom(WorkerResponseError('other', record={'response': {'error': {'message': 'bad model'}}}))
    for code in (1, 2):
        worker = screen.ScreeningWorker.__new__(screen.ScreeningWorker)
        worker.client = SimpleNamespace(close=lambda **kw: code)
        worker.output = trial / f'worker-{code}.jsonl'
        worker.known_resource_error = True
        try:
            worker.close()
        except RuntimeError:
            assert code == 2
        else:
            assert code == 1
        assert read(worker.output.with_suffix('.status.json'))['exit_code'] == code
    return ['Repeated CUDA OOM is isolated; the next candidate completes and freezes selection',
            'Non-OOM failures are not classified as capacity failures', 'Expected worker exit 1 is retained; unexpected exit 2 still fails']


def check(out):
    run = read(out / 'run.json')
    code, checks, error = 1, [], None
    try:
        screen.verify(out, run)
        for path, sha in read(out / 'recovery-inventory.json')['source_snapshot'].items():
            assert digest(path) == sha, path
        checks.extend(control_check(out))
        for bench, python in screen.PYTHONS.items():
            result = subprocess.run([str(python), '-B', str(SCRIPT), 'prefix', '--run-dir', str(out), '--benchmark', bench], cwd=ROOT)
            if result.returncode: raise RuntimeError('Real environment replay failed: ' + bench)
            checks.extend(read(out / (bench + '-replay-check.json'))['checks'])
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    write(out / 'summary.json', {'run_tag': out.name, 'run_type': 'smoke', 'check_passed': code == 0, 'exit_code': code,
        'checks': checks, 'error': error, 'source_hashes': screen.source_hashes(), 'source_run': run['source_run'],
        'inventory_sha256': digest(out / 'recovery-inventory.json'), 'model_calls': 0, 'finished_at': now(), 'logs': run['logs']})
    return code


def prepare_check(source):
    audit = inventory(source)
    out, run = screen.archive('smoke', 'screening-resume-and-oom-check')
    structure(out)
    for name in ('balrog-config.json', 'profiles.json'):
        shutil.copyfile(source / name, out / name)
    write(out / 'recovery-inventory.json', audit, exclusive=True)
    run.update(purpose='Verify interrupted ALFWorld/BALROG environment replay and isolate repeated capacity failures without model calls',
        source_run=str(source), source_hashes=screen.source_hashes(), budget={'model_calls': 0, 'gpu_count': 0, 'prefixes': len(audit['unfinished'])},
        input_hashes={p.name: digest(p) for p in out.glob('*.json')})
    screen.seal_launcher(out, run, [sys.executable, '-B', '-u', SCRIPT, 'check', '--run-dir', out])
    result = subprocess.run(['bash', str(out / 'launch.sh')], cwd=ROOT)
    print(json.dumps({'check_run': str(out), 'exit_code': result.returncode}), flush=True)
    return result.returncode


def prepare_resume(source, proof):
    checked = read(proof / 'summary.json')
    if (not checked.get('check_passed') or checked['exit_code'] != 0 or checked['source_hashes'] != screen.source_hashes()
            or checked['source_run'] != str(source) or 'exit_code=0\n' not in Path(read(proof / 'run.json')['logs']['status']).read_text()):
        raise ValueError('A successful current recovery smoke is required')
    audit = inventory(source)
    if audit != read(proof / 'recovery-inventory.json'):
        raise ValueError('Source run changed since the recovery check')
    old = read(source / 'run.json')
    allowed_changes = {'scripts/success_subset/screen_success_tasks.py', 'scripts/alfworld/alfworld_formal.py'}
    for name, sha in old['source_hashes'].items():
        if name not in allowed_changes and digest(ROOT / name) != sha:
            raise ValueError('Previously validated model or environment code changed: ' + name)
    out, metadata = screen.archive('formal', 'screening-capacity-recovery')
    run = {**deepcopy(old), **metadata}
    structure(out)
    directory(out / 'workers', '# Frozen workers\n\nUnchanged AR/EAGLE-3/DFlash worker configurations.')
    names = list(old['input_hashes']) + [f'{b}-{s}.json' for b in screen.SOURCES for s in ('samples', 'initialization')]
    for name in names:
        if name in old['input_hashes'] and digest(source / name) != old['input_hashes'][name]:
            raise ValueError('Frozen source input changed: ' + name)
        shutil.copyfile(source / name, out / name)
    state = deepcopy(read(source / 'scheduler-state.json'))
    for item in audit['completed']:
        target = out / 'results/episodes' / item['benchmark'] / item['method'] / item['task_id']
        target.symlink_to(item['source'], target_is_directory=True)
    resumes = {}
    for item in audit['unfinished']:
        bench, method, task = item['benchmark'], item['method'], item['task_id']
        table = state['benchmarks'][bench]['screen'] if method == 'dflash' else state['benchmarks'][bench]['verify'][method]
        if item['disposition'] == 'resume':
            del table[task]
            resumes['/'.join((bench, method, task))] = item['source']
        else:
            prior = Path(item['source'])
            target = directory(out / 'results/episodes' / bench / method / task, '# Resource-limited task\n\nRaw evidence links to the failed source run. The new summary classifies resource exhaustion; the original summary remains immutable.')
            for p in prior.iterdir():
                if p.name not in ('README.md', 'episode-summary.json'):
                    (target / p.name).symlink_to(p.resolve(), target_is_directory=p.is_dir())
            value = read(prior / 'episode-summary.json')
            value.update(run_tag=out.name, source_summary=str(prior / 'episode-summary.json'))
            write(target / 'episode-summary.json', value, exclusive=True)
            result = screen.classify_resource_failure(target, evidence={**item, 'policy': 'Same pending request failed in two independent worker processes; do not retry again or count as a model task failure'})
            table[task].update(status='completed', success=False, termination=result['termination'], summary=str(target / 'episode-summary.json'), finished_at=now())
    for p in (source / 'results/restarts').glob('[0-9]*.json'):
        (out / 'results/restarts' / p.name).symlink_to(p.resolve())
    write(out / 'scheduler-state.json', state, exclusive=True)
    write(out / 'recovery-inventory.json', audit, exclusive=True)
    run.update(purpose='Continue the authorized success-conditioned experiment: preserve completed trajectories, replay three interrupted prefixes, isolate confirmed repeated CUDA OOM',
        source_hashes=screen.source_hashes(), recovery_check=str(proof / 'summary.json'),
        recovery_check_sha256=digest(proof / 'summary.json'),
        continuation={'source_run': str(source), 'source_snapshot': audit['source_snapshot'], 'resume_from': resumes,
            'used_retry_slots': audit['used_retry_slots'], 'remaining_retry_slots': run['budget']['oom_restarts'] - audit['used_retry_slots'],
            'policy': 'No completed model prefix is regenerated; cumulative original retry budget; repeated OOM is resource_exhausted, not a task error; three consecutive capacity failures stop for diagnosis',
            'timing_diagnostic_segments': str(source / 'timing-diagnostic-segments.json')},
        code_version=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        input_hashes={name: digest(out / name) for name in names + ['recovery-inventory.json']})
    screen.seal_launcher(out, run, [sys.executable, '-B', '-u', screen.SCRIPT, 'execute', '--run-dir', out])
    append_once(out / 'README.md', '[Results](results/README.md), [workers](workers/README.md) and [recovery inventory](recovery-inventory.json) preserve sources and pending turns. The source failed run remains unchanged.')
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}), flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare-check', 'check', 'prefix', 'resume'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--check-run', type=Path)
    parser.add_argument('--benchmark', choices=list(screen.SOURCES))
    args = parser.parse_args()
    if args.action == 'prepare-check': code = prepare_check(args.source.resolve())
    elif args.action == 'check': code = check(args.run_dir.resolve())
    elif args.action == 'prefix': code = check_prefix(args.run_dir.resolve(), args.benchmark) or 0
    else: code = prepare_resume(args.source.resolve(), args.check_run.resolve())
    raise SystemExit(code)
