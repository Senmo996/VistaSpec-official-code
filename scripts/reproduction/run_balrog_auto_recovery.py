#!/usr/bin/env python3
"""Resume a diagnosed campaign and bound automatic CUDA-OOM recovery."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from sdbench.formal_run import _signals, RunInterrupted


def oom_fingerprint(out):
    """Only a new worker's explicit CUDA OOM authorizes an automatic restart."""
    run = json.loads((out / 'run.json').read_text())
    found = None
    for path in sorted((out / 'results/workers').glob('*.jsonl')):
        with path.open() as handle:
            for line in handle:
                if not line.endswith('\n'):
                    continue
                response = json.loads(line).get('response', {})
                error = response.get('error') or {}
                if response.get('status') == 'error' and 'cuda out of memory' in str(error.get('message', '')).lower():
                    comparison = response.get('metadata', {}).get('comparison', {})
                    method = response.get('method')
                    found = json.dumps({'input': comparison.get('input_token_ids_sha256'),
                        'images': comparison.get('processed_image_tensors'), 'method': method,
                        'generation': comparison.get('resolved_generation'),
                        'split': run['workers'][method].get('target_split_layer')}, sort_keys=True)
    return found


def automatic_retry_reason(fingerprint, previous, used, maximum):
    if fingerprint is None:
        return 'The failure is not a recorded CUDA OOM'
    if used >= maximum:
        return 'Automatic restart budget exhausted'
    if fingerprint == previous:
        return 'The same input still fails after a fresh worker restart; diagnosis required'
    return None


def prepare(args):
    source = args.source_run.resolve()
    old = json.loads((source / 'run.json').read_text())
    if args.auto_restarts != 3:
        raise ValueError('The authorized automatic recovery limit is three restarts')
    no_time_limit = getattr(args, 'no_time_limit', False)
    deadline = None if no_time_limit else old['budget']['deadline']
    if deadline is not None and datetime.fromisoformat(deadline) <= base.now():
        raise ValueError('Original campaign deadline has expired')
    tag = base.new_tag('paired-auto-recovery')
    out, launch_id, logs = base.create_archive(ROOT, 'smoke', tag)
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)]
    run = {'run_tag': tag, 'run_type': 'smoke', 'purpose': 'Supervise the remaining frozen formal trajectories with at most three automatic CUDA-OOM restarts',
           'remove_time_limit': no_time_limit,
           'time_limit_authorization': 'User explicitly requested no fixed runtime limit on 2026-10-24' if no_time_limit else None,
           'source_run': str(source), 'cpu_summary': str(args.cpu_summary.resolve()), 'gpu_summary': str(args.gpu_summary.resolve()),
           'capacity_summary': str(args.capacity_summary.resolve()), 'pairs': '0,5;1,2;3,4;6,7', 'split_layer': 16,
           'budget': {'deadline': deadline, 'max_episodes': 300, 'max_automatic_restarts': 3, 'gpu_count': 8},
           'command': command, 'logs': logs, 'launch_id': launch_id, 'tmux_session': 'recover-' + tag,
           'authorization': 'User requested automatic restart and continuation for recurrence of the same memory failure',
           **base.evidence(ROOT)}
    base.write_json(out / 'run.json', run, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([tag, logs['status'], *command])
    launcher += ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    base.index_run(ROOT, out, 'smoke', logs)
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': logs}), flush=True)


def stop_owned_child(child):
    if child is None:
        return
    run = json.loads((child / 'run.json').read_text())
    if Path(run['logs']['status']).exists() or not (child / 'started.json').exists():
        return
    pid = json.loads((child / 'started.json').read_text())['pid']
    try:
        argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        if str(child).encode() in argv and b'execute' in argv:
            os.kill(pid, signal.SIGTERM)
    except (FileNotFoundError, ProcessLookupError):
        pass


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    base.write_json(out / 'started.json', {'pid': os.getpid(), 'started_at': base.now().isoformat()}, exclusive=True)
    source, child, attempts, used = Path(run['source_run']), None, [], 0
    code, error, stage, previous = 1, None, 'checking_resume', None
    deadline = None if run['budget']['deadline'] is None else datetime.fromisoformat(run['budget']['deadline']).timestamp()
    def progress(**values):
        base.write_json(out / 'live.json', {'stage': stage, 'auto_restarts_used': used, 'updated_at': base.now().isoformat(),
            'attempts': attempts, **values})
    def command(argv, name, timeout):
        path = Path(run['logs']['launcher'].removesuffix('.launcher.log') + f'.attempt-{used:02d}.{name}.log')
        with path.open('x') as handle:
            handle.write(json.dumps({'command': argv, 'started_at': base.now().isoformat()}) + '\n'); handle.flush()
            result = subprocess.run(argv, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {path}')
        for line in reversed(path.read_text().splitlines()):
            try:
                value = json.loads(line)
                if isinstance(value, dict) and value.get('run_dir'):
                    return Path(value['run_dir'])
            except ValueError:
                continue
        raise RuntimeError(f'{name} did not report its archived run')
    def interrupted(signum, frame):
        raise RunInterrupted('Recovery supervisor stopped')
    old_hup = signal.signal(signal.SIGHUP, interrupted)
    try:
        if any(base.evidence(ROOT)[key] != run[key] for key in ('source_hashes', 'protocol_hashes', 'controller_environment', 'worker_environment')):
            raise ValueError('Recovery supervisor evidence is stale')
        with _signals(0 if deadline is None else max(1, deadline - time.time() + 120)):
            while True:
                if deadline is not None and time.time() >= deadline:
                    raise RuntimeError('Original campaign deadline reached')
                stage = 'checking_resume'; progress(source_run=str(source))
                recovery = command([sys.executable, '-B', 'scripts/reproduction/check_balrog_recovery.py', '--source-run', str(source)], 'state-check', 600)
                child = command([sys.executable, '-B', 'scripts/reproduction/reproduce_balrog_parallel.py', 'formal', '--split-layer', '16',
                    '--continue-from', str(source), '--recovery-summary', str(recovery / 'summary.json'),
                    '--cpu-summary', run['cpu_summary'], '--gpu-summary', run['gpu_summary'],
                    '--capacity-summary', run['capacity_summary'], '--launch']
                    + (['--no-time-limit'] if run.get('remove_time_limit') else []), 'formal-launch', 300)
                metadata = json.loads((child / 'run.json').read_text())
                attempts.append({'attempt': used, 'source_run': str(source), 'run_dir': str(child),
                                 'recovery_summary': str(recovery / 'summary.json')})
                stage = 'formal'
                status = Path(metadata['logs']['status'])
                while not status.exists():
                    summary = json.loads((child / 'summary.json').read_text())
                    progress(active_run=str(child), tmux_session=metadata['tmux_session'],
                             completed_episodes=summary.get('completed_episodes', 0))
                    time.sleep(30)
                summary = json.loads((child / 'summary.json').read_text())
                attempts[-1].update(exit_code=summary.get('exit_code'), completed_episodes=summary.get('completed_episodes'))
                if summary.get('exit_code') == 0 and summary.get('completed_episodes') == 300:
                    code = 0
                    break
                fingerprint = oom_fingerprint(child)
                reason = automatic_retry_reason(fingerprint, previous, used, run['budget']['max_automatic_restarts'])
                if reason:
                    raise RuntimeError(reason)
                previous, source, used = fingerprint, child, used + 1
                stage = 'automatic_restart'; progress(source_run=str(source))
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc), 'stage': stage}
        traceback.print_exc()
        stop_owned_child(child)
    finally:
        signal.signal(signal.SIGHUP, old_hup)
        finished = base.now().isoformat()
        summary = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'check_passed': code == 0, 'exit_code': code,
                   'attempts': attempts, 'auto_restarts_used': used, 'error': error, 'finished_at': finished, 'logs': run['logs']}
        base.write_json(out / 'summary.json', summary, exclusive=True)
        stage = 'completed' if code == 0 else 'diagnosis_required'
        progress(error=error, active_run=str(child) if child else None)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'execute'))
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--cpu-summary', type=Path)
    parser.add_argument('--gpu-summary', type=Path)
    parser.add_argument('--capacity-summary', type=Path)
    parser.add_argument('--auto-restarts', type=int, default=3)
    parser.add_argument('--no-time-limit', action='store_true', help='Remove the source deadline after explicit user authorization')
    args = parser.parse_args()
    if args.mode == 'execute':
        if args.run_dir is None:
            parser.error('--run-dir required')
        return execute(args.run_dir.resolve())
    if any(value is None for value in (args.source_run, args.cpu_summary, args.gpu_summary, args.capacity_summary)):
        parser.error('source run and CPU/GPU/capacity summaries are required')
    prepare(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
