#!/usr/bin/env python3
"""Bounded native Gemma InterLV retries; every attempt is a fresh archived process."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.stage1 import run_interlv_agent_smoke as d
from scripts.decode.run_decode_matrix import finalize_worker, interrupted

POLICY = {'name': 'interlv-timeout-retry-v1', 'request_seconds': 120,
          'max_retries': 3, 'max_attempts': 4, 'retry_on': 'model_request_timeout',
          'restart': 'fresh_trajectory_and_worker', 'selection': 'first_passed_attempt'}
GROUP_SECONDS = 7200
RESERVATION = d.TOPIC + '/level2-gemma-native-timeout-retry-execution-reservation.json'
SCOPE_FIELDS = (*d.INPUT_PATH_KEYS, 'initial_sha256', 'config_snapshot', 'input_sha256',
                'code_sha256', 'budget', 'gpu_uuid', 'worker_python', 'controller_python',
                'tool_protocol', 'acceptance_policy', 'action_parsing_policy',
                'tool_instructions', 'gemma_thinking', 'gemma_native_tools')


def read(path):
    return json.loads(Path(path).read_text())


def retryable_timeout(summary):
    worker, agent = summary.get('worker', {}), summary.get('agent', {})
    return (summary.get('status') == 'failed' and summary.get('exit_code') == 1
            and not summary.get('interrupted')
            and summary.get('warmup_ok') is True and summary.get('failure') is None
            and worker.get('state') == 'exited' and type(worker.get('exit_code')) is int
            and not worker.get('cleanup_error') and not worker.get('pending_stop_signal')
            and agent.get('termination') in ('model_error', 'deadline')
            and agent.get('error_type') == 'WorkerTimeoutError')


def reference(group, number):
    return group / 'results' / f'attempt-{number:02d}.json'


def register(root, directory, description):
    """Index only real README paths; per-run README links summaries once present."""
    for path, heading, entry in (
        (root/d.TOPIC/'README.md', '# InterLV Agent runs\n\n',
         f'- [{directory.name}]({directory.name}/README.md)：{description}\n'),
        (root/'outputs/README.md', '# Outputs\n\n## Formal\n\n## Smoke\n\n## Debug\n',
         f'- [{directory.name}](experiments/smoke/interlv-agent/{directory.name}/README.md)：{description}\n')):
        text = path.read_text() if path.exists() else heading
        if directory.name in text:
            continue
        if path == root/'outputs/README.md':
            text = text.replace('## Smoke\n', '## Smoke\n\n' + entry, 1)
        else:
            text += '\n' + entry
        path.write_text(text)


def prepare(*, dataset, index_dir, kb_file, image_root, asset_manifest=None,
            gemma_thinking=True, gemma_native_tools=True, additional_trajectory=False, root=ROOT):
    if gemma_thinking is not True or gemma_native_tools is not True or additional_trajectory:
        raise ValueError('retry group requires the current native Gemma mode')
    root = Path(root).absolute()
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    tag = f'{stamp}-interlv-gemma-timeout-retry-{uuid.uuid4().hex[:8]}'
    group = root/d.TOPIC/tag
    d.private_dir(group/'results')
    d.write_private(group/'results/README.md', '# Attempt references\n\n'
                    'attempt-NN.json binds each separate run before launch; claim-NN.json reserves it once. '
                    'attempts.jsonl records completed attempts; process-NN.json records child cleanup.\n')
    options = dict(dataset=dataset, index_dir=index_dir, kb_file=kb_file, image_root=image_root,
                   asset_manifest=asset_manifest, gemma_thinking=True, gemma_native_tools=True)
    first = d.prepare(**options, root=root,
                      retry_group={'run_dir': str(group.relative_to(root)), 'attempt': 1})
    initial_run = read(first/'run.json')
    d.write_private(reference(group, 1), {'run_dir': str(first.relative_to(root)),
                                        'run_sha256': d.sha256(first/'run.json')})
    command = [str(root/d.CONTROLLER_PYTHON), '-B', 'scripts/stage1/run_interlv_timeout_retry.py',
               '--run', str(group.relative_to(root))]
    logs = d.log_paths(tag, stamp+'-'+uuid.uuid4().hex[:8])
    run = {'run_tag': tag, 'run_type': 'smoke', 'mode': 'timeout_retry_group',
           'purpose': 'Retry complete native Gemma InterLV trajectories only after model request timeout',
           'created_at': d.now(), 'retry_policy': deepcopy(POLICY),
           'budget': {'max_agent_trajectories': 4, 'automatic_retries': 3,
                      'launcher_seconds': GROUP_SECONDS, 'per_attempt': deepcopy(d.BUDGET)},
           'scope': {key: initial_run[key] for key in SCOPE_FIELDS},
           'command': command, 'first_attempt': str(first.relative_to(root)), **logs}
    d.write_private(group/'run.json', run)
    launch = ['bash', 'scripts/launch_job.sh', tag, logs['status_file'], *command]
    d.write_private(group/'launch.sh', '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\numask 077\ncd '
                    + shlex.quote(str(root))+'\nexec '+shlex.join(launch)+' > '+shlex.quote(logs['launcher_log'])+' 2>&1\n')
    d.write_private(group/'README.md', '# Native Gemma timeout retry group\n\n'
                    'run.json freezes 120-second model requests, initial attempt plus at most 3 retries, '
                    'GPU3 and a 7200-second overall deadline. launch.sh executes the group. '
                    '[results/](results/README.md) holds attempt references; each trajectory has a separate RUN_TAG. '
                    'Final summary.json selects a successful run without changing failed runs. '
                    'Preparation alone does not execute or reserve any GPU attempt.\n')
    register(root, first, '重试组首次轨迹，尚未执行；输入和预算已冻结')
    register(root, group, '120秒请求期限，首次加最多3次整条重试；状态见运行目录')
    return group


def group_record(root, group):
    run = read(group/'run.json')
    if (group != root/d.TOPIC/run['run_tag'] or group.resolve() != group
            or run.get('run_type') != 'smoke' or run.get('mode') != 'timeout_retry_group'
            or run.get('retry_policy') != POLICY
            or run.get('budget') != {'max_agent_trajectories': 4, 'automatic_retries': 3,
                                    'launcher_seconds': GROUP_SECONDS, 'per_attempt': d.BUDGET}
            or set(run.get('scope', {})) != set(SCOPE_FIELDS)):
        raise ValueError('retry group identity, scope or budget changed')
    return run


def completed_attempt(root, directory, code=None):
    run, summary = read(directory/'run.json'), read(directory/'summary.json')
    status = dict(line.split('=', 1) for line in (root/run['status_file']).read_text().splitlines() if '=' in line)
    actual = int(status['exit_code'])
    if (summary.get('run_tag') != directory.name or summary.get('run_type') != 'smoke'
            or summary.get('exit_code') != actual or (code is not None and actual != code)
            or not status.get('finished_at')):
        raise ValueError('attempt summary and launcher exit status disagree')
    return summary


def attempt_record(root, directory, number, summary):
    return {'attempt': number, 'run_dir': str(directory.relative_to(root)),
            'summary': str((directory/'summary.json').relative_to(root)),
            'summary_sha256': d.sha256(directory/'summary.json'),
            'status': summary.get('status'), 'exit_code': summary['exit_code'],
            'driver_wall_seconds': summary.get('driver_wall_seconds'),
            'retryable_timeout': retryable_timeout(summary)}


def validate_attempt(root, run, *, require_claim=False):
    root = Path(root).absolute()
    binding = run['retry_group']
    if not isinstance(binding, dict) or set(binding) != {'run_dir', 'attempt'}:
        raise ValueError('invalid retry binding')
    number = binding['attempt']
    if type(number) is not int or not 1 <= number <= POLICY['max_attempts']:
        raise ValueError('attempt outside retry budget')
    group = d.local(root, binding['run_dir'])
    parent = group_record(root, group)
    if any(run.get(key) != parent['scope'][key] for key in SCOPE_FIELDS):
        raise ValueError('retry attempt input/config/code scope changed')
    item = read(reference(group, number))
    directory = root/d.TOPIC/run['run_tag']
    if item != {'run_dir': str(directory.relative_to(root)), 'run_sha256': d.sha256(directory/'run.json')}:
        raise ValueError('retry attempt differs from frozen reference')
    if require_claim:
        if read(root/RESERVATION) != {'run_dir': str(group.relative_to(root)),
                                     'run_sha256': d.sha256(group/'run.json')}:
            raise ValueError('retry group is not the reserved execution')
    if number > 1:
        previous = read(reference(group, number-1))
        previous_dir = d.local(root, previous['run_dir'])
        if d.sha256(previous_dir/'run.json') != previous['run_sha256'] or not retryable_timeout(completed_attempt(root, previous_dir)):
            raise ValueError('previous attempt did not end in a retryable model timeout')
    return group, number


def reserve_attempt(root, tag, binding):
    root = Path(root).absolute()
    run = read(root/d.TOPIC/tag/'run.json')
    if run.get('retry_group') != binding:
        raise ValueError('retry reservation binding changed')
    group, number = validate_attempt(root, run, require_claim=True)
    path = group/'results'/f'claim-{number:02d}.json'
    d.write_private(path, {'run_tag': tag, 'reserved_at': d.now()})
    return str(path.relative_to(root))


def execute(directory, remaining, *, root):
    run = read(directory/'run.json')
    group, number = validate_attempt(root, run, require_claim=True)
    process, record = None, {'started_at': d.now(), 'run_tag': run['run_tag']}
    try:
        process = subprocess.Popen(['bash', str(directory/'launch.sh')], cwd=root, start_new_session=True)
        return process.wait(timeout=min(d.BUDGET['launcher_seconds']+5, remaining))
    finally:
        finalize_worker(process, record, group/'results'/f'process-{number:02d}.json')


def run_prepared(run_dir, *, root=ROOT, execute_attempt=None):
    root = Path(root).absolute()
    group = d.local(root, run_dir)
    if (group/'summary.json').exists():
        raise ValueError('retry group already attempted')
    # Only this controller owns the group's final summary, even before it exists.
    d.write_private(group/'controller-claim.json', {'pid': os.getpid(), 'started_at': d.now()})
    started = time.monotonic()
    attempts, started_attempts, selected, failure = [], [], None, None
    stop_reason, exit_code = 'non_timeout_failure', 1
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)}
    for sig in handlers: signal.signal(sig, interrupted)
    signal.setitimer(signal.ITIMER_REAL, GROUP_SECONDS-30)
    try:
        run = group_record(root, group)
        first = d.local(root, run['first_attempt'])
        first_run = read(first/'run.json')
        d._revalidate(root, first, first_run)
        d.write_private(root/RESERVATION, {'run_dir': str(group.relative_to(root)),
                                         'run_sha256': d.sha256(group/'run.json')})
        with (group/'results/attempts.jsonl').open('x') as ledger:
            for number in range(1, POLICY['max_attempts']+1):
                if number == 1:
                    directory = first
                else:
                    options = {key: run['scope'][key] for key in d.INPUT_PATH_KEYS}
                    directory = d.prepare(**options, root=root, gemma_thinking=True, gemma_native_tools=True,
                        retry_group={'run_dir': str(group.relative_to(root)), 'attempt': number})
                    d.write_private(reference(group, number), {'run_dir': str(directory.relative_to(root)),
                                                            'run_sha256': d.sha256(directory/'run.json')})
                    register(root, directory, f'重试组第{number}次轨迹；状态见运行目录')
                remaining = GROUP_SECONDS-30-(time.monotonic()-started)
                if remaining <= 0:
                    raise TimeoutError('retry group time budget exhausted')
                child_run = read(directory/'run.json')
                d._revalidate(root, directory, child_run)
                print(json.dumps({'attempt': number, 'run_tag': directory.name, 'state': 'starting'}), flush=True)
                started_attempts.append(str(directory.relative_to(root)))
                ledger.write(json.dumps({'attempt': number, 'run_dir': started_attempts[-1], 'state': 'starting'})+'\n')
                ledger.flush()
                code = (execute_attempt(directory, remaining) if execute_attempt else
                        execute(directory, remaining, root=root))
                summary = completed_attempt(root, directory, code)
                passed = (summary.get('status') == 'passed' and code == 0
                          and summary.get('worker', {}).get('exit_code') == 0)
                item = attempt_record(root, directory, number, summary)
                attempts.append(item)
                ledger.write(json.dumps(item)+'\n'); ledger.flush()
                with (directory/'README.md').open('a') as handle:
                    handle.write('\nCompleted: [summary](summary.json), status='+str(summary.get('status'))+'.\n')
                if passed:
                    selected, exit_code, stop_reason = item['run_dir'], 0, 'success'
                    break
                if not item['retryable_timeout']:
                    break
                stop_reason = 'retry_limit'
    except BaseException as error:
        failure = {'type': type(error).__name__}
        selected = None
        stop_reason = 'interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else 'controller_error'
        exit_code = 124 if stop_reason == 'interrupted' else 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        # Preserve the audit even if another stop arrives during final writes.
        pending = []
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, lambda signum, frame: pending.append(signum))
        try:
            # Cancellation can arrive after a child wrote its real status but
            # before the controller consumed it. Preserve that completed cost.
            recorded = {item['run_dir'] for item in attempts}
            incomplete = []
            for number, relative in enumerate(started_attempts, 1):
                if relative in recorded:
                    continue
                try:
                    directory = d.local(root, relative)
                    child_summary = completed_attempt(root, directory)
                    item = attempt_record(root, directory, number, child_summary)
                    attempts.append(item)
                    with (group/'results/attempts.jsonl').open('a') as ledger:
                        ledger.write(json.dumps({**item, 'recovered_after_controller_error': True})+'\n')
                except Exception as error:
                    incomplete.append({'run_dir': relative, 'status': 'unavailable',
                                       'error_type': type(error).__name__})
            times = [item['driver_wall_seconds'] for item in attempts]
            if pending:
                selected, exit_code, stop_reason = None, 124, 'interrupted'
            summary = {'run_tag': group.name, 'run_type': 'smoke', 'status': 'passed' if selected else 'failed',
                       'exit_code': exit_code, 'stop_reason': stop_reason, 'failure': failure,
                       'retry_policy': deepcopy(POLICY), 'attempts': attempts,
                       'attempt_count': len(started_attempts), 'completed_attempt_count': len(attempts),
                       'started_attempts': started_attempts,
                       'incomplete_attempts': incomplete,
                       'retries_used': max(0, len(started_attempts)-1),
                       'selected_run': selected, 'selected_summary': selected+'/summary.json' if selected else None,
                       'all_attempt_wall_seconds': sum(times) if len(attempts) == len(started_attempts)
                           and all(type(t) in (int, float) for t in times) else None,
                       'group_wall_seconds': time.monotonic()-started, 'finished_at': d.now(),
                       'quality_evaluated': False, 'official_accuracy_eligible': False,
                       'timing_scope': 'Selected trajectory metrics and all-attempt wall cost are separate; no formal speedup.'}
            d.write_private(group/'summary.json', summary)
            with (group/'README.md').open('a') as handle:
                handle.write('\n[Final summary](summary.json); selected run: '+str(selected)+'.\n')
        finally:
            for sig, handler in handlers.items(): signal.signal(sig, handler)
    print(json.dumps({'run_tag': group.name, 'status': summary['status'], 'attempts': len(attempts),
                      'selected_run': selected, 'exit_code': exit_code}), flush=True)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args(argv)
    return run_prepared(args.run)


if __name__ == '__main__':
    raise SystemExit(main())
