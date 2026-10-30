#!/usr/bin/env python3
"""Bounded live GPU telemetry and a reversible single-worker CPU-affinity trial."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.success_subset.screen_success_tasks import archive, seal_launcher
from sdbench.formal_run import _signals

STAGES = [('original_1', 20), ('local_1', 30), ('original_2', 20), ('local_2', 30), ('original_3', 20)]


def read(path):
    return json.loads(Path(path).read_text())


def identity(process):
    path = Path('/proc') / str(process['pid']) / 'cmdline'
    try:
        argv = path.read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return False
    return argv == process['command'] and process['worker_session'] in argv


def snapshot_threads(pid):
    result = {}
    for p in (Path('/proc') / str(pid) / 'task').iterdir():
        try:
            result[int(p.name)] = sorted(os.sched_getaffinity(int(p.name)))
        except ProcessLookupError:
            pass
    return result


def set_affinity(process, original, cores=None):
    if not identity(process):
        raise RuntimeError('Worker identity changed; refusing to modify another process')
    count = 0
    for p in (Path('/proc') / str(process['pid']) / 'task').iterdir():
        tid = int(p.name)
        try:
            wanted = cores if cores is not None else original.get(str(tid), original[str(process['pid'])])
            os.sched_setaffinity(tid, wanted)
            if sorted(os.sched_getaffinity(tid)) != sorted(wanted):
                raise RuntimeError('CPU affinity did not take effect')
            count += 1
        except ProcessLookupError:
            pass
    return count


def gpu_sample():
    fields = ('index', 'utilization.gpu', 'utilization.memory', 'memory.used', 'power.draw', 'clocks.current.sm')
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=' + ','.join(fields),
                                     '--format=csv,noheader,nounits'], text=True)
    return [{key: float(value.strip()) for key, value in zip(fields, line.split(','))}
            for line in output.splitlines()]


def observations(source):
    return [read(p) for p in sorted(source.glob('live-group-*.json'))]


def execute(out):
    run = read(out / 'run.json')
    source, process = Path(run['source_run']), run['process']
    original, samples, transitions = run['original_affinity'], [], []
    result = {'run_tag': run['run_tag'], 'run_type': 'debug', 'check_passed': False,
        'logs': run['logs'], 'source_run': str(source), 'model_calls': 0,
        'limitations': ['Live workloads are not frozen equal-input replays; utilization is not throughput or arithmetic occupancy.',
                       'CPU placement changes during these requests are diagnostic timing segments; retain their boundaries when comparing formal timings.',
                       'The original CPU affinities are always restored at the end.']}
    code = 1
    try:
        with _signals(0), (out / 'results/telemetry.jsonl').open('x') as stream:
            for label, seconds in STAGES:
                threads = set_affinity(process, original, run['trial_cores'] if label.startswith('local') else None)
                transition = {'stage': label, 'started_at': now(), 'threads': threads,
                              'worker_progress': observations(source)}
                transitions.append(transition)
                write(out / 'results/transitions.json', transitions)
                print(json.dumps({'stage': label, 'seconds': seconds, 'started_at': transition['started_at']}), flush=True)
                finish = time.monotonic() + seconds
                while time.monotonic() < finish:
                    start = time.monotonic()
                    row = {'stage': label, 'recorded_at': now(), 'gpus': gpu_sample(),
                           'worker_schedstat': (Path('/proc') / str(process['pid']) / 'schedstat').read_text().strip()}
                    samples.append(row)
                    stream.write(json.dumps(row) + '\n'); stream.flush()
                    time.sleep(max(0, 1 - (time.monotonic() - start)))
            result['stage_statistics'] = {}
            for label, _ in STAGES:
                groups = defaultdict(list)
                for row in samples:
                    if row['stage'] == label:
                        for gpu in row['gpus']:
                            groups[int(gpu['index'])].append(gpu)
                result['stage_statistics'][label] = {str(index): {
                    'samples': len(values),
                    'gpu_util_mean_percent': statistics.mean(v['utilization.gpu'] for v in values),
                    'gpu_util_min_percent': min(v['utilization.gpu'] for v in values),
                    'gpu_util_max_percent': max(v['utilization.gpu'] for v in values),
                    'power_mean_watts': statistics.mean(v['power.draw'] for v in values),
                    'memory_max_mib': max(v['memory.used'] for v in values),
                } for index, values in groups.items()}
            result.update(check_passed=True, state='completed')
            code = 0
    except BaseException as exc:
        traceback.print_exc()
        result.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    finally:
        if identity(process):
            result['restored_threads'] = set_affinity(process, original)
            result['original_affinity_restored'] = True
        else:
            result['original_affinity_restored'] = 'worker exited; no replacement process modified'
        result.update(exit_code=code, finished_at=now(), samples=len(samples),
                      transitions='results/transitions.json', telemetry='results/telemetry.jsonl')
        write(out / 'summary.json', result)
    return code


def prepare(source):
    source = source.resolve()
    process = next(read(p) for p in (source / 'results/workers').glob('*.process.json')
                   if read(p)['group'] == 0 and identity(read(p)))
    out, run = archive('debug', 'gpu-utilization-cpu-affinity')
    run['logs'] = {k: v.replace('/logs/eval/', '/logs/profile/') for k, v in run['logs'].items()}
    directory(Path(run['logs']['launcher']).parent, '# Profiling debug logs\n\nUnique RUN_TAG.LAUNCH_ID files record telemetry and controlled diagnostic launches.')
    cores = list(range(8, 14)) + list(range(60, 66))
    original = snapshot_threads(process['pid'])
    assert set(cores) <= set(original[process['pid']])
    run.update(purpose='Measure live utilization and reversibly test GPU-local NUMA CPU placement on one owned worker',
        source_run=str(source), process=process, original_affinity=original, trial_cores=cores,
        stages=STAGES, script_sha256=digest(__file__),
        budget={'telemetry_seconds': sum(s for _, s in STAGES), 'modified_worker_count': 1,
                'model_calls': 0, 'new_gpu_processes': 0, 'retries': 0},
        acceptance=['All telemetry phases finish and original thread affinities are restored',
                    'Only the recorded PID and unique worker session may be modified'],
        authorization='User requested maximizing GPU utilization without changing the existing FP32 experiment conditions')
    directory(out / 'results', '# GPU utilization evidence\n\nPer-second telemetry and timed CPU-affinity transitions with affected live requests. No subdirectories; no generated model output.')
    seal_launcher(out, run, [sys.executable, '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out])
    with (out / 'README.md').open('a') as handle:
        handle.write('\n[Results](results/README.md) contains telemetry and treatment boundaries. The target formal experiment continues throughout.\n')
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                    'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'execute'))
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.source_run)
    else:
        raise SystemExit(execute(args.run_dir))
