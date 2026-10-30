#!/usr/bin/env python3
"""Wait for recorded setup, pass validation gates, then run the frozen campaign."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction.bootstrap_reproduction import directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment-run', type=Path, required=True)
    parser.add_argument('--models-run', type=Path, required=True)
    parser.add_argument('--setup-deadline', required=True)
    args = parser.parse_args()
    setup_deadline = datetime.fromisoformat(args.setup_deadline)
    if setup_deadline.tzinfo is None:
        parser.error('setup deadline must include a timezone')
    tag = base.new_tag('paired-reproduction-pipeline')
    out = directory(ROOT / 'outputs/experiments/smoke/reproduction-bootstrap' / tag,
                    'Bounded reproduction orchestration. run.json records the gates; live.json records progress; '
                    'summary.json links independent smoke and formal runs.')
    logdir = ROOT / 'outputs/logs/other/smoke'
    launch = base.now().strftime('%Y%m%d-%H%M%S')
    prefix = logdir / (tag + '.' + launch)
    logpath, status = Path(str(prefix) + '.launcher.log'), Path(str(prefix) + '.status')
    run = {'run_tag': tag, 'run_type': 'smoke', 'purpose': 'Complete fixed-precision reproduction after resource restore',
           'command': [sys.executable, *sys.argv], 'started_at': base.now().isoformat(),
           'setup_runs': [str(args.environment_run), str(args.models_run)],
           'budget': {'setup_deadline': args.setup_deadline, 'automatic_retries': 0,
                      'placement_seconds': 600, 'paired_check_hours': 1, 'formal_hours': None,
                      'formal_episodes': 300, 'gpu_count': 8},
           'log': str(logpath), 'status': str(status),
           'gates': ['setup success', 'CPU regression checks', 'paired layer tests', '100 frozen initial states',
                     '48 real model responses / 44 exact comparisons', '300 formal trajectories']}
    base.write_json(out / 'run.json', run, exclusive=True)
    base.index_run(ROOT, out, 'smoke', {'launcher': str(logpath), 'status': str(status)})
    steps, code, error, stage = [], 1, None, 'waiting_setup'
    print(json.dumps({'run_dir': str(out), 'log': str(logpath), 'status': str(status)}), flush=True)

    def progress(**extra):
        base.write_json(out / 'live.json', {'stage': stage, 'updated_at': base.now().isoformat(), 'steps': steps, **extra})

    def command(argv, *, timeout):
        path = Path(str(prefix) + '.' + stage + '.log')
        with path.open('x') as stream:
            stream.write(json.dumps({'command': argv, 'started_at': base.now().isoformat()}) + '\n')
            stream.flush()
            result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        steps.append({'stage': stage, 'exit_code': result.returncode, 'log': str(path)})
        progress()
        if result.returncode:
            raise RuntimeError(f'{stage} failed; see {path}')
        lines = path.read_text().splitlines()
        for line in reversed(lines):
            try:
                value = json.loads(line)
                if isinstance(value, dict) and 'run_dir' in value:
                    steps[-1]['run_dir'] = value['run_dir']
                    return Path(value['run_dir'])
            except ValueError:
                pass
        return None

    def await_run(child, *, hours):
        metadata = json.loads((child / 'run.json').read_text())
        terminal = Path(metadata['logs']['status'])
        deadline = None if hours is None else time.monotonic() + hours * 3600 + 120
        while not terminal.exists():
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError(f'Missing terminal status after child budget: {child}')
            progress(active_run=str(child), tmux_session=metadata['tmux_session'])
            time.sleep(30)
        summary = json.loads((child / 'summary.json').read_text())
        steps.append({'stage': stage, 'run_dir': str(child), 'exit_code': summary.get('exit_code')})
        if summary.get('exit_code') != 0:
            raise RuntimeError(f'{stage} ended unsuccessfully: {child}')
        return summary

    with logpath.open('x', buffering=1) as log:
        log.write(json.dumps(run) + '\n')
        try:
            while True:
                receipts = [path / 'summary.json' for path in (args.environment_run, args.models_run)]
                for receipt in receipts:
                    if receipt.exists() and json.loads(receipt.read_text()).get('exit_code') != 0:
                        raise RuntimeError('Resource preparation failed: ' + str(receipt))
                if all(receipt.exists() for receipt in receipts):
                    break
                if base.now() >= setup_deadline:
                    raise RuntimeError('Setup deadline reached; no automatic retry')
                progress()
                time.sleep(30)
            python = str(ROOT / 'envs/balrog-games/bin/python')
            stage = 'cpu_units'; progress()
            command([sys.executable, '-B', 'scripts/reproduction/check_reproduction_cpu_units.py'], timeout=600)
            stage = 'paired_layers'; progress()
            command([sys.executable, '-B', 'scripts/reproduction/check_paired_placement.py'], timeout=660)
            stage = 'cpu_initial_states'; progress()
            cpu = command([python, '-B', 'scripts/reproduction/reproduce_balrog.py', 'check'], timeout=600)
            if cpu is None:
                raise RuntimeError('CPU check did not report its run directory')
            stage = 'paired_decode'; progress()
            gpu = command([python, '-B', 'scripts/reproduction/reproduce_balrog_parallel.py', 'check', '--hours', '1', '--launch'], timeout=300)
            if gpu is None or await_run(gpu, hours=1).get('check_passed') is not True:
                raise RuntimeError('Paired decode acceptance failed')
            stage = 'formal'; progress()
            formal = command([python, '-B', 'scripts/reproduction/reproduce_balrog_parallel.py', 'formal',
                '--cpu-summary', str(cpu / 'summary.json'), '--gpu-summary', str(gpu / 'summary.json'), '--launch'], timeout=300)
            if formal is None or await_run(formal, hours=None).get('completed_episodes') != 300:
                raise RuntimeError('Formal matrix did not complete all 300 trajectories')
            code = 0
        except BaseException as exc:
            error = {'type': type(exc).__name__, 'message': str(exc), 'stage': stage}
            traceback.print_exc(file=log)
        finished = base.now().isoformat()
        summary = {'run_tag': tag, 'run_type': 'smoke', 'check_passed': code == 0, 'exit_code': code,
                   'steps': steps, 'error': error, 'log': str(logpath), 'finished_at': finished}
        base.write_json(out / 'summary.json', summary, exclusive=True)
        with status.open('x') as stream:
            stream.write(f'exit_code={code}\nfinished_at={finished}\n')
        stage = 'completed' if code == 0 else 'diagnosis_required'; progress(error=error)
        log.write(json.dumps(summary) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
