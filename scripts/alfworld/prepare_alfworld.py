#!/usr/bin/env python3
"""Install a separate, text-only ALFWorld CPU environment and archive the result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, archive, directory, digest, launch, now, prepare_launcher, write


def prepare():
    out, run = archive('alfworld-environment', purpose='other')
    tmp = directory(ROOT / 'outputs/tmp/smoke' / out.name,
        '# ALFWorld preparation temporary files\n\nInstaller/build temporary files belong to this run and may be regenerated.')
    cache = directory(ROOT / 'outputs/cache/alfworld',
        '# ALFWorld cache\n\n[uv](uv/): reusable package cache, managed by uv. Data archives will be documented separately if downloaded.')
    run.update(purpose='Install and inspect the official ALFWorld text-only package in an independent CPU environment',
        budget={'gpu_count': 0, 'model_calls': 0, 'automatic_retries': 0, 'max_disk_gib': 5,
                'wall_seconds': None, 'cpu_threads': 2},
        acceptance=['Pinned ALFWorld and TextWorld packages import successfully', 'CPU environment lock is archived',
                    'Existing Gemma and BALROG environments are not modified'],
        environment=str(ROOT / 'envs/alfworld-text'),
        packages=['alfworld==0.4.2', 'textworld[pddl]==1.7.0', 'numpy==1.23.5', 'pillow==11.3.0', 'termcolor==3.1.0', 'pyyaml==6.0.3'],
        package_index='https://mirrors.nju.edu.cn/pypi/web/simple',
        source='https://github.com/alfworld/alfworld', code_sha256=digest(__file__))
    prepare_launcher(out, run, [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)],
        {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'UV_CACHE_DIR': cache / 'uv', 'TMPDIR': tmp,
         'no_proxy': 'mirrors.nju.edu.cn,pypi.org,files.pythonhosted.org', 'NO_PROXY': 'mirrors.nju.edu.cn,pypi.org,files.pythonhosted.org'})
    launch(out, run)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    env = Path(run['environment'])
    summary = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'state': 'running', 'check_passed': False,
        'logs': run['logs'], 'started_at': now()}
    write(out / 'summary.json', summary)
    commands = []
    code = 1
    try:
        if env.exists():
            raise FileExistsError('Refusing to change an existing environment: ' + str(env))
        uv = ROOT / 'envs/repro-tools/bin/uv'
        commands.append([str(uv), 'venv', '--python', str(ROOT / 'envs/balrog-games/bin/python'), str(env)])
        commands.append([str(uv), 'pip', 'install', '--python', str(env / 'bin/python'), '--index-url', run['package_index'], *run['packages']])
        write(out / 'commands.json', commands)
        for command in commands:
            print(json.dumps({'started_at': now(), 'command': command}), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
        directory(env, '# ALFWorld text CPU environment\n\nPython 3.10; official ALFWorld text-only runtime. '
            'bin/lib are managed by uv. Model inference uses the separate Gemma environment. '
            'Deployment records and exact package lock are under outputs/experiments/smoke/alfworld-text/.')
        frozen = subprocess.check_output([str(uv), 'pip', 'freeze', '--python', str(env / 'bin/python')], text=True)
        (out / 'requirements.lock').write_text(frozen)
        probe = subprocess.check_output([str(env / 'bin/python'), '-B', '-c',
            'import alfworld, textworld, importlib.metadata as m; print({p:m.version(p) for p in ["alfworld","textworld","numpy"]})'], text=True)
        (out / 'imports.txt').write_text(probe)
        summary.update(check_passed=True, state='completed', imports=probe, environment=str(env), lock='requirements.lock')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        summary.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    summary.update(exit_code=code, finished_at=now())
    write(out / 'summary.json', summary)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'execute'])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    else:
        raise SystemExit(execute(args.run_dir))
