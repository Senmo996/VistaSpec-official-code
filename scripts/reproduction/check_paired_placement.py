#!/usr/bin/env python3
"""Archive two finite GPU placement tests before loading full model weights."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction.reproduce_balrog_parallel import pair_devices


def main():
    groups = pair_devices('0,5')
    tag = base.new_tag('paired-layer-check')
    out, launch_id, logs = base.create_archive(ROOT, 'smoke', tag)
    temporary = base.temporary_directory(ROOT, 'smoke', tag)
    code = ("import sys,unittest,torch; sys.path.insert(0,'tests'); "
            "assert torch.cuda.is_available() and torch.cuda.device_count()==2; "
            "suite=unittest.defaultTestLoader.loadTestsFromName('test_gemma_placement'); "
            "r=unittest.TextTestRunner(verbosity=2).run(suite); "
            "sys.exit(0 if r.wasSuccessful() and r.testsRun==2 and not r.skipped else 1)")
    command = [str(ROOT / 'envs/gemma/bin/python'), '-B', '-c', code]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(d['uuid'] for d in groups[0]),
                       TMPDIR=str(temporary), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    run = {'run_tag': tag, 'run_type': 'smoke', 'purpose': 'Exact two-GPU layer placement, real Gemma decoder and KV rollback',
           'command': command, 'groups': groups, 'budget': {'wall_seconds': 600, 'gpu_count': 2,
           'tests': 2, 'automatic_retries': 0, 'checkpoint_loads': 0}, 'seeds': [17, 19],
           'logs': logs, 'launch_id': launch_id, 'started_at': base.now().isoformat()}
    base.write_json(out / 'run.json', run, exclusive=True)
    error, exit_code = None, 1
    with Path(logs['launcher']).open('x') as log:
        log.write(json.dumps(run) + '\n'); log.flush()
        try:
            exit_code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=600).returncode
        except subprocess.TimeoutExpired:
            exit_code, error = 124, 'Placement tests exceeded 600 seconds'
        except BaseException as exc:
            error = str(exc)
    summary = {'run_tag': tag, 'run_type': 'smoke', 'check_passed': exit_code == 0,
               'exit_code': exit_code, 'error': error, 'logs': logs, 'finished_at': base.now().isoformat()}
    base.write_json(out / 'summary.json', summary, exclusive=True)
    with Path(logs['status']).open('x') as f:
        f.write(f'exit_code={exit_code}\nfinished_at={summary["finished_at"]}\n')
    base.index_run(ROOT, out, 'smoke', logs)
    print(json.dumps({'run_dir': str(out), **summary}), flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
