"""Wait for the reserved GPUs, run the image-ablation smoke, and start the formal run only if it passes.

python3 -B scripts/image_ablation/smoke_then_formal.py WAIT_LOG [EXCLUDE_GPUS]
EXCLUDE_GPUS is a comma-separated list of GPU indices or UUIDs; their pairs are used by neither run.
Run under scripts/launch_job.sh in a named tmux session. The smoke and the formal run each get their own
archived run directory, tmux session and status file; this script only sequences them. It exits nonzero
without starting the formal run if the smoke fails or ends without a status file.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import now
from scripts.image_ablation.run_image_ablation import select_pairs

RUNNER = ROOT / 'scripts/image_ablation/run_image_ablation.py'
DEVELOPMENT_DATA = ROOT / 'outputs/experiments/smoke/balrog-image-ablation/20261030-113658-image-ablation-data-development-c0e7b5'
FIXED_DATA = ROOT / 'outputs/experiments/smoke/balrog-image-ablation/20261030-113700-image-ablation-data-fixed100-f64252'
THRESHOLD_MIB, WAIT_INTERVAL, STATUS_INTERVAL = 500, 60, 30


def log(message, **values):
    print(json.dumps(dict(at=now(), message=message, **values)), flush=True)


def reserved_gpus(exclude):
    return [uuid for pair in select_pairs(exclude)[0] for uuid in pair]


def wait_free(uuids, wait_log, stage):
    """Block until every reserved GPU uses at most THRESHOLD_MIB; one wait-log line per check."""
    started = now()
    while True:
        usage = subprocess.check_output(['nvidia-smi', '-i', ','.join(uuids), '--query-gpu=uuid,memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
        busy = {uuid: int(mib) for uuid, mib in (line.split(', ') for line in usage.strip().splitlines())
                if int(mib) > THRESHOLD_MIB}
        with open(wait_log, 'a') as f:
            f.write(json.dumps(dict(at=now(), stage=stage, waiting_since=started, busy_mib=busy,
                                    threshold_mib=THRESHOLD_MIB, interval_seconds=WAIT_INTERVAL)) + '\n')
        if not busy:
            log('reserved GPUs free', stage=stage, waiting_since=started)
            return
        time.sleep(WAIT_INTERVAL)


def prepare(*args):
    output = subprocess.run([sys.executable, '-B', str(RUNNER), 'prepare', *args], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout
    launched = json.loads(output.strip().splitlines()[-1])
    log('launched', **launched)
    return launched


def wait_finished(launched):
    status = Path(launched['logs']['status'])
    while not status.exists():
        alive = subprocess.run(['tmux', 'has-session', '-t', launched['tmux_session']],
                               capture_output=True).returncode == 0
        if not alive and not status.exists():
            raise RuntimeError('Run session ended without a status file: ' + launched['run_dir'])
        time.sleep(STATUS_INTERVAL)
    return json.loads((Path(launched['run_dir']) / 'summary.json').read_text())


def main(wait_log, exclude=''):
    uuids = reserved_gpus(tuple(g for g in exclude.split(',') if g))
    log('reserved GPUs', gpus=uuids, excluded=exclude)
    wait_free(uuids, wait_log, 'before_smoke')
    smoke = prepare('--run-type', 'smoke', '--data-run', str(DEVELOPMENT_DATA), '--exclude-gpus', exclude)
    summary = wait_finished(smoke)
    log('smoke finished', state=summary.get('state'), check_passed=summary.get('check_passed'),
        coverage=summary.get('coverage'), source_reproduction=summary.get('source_reproduction'),
        workload=summary.get('workload'))
    if not summary.get('check_passed'):
        log('smoke did not pass; formal run not started', run_dir=smoke['run_dir'])
        return 1
    wait_free(uuids, wait_log, 'before_formal')
    formal = prepare('--run-type', 'formal', '--data-run', str(FIXED_DATA), '--runner-check', smoke['run_dir'],
                     '--exclude-gpus', exclude)
    log('formal run started; this sequencer exits, the formal run continues in its own session',
        run_dir=formal['run_dir'], tmux_session=formal['tmux_session'])
    return 0


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        raise SystemExit('usage: smoke_then_formal.py WAIT_LOG [EXCLUDE_GPUS]')
    raise SystemExit(main(*sys.argv[1:]))
