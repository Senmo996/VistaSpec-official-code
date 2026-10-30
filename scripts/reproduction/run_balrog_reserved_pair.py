#!/usr/bin/env python3
"""Temporarily reserve pair zero while reusing the validated campaign and OOM policy.

This adapter changes process scheduling only. Its own source and reservation
are sealed separately; the original decoder/environment receipts stay valid.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from scripts.reproduction import reproduce_balrog_parallel as parallel
from scripts.reproduction import run_balrog_auto_recovery as recovery


def read(path):
    return json.loads(Path(path).read_text())


def check_adapter(run):
    if base.sha256(SELF) != run['reservation_adapter_sha256']:
        raise ValueError('Reservation adapter changed after preparation')
    reservation = Path(run['reservation'])
    if base.sha256(reservation) != run['reservation_sha256']:
        raise ValueError('Reservation changed after preparation')
    return read(reservation)


def prepare_supervisor(args):
    old = read(args.source_supervisor / 'run.json')
    ended = read(args.source_supervisor / 'summary.json')
    if ended['auto_restarts_used'] != 0:
        raise ValueError('This handoff supports the existing unused three-retry budget only')
    source = Path(ended['attempts'][-1]['run_dir'])
    if not Path(read(source / 'run.json')['logs']['status']).exists():
        raise ValueError('Source formal controller has not terminated')
    tag = base.new_tag('reserved-pair-auto-recovery')
    out, launch_id, logs = base.create_archive(ROOT, 'smoke', tag)
    command = [sys.executable, '-B', '-u', str(SELF), 'execute', '--run-dir', str(out)]
    run = {**old, 'run_tag': tag, 'source_run': str(source), 'logs': logs,
           'command': command, 'launch_id': launch_id, 'tmux_session': 'recover-' + tag,
           'purpose': 'Continue the original formal campaign with pair zero temporarily reserved for a finite diagnostic',
           'previous_supervisor': str(args.source_supervisor.resolve()),
           'reservation': str(args.reservation.resolve()),
           'reservation_sha256': base.sha256(args.reservation),
           'reservation_adapter_sha256': base.sha256(SELF), **base.evidence(ROOT)}
    base.write_json(out / 'run.json', run, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([tag, logs['status'], *command])
    launcher += ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    base.index_run(ROOT, out, 'smoke', logs)
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT), 'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': logs}), flush=True)


class SupervisorCommands:
    """Route only formal preparation through this scheduling adapter."""
    def __init__(self, reservation):
        self.reservation = reservation

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, argv, **kwargs):
        argv = list(argv)
        if 'scripts/reproduction/reproduce_balrog_parallel.py' in argv:
            argv[argv.index('scripts/reproduction/reproduce_balrog_parallel.py')] = str(SELF)
            argv += ['--reservation', self.reservation]
        return subprocess.run(argv, **kwargs)


def prepare_formal(reservation, original, **kwargs):
    out = original(**kwargs)
    run = read(out / 'run.json')
    run.update(reservation=str(reservation.resolve()), reservation_sha256=base.sha256(reservation),
               reservation_adapter_sha256=base.sha256(SELF),
               purpose='Continue frozen BALROG trajectories after a user-requested diagnostic resource handoff',
               scheduling_change='Group zero waits for diagnostic termination; three pairs work immediately, then all four claim remaining blocks')
    run['metrics'] += '; diagnostic overlap and three-pair interval are recorded resource-load changes'
    base.write_json(out / 'run.json', run)
    seal = read(out / 'seal.json')
    seal['run.json'] = base.sha256(out / 'run.json')
    seal[str(SELF)] = base.sha256(SELF)
    seal[str(reservation.resolve())] = base.sha256(reservation)
    base.write_json(out / 'seal.json', seal)
    return out


def gate(out, group_index):
    run = parallel.verify(out)
    reservation = check_adapter(run)
    if group_index != reservation['group_index']:
        return
    status = Path(reservation['release_status'])
    while not status.is_file():
        base.write_json(out / f'live-group-{group_index}.json', {
            'group_index': group_index, 'stage': 'reserved_for_native_diagnostic',
            'release_status': str(status), 'updated_at': base.now().isoformat(), 'pid': os.getpid()})
        print(json.dumps({'stage': 'waiting_for_diagnostic_exit', 'status': str(status),
                          'at': base.now().isoformat()}), flush=True)
        time.sleep(15)
    # The diagnostic's controller writes this status only after reaping its GPU
    # subprocess. The existing group also checks actual free VRAM before loading.
    base.write_json(out / 'reservation-released.json', {
        'released_at': base.now().isoformat(), 'diagnostic_status': status.read_text(),
        'reservation': run['reservation']}, exclusive=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'prepare-supervisor':
        parser = argparse.ArgumentParser()
        parser.add_argument('mode')
        parser.add_argument('--source-supervisor', type=Path, required=True)
        parser.add_argument('--reservation', type=Path, required=True)
        prepare_supervisor(parser.parse_args())
        return 0
    # The original runner constructs child commands from its module __file__.
    # Point those commands here without modifying its frozen source on disk.
    parallel.__file__ = str(SELF)
    if sys.argv[1] in ('execute', 'group'):
        out = Path(sys.argv[sys.argv.index('--run-dir') + 1]).resolve()
        run = read(out / 'run.json')
        check_adapter(run)
        if run.get('mode') != 'formal':
            recovery.subprocess = SupervisorCommands(run['reservation'])
            return recovery.execute(out)
        if sys.argv[1] == 'group':
            gate(out, int(sys.argv[sys.argv.index('--group-index') + 1]))
    elif '--reservation' in sys.argv:
        index = sys.argv.index('--reservation')
        reservation = Path(sys.argv[index + 1]).resolve()
        del sys.argv[index:index + 2]
        original = parallel.prepare
        parallel.prepare = lambda **kw: prepare_formal(reservation, original, **kw)
    return parallel.main()


if __name__ == '__main__':
    raise SystemExit(main())
