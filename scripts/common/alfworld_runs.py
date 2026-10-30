"""Archive ALFWorld work without changing the active BALROG experiment code."""
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now().astimezone().isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value, exclusive=False):
    path = Path(path)
    if exclusive:
        with path.open('x') as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
    else:
        tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
        with tmp.open('x') as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
        os.replace(tmp, path)


def directory(path, description):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if not (path / 'README.md').exists():
        (path / 'README.md').write_text(description + '\n')
    return path


def append_once(path, line):
    with Path(path).open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if line not in f.read():
            f.write('\n' + line + '\n')


def archive(name, purpose='eval', run_type='smoke'):
    tag = datetime.now().strftime('%Y%m%d-%H%M%S-') + name + '-' + uuid.uuid4().hex[:6]
    topic = directory(ROOT / 'outputs/experiments' / run_type / 'alfworld-text',
        '# ALFWorld text\n\nEach dated run holds its frozen inputs, run.json, summary.json and results. '
        'Environment preparation and development checks are smoke runs; formal results must use separate formal runs.')
    append_once(topic.parent / 'README.md', '- [ALFWorld text](alfworld-text/README.md): text environment preparation and Agent evaluation.')
    out = topic / tag
    out.mkdir()
    logs = ROOT / 'outputs/logs' / purpose / run_type
    directory(logs.parent, '# ' + purpose + ' logs\n\n[Smoke](smoke/README.md): preparation and development checks.')
    directory(logs, '# ' + run_type + ' logs\n\nFiles share RUN_TAG.LAUNCH_ID and are never overwritten.')
    launch = datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch)
    return out, {'run_tag': tag, 'run_type': run_type, 'created_at': now(), 'launch_id': launch,
        'logs': {k: str(prefix) + '.' + k + ext for k, ext in [('launcher', '.log'), ('wait', '.log'), ('status', '')]},
        'tmux_session': 'alfworld-' + tag}


def prepare_launcher(out, run, command, environment=None):
    run['command'] = list(map(str, command))
    write(out / 'run.json', run, exclusive=True)
    write(out / 'summary.json', {'run_tag': run['run_tag'], 'run_type': run['run_type'],
        'state': 'prepared', 'check_passed': False, 'exit_code': None, 'logs': run['logs']}, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    if environment:
        for key, value in environment.items():
            launcher += 'export ' + key + '=' + shlex.quote(str(value)) + '\n'
    launcher += 'exec bash scripts/launch_job.sh ' + shlex.join([
        run['run_tag'], run['logs']['status'], *run['command']]) + ' > ' + shlex.quote(run['logs']['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(launcher)
    (out / 'README.md').write_text('# ' + run['run_tag'] + '\n\n' + run['purpose'] + '\n\n'
        '[Run](run.json) freezes purpose, budget, commands and log paths; [summary](summary.json) records current/final state. '
        '[Launcher](launch.sh) starts the recorded command. Additional files are named by their evidence role.\n')
    append_once(out.parent / 'README.md', '- [' + out.name + '](' + out.name + '/README.md): ' + run['purpose'])
    relative = out.relative_to(ROOT / 'outputs')
    append_once(ROOT / 'outputs/README.md', f'### {run["run_type"]}: ALFWorld text `{out.name}`\n\n'
        f'{run["purpose"]} [run]({relative}/run.json), [summary]({relative}/summary.json), '
        f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')


def launch(out, run):
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                    'bash', str(out / 'launch.sh')], check=True)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}, ensure_ascii=False), flush=True)
