"""Run directories, launchers and index entries for the agent SD cause analysis."""
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, write, now

TOPIC = 'agent-sd-cause-analysis'


def archive(run_type, label, purpose='eval'):
    topic = directory(ROOT / 'outputs/experiments' / run_type / TOPIC,
        '# Agent SD cause analysis\n\nDiagnostic experiments and analyses explaining why speculative decoding gains drop in multimodal agents. '
        'Each dated run holds run.json, summary.json, a README and links to its logs. '
        'Overview: [docs/research/agent-sd-cause-analysis.md](../../../../docs/research/agent-sd-cause-analysis.md).')
    append_once(topic.parent / 'README.md', f'- [{TOPIC}]({TOPIC}/README.md): why SD gains drop in multimodal agents (paper section 2.3).')
    tag = datetime.now().strftime('%Y%m%d-%H%M%S-') + label + '-' + uuid.uuid4().hex[:6]
    out = topic / tag
    out.mkdir()
    logs = directory(ROOT / 'outputs/logs' / purpose / run_type,
        '# ' + run_type + ' logs\n\nRUN_TAG.LAUNCH_ID identifies each unique launch, log and terminal status.')
    launch_id = datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch_id)
    tmp = directory(ROOT / 'outputs/tmp' / run_type / tag,
        '# Cause-analysis scratch\n\nPer-run temporary files; persistent evidence is in the matching experiment directory.')
    return out, {'run_tag': tag, 'run_type': run_type, 'created_at': now(), 'launch_id': launch_id,
        'tmux_session': 'cause-' + tag, 'tmp_dir': str(tmp),
        'logs': {'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'}}


def seal(out, run, command):
    run['command'] = list(map(str, command))
    write(out / 'run.json', run, exclusive=True)
    write(out / 'summary.json', {'run_tag': out.name, 'run_type': run['run_type'], 'state': 'prepared',
        'check_passed': False, 'exit_code': None, 'logs': run['logs']}, exclusive=True)
    env = {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'TMPDIR': run['tmp_dir'],
           'MPLCONFIGDIR': run['tmp_dir'] + '/matplotlib', 'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy'}
    script = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    script += ''.join('export ' + k + '=' + shlex.quote(v) + '\n' for k, v in env.items())
    script += 'exec bash scripts/launch_job.sh ' + shlex.join([out.name, run['logs']['status'], *run['command']])
    script += ' > ' + shlex.quote(run['logs']['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(script)
    (out / 'README.md').write_text('# ' + out.name + '\n\n' + run['purpose'] + '\n\n'
        '[Run](run.json) fixes scope, resources and commands; [summary](summary.json) reports current/final state; '
        '[launcher](launch.sh) preserves logs and real exit status. Raw evidence is under results/.\n')
    append_once(out.parent / 'README.md', f'- [{out.name}]({out.name}/README.md): {run["purpose"]}')
    rel = out.relative_to(ROOT / 'outputs')
    append_once(ROOT / 'outputs/README.md', f'### {run["run_type"]}: {TOPIC} `{out.name}`\n\n'
        f'{run["purpose"]} [run]({rel}/run.json), [summary]({rel}/summary.json), '
        f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')


def launch(out, run):
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                    'bash', str(out / 'launch.sh')], check=True)
