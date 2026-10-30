"""Archives for the second, multimodal-specific SD transfer experiment."""
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from alfworld_runs import append_once, directory, digest, now, write

TOPIC = 'multimodal-agent-transfer'


def archive(run_type, label, purpose='eval'):
    topic = directory(ROOT / 'outputs/experiments' / run_type / TOPIC,
        '# Multimodal SD transfer\n\nDated runs hold resource preparation, capacity checks or formal comparisons. '
        'Each run has run.json, summary.json, a README and links to its logs. Formal and diagnostic evidence remain separate.')
    append_once(topic.parent / 'README.md', f'- [{TOPIC}]({TOPIC}/README.md): Multimodal SD static generation and BALROG transfer; current methods are MSD and MSD+ViSkip.')
    tag = datetime.now().strftime('%Y%m%d-%H%M%S-') + label + '-' + uuid.uuid4().hex[:6]
    out = topic / tag
    out.mkdir()
    logs = directory(ROOT / 'outputs/logs' / purpose / run_type,
        '# ' + run_type + ' logs\n\nRUN_TAG.LAUNCH_ID identifies each unique launch, log and terminal status.')
    launch = datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch)
    tmp = directory(ROOT / 'outputs/tmp' / run_type / tag,
        '# Stage-two scratch\n\nPer-run downloads, build scratch and generated diagnostic input; persistent evidence is archived in the matching experiment.')
    return out, {'run_tag': tag, 'run_type': run_type, 'created_at': now(), 'launch_id': launch,
        'tmux_session': 'stage2-' + tag, 'tmp_dir': str(tmp),
        'logs': {'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'}}


def seal(out, run, command):
    run['command'] = list(map(str, command))
    write(out / 'run.json', run, exclusive=True)
    write(out / 'summary.json', {'run_tag': out.name, 'run_type': run['run_type'], 'state': 'prepared',
        'exit_code': None, 'logs': run['logs']}, exclusive=True)
    env = {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'TMPDIR': run['tmp_dir'],
           'MPLCONFIGDIR': run['tmp_dir'] + '/matplotlib', 'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy'}
    script = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(ROOT)) + '\n'
    script += ''.join('export ' + k + '=' + shlex.quote(v) + '\n' for k, v in env.items())
    script += 'exec bash scripts/launch_job.sh ' + shlex.join([out.name, run['logs']['status'], *run['command']])
    script += ' > ' + shlex.quote(run['logs']['launcher']) + ' 2>&1\n'
    (out / 'launch.sh').write_text(script)
    (out / 'README.md').write_text('# ' + out.name + '\n\n' + run['purpose'] + '\n\n'
        '[Run](run.json) fixes scope, resources and commands; [summary](summary.json) reports current/final state; '
        '[launcher](launch.sh) preserves logs and real exit status. Inputs and result directories are linked when present.\n')
    append_once(out.parent / 'README.md', f'- [{out.name}]({out.name}/README.md): {run["purpose"]}')
    rel = out.relative_to(ROOT / 'outputs')
    append_once(ROOT / 'outputs/README.md', f'### {run["run_type"]}: {TOPIC} `{out.name}`\n\n'
        f'{run["purpose"]} [run]({rel}/run.json), [summary]({rel}/summary.json), '
        f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')


def launch(out, run):
    subprocess.run(['tmux', 'new-session', '-d', '-s', run['tmux_session'], '-c', str(ROOT),
                    'bash', str(out / 'launch.sh')], check=True)

