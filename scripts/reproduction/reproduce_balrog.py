#!/usr/bin/env python3
"""Check frozen BALROG episodes, prepare a fresh run, or launch that run.

No command downloads resources. ``check`` is CPU only; ``prepare`` queries GPU
identity but does not load a model. Only ``launch`` (or ``prepare --launch``)
starts inference. Existing runs and global configurations are never rewritten.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GAMES = ('babyai-goto', 'babyai-pickup', 'babyai-open', 'baba-goto', 'baba-make-win')
METHODS = ('ar', 'eagle3', 'dflash')
REPOSITORIES = ('BALROG', 'Minigrid-BALROG', 'baba-is-ai', 'DeepSpec')


def now():
    return datetime.now().astimezone()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    if exclusive:
        with path.open('x', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write('\n')
        return
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    temporary.replace(path)


def directory(path, description):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    try:
        with (path / 'README.md').open('x') as handle:
            handle.write(description + '\n')
    except FileExistsError:
        pass
    return path


def valid_run_tag(value):
    if not re.fullmatch(r'\d{8}-\d{6}-[a-zA-Z0-9][a-zA-Z0-9_-]*', value):
        raise ValueError('RUN_TAG must be YYYYMMDD-HHMMSS-descriptive-name')
    return value


def new_tag(suffix):
    return now().strftime('%Y%m%d-%H%M%S-') + suffix + '-' + uuid.uuid4().hex[:6]


def within_root(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Expected a repository-relative resource path')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Resource path escapes the repository')
    return resolved


def materialize_config(protocol, *, root, gpu_uuid, budget_hours=None, started=None):
    if budget_hours is not None and (isinstance(budget_hours, bool)
            or not isinstance(budget_hours, (int, float))
            or not math.isfinite(budget_hours) or budget_hours <= 0):
        raise ValueError('budget-hours must be omitted or a positive finite number')
    started = started or now()
    config = json.loads(json.dumps(protocol))
    try:
        config['absolute_deadline'] = None if budget_hours is None else (started + timedelta(hours=budget_hours)).isoformat()
    except OverflowError:
        raise ValueError('budget-hours is outside the supported datetime range') from None
    config['gpu_uuid'] = gpu_uuid
    for message in config['warmup']['messages']:
        for block in message['content']:
            if block['type'] == 'image':
                block['path'] = str(within_root(root, block['path']))
    return config


def controller_environment():
    return {'python_version': sys.version, 'interpreter': str(Path(sys.executable).absolute()),
            'packages': sorted(f'{d.metadata["Name"]}=={d.version}'
                               for d in importlib.metadata.distributions())}


def worker_environment(root):
    """Read the actual worker interpreter metadata without importing Torch/CUDA."""
    python = root / 'envs/gemma/bin/python'
    if not python.is_file():
        return None
    code = ('import importlib.metadata,json,sys; '
            'print(json.dumps({"python_version":sys.version,"interpreter":sys.executable,'
            '"packages":sorted(d.metadata["Name"]+"=="+d.version '
            'for d in importlib.metadata.distributions())}))')
    return json.loads(subprocess.check_output([str(python), '-B', '-c', code],
                                             text=True, timeout=30))


def source_hashes(root):
    paths = list((root / 'sdbench').rglob('*.py'))
    paths += [root / 'scripts' / name for name in
              ('reproduction/reproduce_balrog.py', 'reproduction/run_balrog_formal.py',
               'decode/run_decode_matrix.py', 'launch_job.sh')]
    paths += [root / 'models/manifest.json', root / 'third_party/manifest.json']
    gpu_driver = root / 'scripts/reproduction/check_reproduction_decode.py'
    if gpu_driver.is_file():
        paths.append(gpu_driver)
    for optional in ('scripts/reproduction/bootstrap_reproduction.py', 'scripts/reproduction/check_balrog_recovery.py',
                     'scripts/reproduction/run_balrog_auto_recovery.py', 'repro/manifest.json'):
        path = root / optional
        if path.is_file():
            paths.append(path)
    paired_driver = root / 'scripts/reproduction/reproduce_balrog_parallel.py'
    if paired_driver.is_file():
        paths.append(paired_driver)
    paths += list((root / 'repro/locks').glob('*.txt'))
    for name in REPOSITORIES:
        checkout = root / 'third_party' / name
        if not checkout.is_dir():
            raise FileNotFoundError(checkout)
        paths += list(checkout.rglob('*.py'))
    return {str(p.relative_to(root)): sha256(p) for p in sorted(set(paths))}


def evidence(root):
    protocol = root / 'repro/balrog'
    if not protocol.is_dir():
        raise FileNotFoundError(protocol)
    files = sorted(p for p in protocol.rglob('*') if p.is_file() and p.name != 'README.md')
    return {'source_hashes': source_hashes(root),
            'protocol_hashes': {str(p.relative_to(root)): sha256(p) for p in files},
            'controller_environment': controller_environment(),
            'worker_environment': worker_environment(root)}


def validate_validation(summary, current):
    if (summary.get('run_type') != 'smoke' or summary.get('check_passed') is not True
            or summary.get('exit_code') != 0 or summary.get('samples_checked') != 100
            or summary.get('max_steps') != 64):
        raise ValueError('A successful complete 100-sample CPU check is required')
    for key in ('source_hashes', 'protocol_hashes', 'controller_environment'):
        if not current.get(key) or summary.get(key) != current[key]:
            raise ValueError(f'Stale validation: {key} changed; run check again')


def validate_gpu_validation(summary, current, gpu_uuid, model_manifest_sha256):
    if (summary.get('run_type') != 'smoke' or summary.get('check_passed') is not True
            or summary.get('exit_code') != 0 or summary.get('models_full_sha256_verified') is not True):
        raise ValueError('A successful bounded GPU decode check is required')
    for key, expected in {'source_hashes': current['source_hashes'],
                          'protocol_hashes': current['protocol_hashes'],
                          'gpu_uuid': gpu_uuid,
                          'worker_environment': current.get('worker_environment'),
                          'model_manifest_sha256': model_manifest_sha256}.items():
        if not expected or summary.get(key) != expected:
            raise ValueError(f'Stale or incompatible GPU validation: {key}')


def repository_versions(root):
    manifest = json.loads((root / 'third_party/manifest.json').read_text())
    records = {item['name']: item for item in manifest['repositories']}
    versions = {}
    for name in REPOSITORIES:
        checkout = root / 'third_party' / name
        head = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'],
                                       text=True, timeout=15).strip()
        if head != records[name]['commit']:
            raise ValueError(f'Pinned source revision mismatch: {name}')
        dirty = subprocess.check_output(['git', '-C', str(checkout), 'diff', 'HEAD', '--name-only'],
                                        text=True, timeout=15).strip()
        if dirty:
            raise ValueError(f'Protected upstream source has local modifications: {name}')
        versions[name] = head
    return versions


def load_protocol(root):
    base = root / 'repro/balrog'
    config = json.loads((base / 'config.json').read_text())
    samples = [json.loads(line) for line in (base / 'samples.jsonl').read_text().splitlines() if line.strip()]
    if len(samples) != 100 or [s['game'] for s in samples] != list(GAMES) * 20:
        raise ValueError('Frozen protocol must contain 100 interleaved samples')
    if len({s['seed'] for s in samples}) != 100 or len({s['task_id'] for s in samples}) != 100:
        raise ValueError('Frozen task IDs and seeds must be unique')
    for index, sample in enumerate(samples):
        if (sample['index'] != index or type(sample['seed']) is not int
                or not 0 < sample['seed'] < 2**31 or sample['seed'] in (42, 4242)
                or not re.fullmatch('[a-zA-Z0-9_-]+', sample['task_id'])
                or not re.fullmatch('[0-9a-f]{64}', sample['initial_signature'])):
            raise ValueError('Invalid frozen sample metadata')
    required = {'samples_per_game': 20, 'game_order': list(GAMES), 'block_size': 20,
                'max_turns': 64, 'automatic_retries': 0, 'request_seconds': None,
                'trajectory_seconds': None,
                'generation': {'max_new_tokens': 8192, 'temperature': 0.0, 'repetition_penalty': 1.0}}
    if any(config.get(key) != value for key, value in required.items()):
        raise ValueError('Frozen protocol must retain the 100-sample/64-turn/8192-token settings')
    workers = {method: json.loads((base / 'workers' / f'{method}.json').read_text()) for method in METHODS}
    for method, worker in workers.items():
        required_worker = {'backend': 'gemma', 'method': method, 'dtype': 'float32',
                           'vision_dtype': 'bfloat16', 'max_context_tokens': 65536,
                           'enable_thinking': True, 'native_tool_protocol': False}
        if any(worker.get(key) != value for key, value in required_worker.items()):
            raise ValueError(f'Frozen worker configuration mismatch: {method}')
    for message in config['warmup']['messages']:
        for block in message['content']:
            if block['type'] == 'image':
                image = within_root(root, block['path'])
                if sha256(image) != block['sha256']:
                    raise ValueError('Warmup fixture checksum mismatch')
    return config, samples, workers


def model_readiness(root, workers):
    """Check local file presence/size and small-file hashes; no weight download."""
    manifest = json.loads((root / 'models/manifest.json').read_text())
    by_path = {m['local_path']: m for m in manifest['models']}
    required = {}
    for worker in workers.values():
        for kind in ('target', 'draft'):
            if kind + '_path' in worker:
                path, revision = worker[kind + '_path'], worker[kind + '_revision']
                if path in required and required[path] != revision:
                    raise ValueError('Workers disagree on a model revision')
                required[path] = revision
    checked = []
    for relative, revision in required.items():
        record = by_path.get(relative)
        if not record or record.get('revision') != revision or record.get('status') != 'verified':
            raise ValueError(f'Model manifest revision/status mismatch: {relative}')
        base = within_root(root, relative)
        if not record.get('files'):
            raise ValueError('Model manifest has no file checksums')
        for file in record['files']:
            if Path(file['path']).is_absolute() or '..' in Path(file['path']).parts:
                raise ValueError('Invalid model manifest filename')
            path = base / file['path']
            if not path.is_file() or path.stat().st_size != file['size']:
                raise ValueError(f'Missing or incorrectly sized model file: {relative}/{file["path"]}')
            if file['size'] <= 64 * 1024**2 and sha256(path) != file['sha256']:
                raise ValueError(f'Model small-file hash mismatch: {relative}/{file["path"]}')
        checked.append({'path': relative, 'revision': revision, 'files': len(record['files'])})
    return {'models': checked, 'checked_at': now().isoformat(),
            'scope': 'all file sizes; SHA256 for files <=64 MiB; run bootstrap full model verification before GPU use',
            'large_weight_sha256_checked_here': False}


def resolve_gpu(selection):
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total',
                                     '--format=csv,noheader,nounits'], text=True, timeout=15)
    matches = []
    for line in output.splitlines():
        index, device_uuid, name, memory = (part.strip() for part in line.split(',', 3))
        if selection in (index, device_uuid):
            matches.append({'index': int(index), 'uuid': device_uuid, 'name': name,
                            'memory_mib': int(memory)})
    if len(matches) != 1:
        raise ValueError('GPU must be an existing exact physical index or UUID')
    return matches[0]


def create_archive(root, run_type, run_tag):
    run_tag = valid_run_tag(run_tag)
    out = root / 'outputs/experiments' / run_type / 'balrog-reproduction' / run_tag
    if out.exists():
        raise FileExistsError(out)
    directory(root / 'outputs', '# Experiment artifacts\n\n[Experiments](experiments/README.md), [logs](logs/README.md), and [temporary data](tmp/README.md).')
    directory(root / 'outputs/experiments', '# Experiment runs\n\n[Smoke](smoke/README.md) and [formal](formal/README.md) runs; each run owns its frozen inputs and summary.')
    directory(out.parent.parent, f'# {run_type} experiments\n\n[BALROG reproduction](balrog-reproduction/README.md).')
    directory(out.parent, '# BALROG reproduction\n\nDated run directories contain frozen inputs, run.json, summary.json and referenced logs. New runs use unique tags.')
    out.mkdir()
    directory(out, '# BALROG reproduction run\n\n[Run metadata](run.json), [summary](summary.json). A formal run also contains its launcher and frozen protocol; logs are referenced from run.json.')
    logs = root / 'outputs/logs/eval' / run_type
    directory(root / 'outputs/logs', '# Logs\n\n[Evaluation](eval/README.md) records independent launcher, wait and status files.')
    directory(logs.parent, '# Evaluation logs\n\n[Smoke](smoke/README.md) and [formal](formal/README.md) logs are named by run and launch.')
    directory(logs, f'# {run_type} evaluation logs\n\nFiles are grouped by RUN_TAG.LAUNCH_ID; existing logs are never overwritten.')
    launch_id = now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8]
    prefix = logs / f'{run_tag}.{launch_id}'
    paths = {key: str(prefix) + suffix for key, suffix in
             [('launcher', '.launcher.log'), ('wait', '.wait.log'), ('status', '.status')]}
    return out, launch_id, paths


def index_run(root, out, run_type, logs):
    import fcntl
    relative = out.relative_to(root / 'outputs').as_posix()
    log = Path(logs['launcher']).relative_to(root / 'outputs').as_posix()
    status = Path(logs['status']).relative_to(root / 'outputs').as_posix()
    line = (f'\n### {run_type}: BALROG reproduction `{out.name}`\n\n'
            f'Frozen five-task protocol; [run]({relative}/run.json), [summary]({relative}/summary.json), '
            f'[log]({log}), [status]({status}).\n')
    with (root / 'outputs/README.md').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(line)
    with (out.parent / 'README.md').open('a') as handle:
        handle.write(f'\n- [{out.name}]({out.name}/README.md): {run_type} check or fresh formal run.\n')


def temporary_directory(root, run_type, run_tag):
    base = root / 'outputs/tmp'
    directory(base, '# Temporary run files\n\nDated subdirectories under smoke or formal hold disposable caches. Durable records are under experiments.')
    directory(base / run_type, f'# {run_type} temporary files\n\nEach run has an isolated directory referenced by its run metadata.')
    return directory(base / run_type / run_tag,
                     '# Temporary caches\n\nMatplotlib and runtime temporary files; no unique experimental results.')


def cpu_check(root=ROOT, run_tag=None):
    run_tag = run_tag or new_tag('balrog-reproduction-check')
    out, launch_id, logs = create_archive(root, 'smoke', run_tag)
    run = {'run_tag': run_tag, 'run_type': 'smoke', 'purpose': 'Verify all 100 frozen BALROG initial states and finite legal steps on CPU',
           'command': [sys.executable, '-B', 'scripts/reproduction/reproduce_balrog.py', 'check', '--run-tag', run_tag],
           'budget': {'samples': 100, 'steps_per_sample': 1, 'wall_seconds': 300, 'gpus': 0, 'model_calls': 0},
           'launch_id': launch_id, 'logs': logs, 'started_at': now().isoformat()}
    write_json(out / 'run.json', run, exclusive=True)
    summary = {'run_tag': run_tag, 'run_type': 'smoke', 'check_passed': False, 'exit_code': 1,
               'samples_checked': 0, 'max_steps': 64, 'logs': logs}
    write_json(out / 'summary.json', summary, exclusive=True)
    tmp = temporary_directory(root, 'smoke', run_tag)
    os.environ['TMPDIR'] = str(tmp)
    os.environ['MPLCONFIGDIR'] = str(tmp / 'matplotlib')
    index_run(root, out, 'smoke', logs)
    with Path(logs['launcher']).open('x', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(json.dumps(run), flush=True)
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_term = signal.getsignal(signal.SIGTERM)
        def timeout(signum, frame):
            raise TimeoutError('CPU check exceeded its 300-second budget')
        def interrupted(signum, frame):
            raise KeyboardInterrupt('CPU check interrupted')
        signal.signal(signal.SIGALRM, timeout)
        signal.signal(signal.SIGTERM, interrupted)
        previous_timer = signal.setitimer(signal.ITIMER_REAL, 300)
        try:
            from PIL import Image
            from sdbench.balrog_formal import observation_signature
            from sdbench.balrog_games import open_game
            before = evidence(root)
            config, samples, workers = load_protocol(root)
            versions = repository_versions(root)
            base = root / 'repro/balrog'
            for sample in samples:
                frozen = json.loads((base / 'initial-observations' / (sample['task_id'] + '.json')).read_text())
                with Image.open(base / 'initial-observations' / (sample['task_id'] + '.png')) as img:
                    frozen_signature = observation_signature({'image': img, 'text': frozen['text'], 'mission': frozen.get('mission')})
                if frozen_signature != sample['initial_signature']:
                    raise ValueError(f'Frozen observation signature mismatch: {sample["task_id"]}')
                env, observation, metadata = open_game(sample['game'], seed=sample['seed'], max_steps=64,
                                                      profiles_path=base / 'profiles.json')
                try:
                    if metadata['max_steps'] != 64 or observation_signature(observation) != sample['initial_signature']:
                        raise ValueError(f'Environment initial state differs: {sample["task_id"]}')
                    stepped = env.step(metadata['actions'][0])
                    if len(stepped) != 5 or 'image' not in stepped[0]:
                        raise ValueError('Environment step contract differs')
                finally:
                    env.close()
                summary['samples_checked'] += 1
                print(json.dumps({'sample': sample['task_id'], 'checked': summary['samples_checked']}), flush=True)
            after = evidence(root)
            if before != after:
                raise ValueError('Source, protocol or environment changed during CPU check')
            summary.update(after, source_versions=versions, check_passed=True, exit_code=0,
                           environment_steps=100, model_calls=0, gpu_calls=0,
                           check_scope='100 frozen initial signatures, max_steps=64, one legal CPU action each; no decoder validation')
        except BaseException as error:
            summary.update(error={'type': type(error).__name__, 'message': str(error)},
                           exit_code=130 if isinstance(error, KeyboardInterrupt) else 1)
            traceback.print_exc()
        finally:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
            signal.signal(signal.SIGALRM, previous_handler)
            signal.signal(signal.SIGTERM, previous_term)
            summary['finished_at'] = now().isoformat()
            write_json(out / 'summary.json', summary)
            with Path(logs['status']).open('x') as status:
                status.write(f'exit_code={summary["exit_code"]}\nfinished_at={summary["finished_at"]}\n')
    print(json.dumps({'run_dir': str(out), 'summary': str(out / 'summary.json'), **{k: summary[k] for k in ('check_passed', 'exit_code', 'samples_checked')}}))
    return summary['exit_code']


def prepare_formal(*, gpu, budget_hours, validation, gpu_validation, run_tag=None, root=ROOT):
    protocol, samples, workers = load_protocol(root)
    # Validate budget before hardware access or output creation.
    materialize_config(protocol, root=root, gpu_uuid='pending', budget_hours=budget_hours)
    validation = Path(validation).resolve()
    current = evidence(root)
    validate_validation(json.loads(validation.read_text()), current)
    versions = repository_versions(root)
    models = model_readiness(root, workers)
    if not (root / 'envs/gemma/bin/python').is_file():
        raise FileNotFoundError('envs/gemma/bin/python')
    device = resolve_gpu(str(gpu))
    if device['memory_mib'] < 65000:
        raise ValueError('Current runner waits for 65000 MiB free GPU memory; choose a GPU with sufficient total capacity')
    gpu_validation = Path(gpu_validation).resolve()
    validate_gpu_validation(json.loads(gpu_validation.read_text()), current, device['uuid'],
                            sha256(root / 'models/manifest.json'))
    config = materialize_config(protocol, root=root, gpu_uuid=device['uuid'], budget_hours=budget_hours)
    run_tag = run_tag or new_tag('balrog-reproduction-8192')
    out, launch_id, logs = create_archive(root, 'formal', run_tag)
    base = root / 'repro/balrog'
    for filename in ('profiles.json', 'samples.jsonl', 'sample-audit.json'):
        shutil.copyfile(base / filename, out / filename)
    shutil.copytree(base / 'initial-observations', out / 'initial-observations')
    directory(out / 'initial-observations', '# Frozen initial observations\n\nPNG/JSON pairs correspond to the exact sample order in ../samples.jsonl.')
    for relative, description in [('workers', 'Frozen AR/EAGLE-3/DFlash worker configurations.'),
                                  ('results', 'Episode and worker outputs: [episodes](episodes/README.md), [workers](workers/README.md).'),
                                  ('results/episodes', 'One subdirectory per decoding method and task.'),
                                  ('results/workers', 'Raw worker JSONL, warmup records and worker exit statuses.')]:
        directory(out / relative, description)
    write_json(out / 'config.json', config, exclusive=True)
    for method in METHODS:
        shutil.copyfile(base / 'workers' / f'{method}.json', out / 'workers' / f'{method}.json')
    (out / 'controller-freeze.txt').write_text('\n'.join(current['controller_environment']['packages']) + '\n')
    command = [sys.executable, '-B', '-u', 'scripts/reproduction/reproduce_balrog.py', 'execute', '--run-dir', str(out)]
    tmp = temporary_directory(root, 'formal', run_tag)
    launcher = out / 'launch.sh'
    launcher.write_text('#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd ' + shlex.quote(str(root)) + '\n'
        + 'export TMPDIR=' + shlex.quote(str(tmp)) + '\nexport MPLCONFIGDIR=' + shlex.quote(str(tmp / 'matplotlib')) + '\n'
        + 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
        + 'export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg\n'
        + 'exec bash scripts/launch_job.sh ' + shlex.join([run_tag, logs['status'], *command])
        + ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n')
    launcher.chmod(0o755)
    run = {'run_tag': run_tag, 'run_type': 'formal', 'created_at': now().isoformat(),
           'purpose': 'Reproduce the frozen 100-sample BALROG AR/EAGLE-3/DFlash protocol on this server',
           'question': 'Measure acceptance and latency by game and interaction depth under identical procedural seeds',
           'command': command, 'config_snapshot': 'config.json', 'samples': 'samples.jsonl',
           'matrix': {'samples': 100, 'methods': list(METHODS), 'episodes': 300, 'max_turns': 64},
           'models': workers, 'model_readiness': models, 'source_versions': versions,
           'source_hashes': {**current['source_hashes'], **current['protocol_hashes']},
           'protocol_hashes': current['protocol_hashes'],
           'controller_environment': current['controller_environment'],
           'worker_environment': current['worker_environment'],
           'validation': {'cpu': str(validation), 'cpu_sha256': sha256(validation),
                          'gpu': str(gpu_validation), 'gpu_sha256': sha256(gpu_validation),
                          'scope': 'Matching CPU protocol check and bounded GPU decode check on the selected GPU'},
           'budget': {'hours': budget_hours, 'absolute_deadline': config['absolute_deadline'],
                      'request_seconds': None, 'trajectory_seconds': None, 'max_turns': 64,
                      'max_new_tokens': 8192, 'gpu': device, 'automatic_retries': 0},
           'logs': logs, 'launch_id': launch_id, 'tmux_session': 'balrog-' + run_tag,
           'environment': {'controller_python': sys.executable, 'worker_python': 'envs/gemma/bin/python'},
           'acceptance': 'All 300 episodes terminal with metrics/errors retained, exit 0, complete summary',
           'metrics': 'All measured responses retained; aggregate acceptance counts, latency and token throughput; no unequal-work speedup claim'}
    write_json(out / 'run.json', run, exclusive=True)
    frozen = ['run.json', 'config.json', 'profiles.json', 'samples.jsonl', 'sample-audit.json', 'launch.sh']
    frozen += [f'workers/{method}.json' for method in METHODS]
    write_json(out / 'seal.json', {name: sha256(out / name) for name in frozen}, exclusive=True)
    write_json(out / 'summary.json', {'run_tag': run_tag, 'run_type': 'formal', 'state': 'prepared',
                                    'expected_episodes': 300, 'completed_episodes': 0, 'exit_code': None, 'logs': logs})
    write_json(out / 'live.json', {'stage': 'prepared', 'updated_at': now().isoformat()})
    index_run(root, out, 'formal', logs)
    return out


def verify_prepared_run(run_dir, root=ROOT):
    """Recheck immutable inputs and both interpreters immediately before use."""
    out = Path(run_dir).resolve()
    if not out.is_relative_to((root / 'outputs/experiments/formal/balrog-reproduction').resolve()):
        raise ValueError('launch accepts only fresh portable BALROG formal runs')
    run = json.loads((out / 'run.json').read_text())
    if run['run_type'] != 'formal' or (out / 'started.json').exists():
        raise ValueError('Only a fresh formal run can be launched; create a new RUN_TAG')
    for name, digest in json.loads((out / 'seal.json').read_text()).items():
        if sha256(out / name) != digest:
            raise ValueError('Frozen run input changed: ' + name)
    for name, digest in run['source_hashes'].items():
        if sha256(root / name) != digest:
            raise ValueError('Source changed after preparation: ' + name)
    if controller_environment() != run.get('controller_environment'):
        raise ValueError('Controller environment changed; use the validated controller interpreter and rerun checks')
    if not run.get('worker_environment') or worker_environment(root) != run['worker_environment']:
        raise ValueError('Gemma worker environment changed; rerun the bounded GPU check and prepare a new run')
    deadline = json.loads((out / 'config.json').read_text())['absolute_deadline']
    if deadline is not None and datetime.fromisoformat(deadline) <= now():
        raise ValueError('Prepared budget has expired; prepare a new run with an explicit budget')
    return out, run


def execute_run(run_dir, root=ROOT):
    out, run = verify_prepared_run(run_dir, root=root)
    from sdbench.balrog_formal import execute
    return execute(out)


def launch_run(run_dir, root=ROOT):
    out, run = verify_prepared_run(run_dir, root=root)
    for path in run['logs'].values():
        if Path(path).exists():
            raise FileExistsError(path)
    session = run['tmux_session']
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(root),
                    'bash', str(out / 'launch.sh')], check=True, timeout=15)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = Path(run['logs']['status'])
        log = Path(run['logs']['launcher'])
        if status.exists():
            receipt = {'state': 'exited_during_startup', 'status': status.read_text(),
                       'tmux_session': session, 'logs': run['logs']}
            write_json(out / 'startup-verification.json', receipt)
            raise RuntimeError('Experiment exited during startup; inspect status and launcher log')
        started = out / 'started.json'
        if started.exists() and log.exists() and log.stat().st_size:
            try:
                record = json.loads(started.read_text())
            except json.JSONDecodeError:
                time.sleep(0.2)
                continue
            try:
                os.kill(record['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                alive = subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True, timeout=5)
                if alive.returncode == 0:
                    receipt = {'state': 'controller_started', 'pid': record['pid'],
                               'verified_at': now().isoformat(), 'tmux_session': session,
                               'logs': run['logs'], 'run_dir': str(out),
                               'scope': 'Controller process, tmux session and launcher log; model readiness/progress remain visible in live.json'}
                    write_json(out / 'startup-verification.json', receipt)
                    return receipt
        time.sleep(0.2)
    raise RuntimeError(f'Startup not verified within 10 seconds; inspect tmux {session} and {run["logs"]["launcher"]}; no automatic retry')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    check = modes.add_parser('check', help='CPU-only 100 initial-state checks and one action per sample')
    check.add_argument('--run-tag')
    prepare = modes.add_parser('prepare', help='Create an independent formal run without inference')
    prepare.add_argument('--gpu', required=True, help='Exact physical nvidia-smi index or UUID')
    prepare.add_argument('--budget-hours', type=float, help='Optional explicit runtime limit; omitted means no fixed deadline')
    prepare.add_argument('--validation', type=Path, required=True, help='Successful check summary.json from this server')
    prepare.add_argument('--gpu-validation', type=Path, required=True,
                         help='Successful bounded decode check summary.json on the selected GPU')
    prepare.add_argument('--run-tag')
    prepare.add_argument('--launch', action='store_true', help='Explicitly start GPU inference after preparation')
    launch = modes.add_parser('launch', help='Launch and verify a previously prepared fresh run')
    launch.add_argument('--run-dir', type=Path, required=True)
    execute = modes.add_parser('execute', help='Validated launcher entry; checks inputs/environments before model execution')
    execute.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'check':
            return cpu_check(run_tag=args.run_tag)
        if args.action == 'execute':
            return execute_run(args.run_dir)
        if args.action == 'prepare':
            out = prepare_formal(gpu=args.gpu, budget_hours=args.budget_hours,
                                 validation=args.validation, gpu_validation=args.gpu_validation,
                                 run_tag=args.run_tag)
            record = {'run_dir': str(out), 'state': 'prepared', 'inference_started': False,
                      'launch_command': [sys.executable, 'scripts/reproduction/reproduce_balrog.py', 'launch', '--run-dir', str(out)]}
            if args.launch:
                record = launch_run(out)
        else:
            record = launch_run(args.run_dir)
        print(json.dumps(record))
        return 0
    except Exception as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__, 'error': str(error)}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    raise SystemExit(main())
