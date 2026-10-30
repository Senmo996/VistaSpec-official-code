#!/usr/bin/env python3
"""Restore pinned reproduction resources without adopting existing environments.

Run `plan` (the default) first. Downloads and installation happen only through
the explicit sources, environments, and models commands. No command launches
an experiment or loads a model. Existing manifests are always read-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
import uuid

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SOURCES = ('DeepSpec', 'BALROG', 'Minigrid-BALROG', 'baba-is-ai')
PRIMARY_MODELS = ('gemma-4-12B-it', 'eagle3_gemma4_12b_ttt7', 'dflash_gemma4_12b_block7')
MARKER = '.bootstrap-reproduction.json'
OWNER = 'multi_agent_spec.bootstrap_reproduction.v1'
HEX_COMMIT = re.compile(r'^[0-9a-f]{40}$')
_OPERATION_LOG = None
CUDA_WHEELS = {
    'torch-2.9.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl':
        '7cb4018f4ce68b61fd3ef87dc1c4ca520731c7b5b200e360ad47b612d7844063',
    'torchvision-0.24.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl':
        'cf84eae1d2d12a7d261a7496eca00dd927b71792011b1e84d4162c950eb3201d',
}


def select_records(records, primary, *, all_resources=False):
    names = [r['name'] for r in records]
    if len(set(names)) != len(names) or not set(primary) <= set(names):
        raise ValueError('Manifest has duplicate names or missing primary resources')
    return [r for r in records if all_resources or r['name'] in primary]


def resource_path(root, category, record):
    """Rebase historical absolute paths while rejecting ambiguous destinations."""
    name = record['name']
    if not isinstance(name, str) or name in ('', '.', '..') or '/' in name or '\\' in name:
        raise ValueError('Invalid resource name')
    old = PurePosixPath(record.get('local_path', f'{category}/{name}'))
    if '..' in old.parts or old.parts[-2:] != (category, name):
        raise ValueError('Manifest local_path does not match resource category/name')
    if not old.is_absolute() and len(old.parts) != 2:
        raise ValueError('Manifest relative path has unexpected prefix')
    return Path(root) / category / name


def manifest_records(root, category, all_resources=False):
    data = json.loads((Path(root) / category / 'manifest.json').read_text())
    key, primary = ('repositories', PRIMARY_SOURCES) if category == 'third_party' else ('models', PRIMARY_MODELS)
    records = select_records(data[key], primary, all_resources=all_resources)
    for record in records:
        resource_path(root, category, record)
        pin = record['commit' if category == 'third_party' else 'revision']
        if not HEX_COMMIT.fullmatch(pin):
            raise ValueError('Resource requires a complete immutable commit: ' + record['name'])
    return records


def run_command(command, *, cwd=None, timeout=600, input_text=None, env=None):
    """Keep raw subprocess errors private: download errors may contain credentials."""
    if _OPERATION_LOG is not None:
        _OPERATION_LOG.write(json.dumps({'started_at': datetime.now().astimezone().isoformat(),
                                        'command': [str(v) for v in command], 'timeout_seconds': timeout}) + '\n')
        _OPERATION_LOG.flush()
    try:
        result = subprocess.run([str(v) for v in command], cwd=cwd, env=env,
                                input=input_text, text=True, capture_output=True,
                                timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f'{Path(command[0]).name} exceeded {timeout} seconds') from None
    if result.returncode:
        if _OPERATION_LOG is not None:
            # Keep actionable package/network failures without publishing URLs
            # (which can carry credentials) or credential-bearing environment values.
            detail = re.sub(r'https?://[^\s]+', '<redacted-url>', (result.stderr or '')[-8000:])
            for key, value in os.environ.items():
                if value and len(value) >= 6 and any(word in key.upper() for word in ('TOKEN', 'PASSWORD', 'SECRET', 'API_KEY')):
                    detail = detail.replace(value, '<redacted-secret>')
            _OPERATION_LOG.write(json.dumps({'exit_code': result.returncode, 'error_detail': detail}) + '\n')
            _OPERATION_LOG.flush()
        raise RuntimeError(f'{Path(command[0]).name} failed with exit code {result.returncode}; '
                           'raw child output withheld to avoid exposing credentials')
    return result.stdout


def git(path, *args):
    return run_command(['git', '-C', path, *args], timeout=300)


def check_checkout(path, commit, expected_patch=b''):
    path = Path(path)
    if path.is_symlink() or not (path / '.git').exists():
        raise ValueError('Source must be a nonsymlink Git checkout: ' + str(path))
    if git(path, 'rev-parse', 'HEAD').strip() != commit:
        raise ValueError('Existing source commit differs from manifest: ' + str(path))
    if git(path, 'ls-files', '--others', '--exclude-standard').strip():
        raise ValueError('Existing source has untracked files: ' + str(path))
    actual = git(path, 'diff', '--no-ext-diff', '--binary', 'HEAD').encode()
    if actual and actual != expected_patch:
        raise ValueError('Existing source has unexpected changes: ' + str(path))
    return bool(actual)


def source_patch(root, name):
    path = Path(root) / 'repro/patches' / f'{name}.patch'
    if name in ('ViSpec', 'HiViS') and not path.is_file():
        raise ValueError('Required project patch is missing: ' + str(path))
    return path.read_bytes() if path.is_file() else b''


def ensure_source(root, record):
    path = resource_path(root, 'third_party', record)
    patch = source_patch(root, record['name'])
    url = record['url']
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or parsed.username or parsed.password:
        raise ValueError('Source manifest requires a public HTTPS URL without credentials')
    if not path.exists() and not path.is_symlink():
        # Never checkout or reset an existing directory. Interrupted clones remain
        # available for diagnosis and are refused on a later invocation.
        run_command(['git', 'clone', '--no-checkout', '--depth', '1', '--filter=blob:none', url, path],
                    cwd=root, timeout=300)
        git(path, 'fetch', '--depth', '1', 'origin', record['commit'])
        git(path, 'checkout', '--detach', record['commit'])
    if git(path, 'remote', 'get-url', 'origin').strip() != url:
        raise ValueError('Existing checkout origin differs from manifest: ' + record['name'])
    patched = check_checkout(path, record['commit'], patch)
    if patch and not patched:
        patch_path = Path(root) / 'repro/patches' / f'{record["name"]}.patch'
        git(path, 'apply', '--check', str(patch_path))
        git(path, 'apply', str(patch_path))
        check_checkout(path, record['commit'], patch)


def ownership(path, kind, name):
    if path.is_symlink():
        raise ValueError('Refusing symlink destination: ' + str(path))
    if not path.exists():
        return None
    try:
        marker = json.loads((path / MARKER).read_text())
    except (OSError, ValueError):
        raise ValueError('Existing destination is not bootstrap-owned: ' + str(path)) from None
    if marker.get('owner') != OWNER or marker.get('kind') != kind or marker.get('name') != name:
        raise ValueError('Existing destination is not bootstrap-owned: ' + str(path))
    return marker


def write_marker(path, kind, name, **details):
    (path / MARKER).write_text(json.dumps(dict(owner=OWNER, kind=kind, name=name, **details), indent=2) + '\n')


def install_commands(root, name, uv):
    python = Path(root) / 'envs' / name / 'bin/python'
    lock = Path(root) / 'repro/locks' / f'{name}.txt'
    base = [uv, 'pip', 'install', '--python', str(python), '--no-deps']
    if name == 'gemma':
        # The explicit extra index supplies +cu128 wheels; the full lock pins
        # every package so the index does not select arbitrary newer versions.
        return [base + ['--extra-index-url', 'https://download.pytorch.org/whl/cu128',
                        '--index-strategy', 'unsafe-best-match', '-r', str(lock), 'pip==24.3.1']]
    return [base + ['-r', str(lock)],
            base + ['-e', str(Path(root) / 'third_party/Minigrid-BALROG'),
                    '-e', str(Path(root) / 'third_party/baba-is-ai')]]


def ensure_environment(root, name, interpreter, uv):
    path = Path(root) / 'envs' / name
    marker = ownership(path, 'environment', name)  # Check before ANY child process.
    lock = Path(root) / 'repro/locks' / f'{name}.txt'
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    if name == 'balrog-games':
        for record in manifest_records(root, 'third_party'):
            if record['name'] in ('Minigrid-BALROG', 'baba-is-ai'):
                check_checkout(resource_path(root, 'third_party', record), record['commit'])
    if marker and marker.get('ready') and marker.get('lock_sha256') == digest and (path / 'bin/python').is_file():
        print('Environment already prepared:', name, flush=True)
        return
    expected = '3.12' if name == 'gemma' else '3.10'
    version = run_command([interpreter, '-B', '-c', 'import sys; print("%d.%d" % sys.version_info[:2])']).strip()
    if version != expected:
        raise ValueError(f'{name} requires Python {expected}, received {version}')
    if marker is None:
        path.mkdir(parents=True, exist_ok=False)
        write_marker(path, 'environment', name, ready=False, lock_sha256=digest)
    # uv creates a venv without requiring distro ensurepip/python-venv packages.
    if not (path / 'bin/python').exists():
        run_command([uv, 'venv', '--allow-existing', '--python', interpreter,
                     '--no-python-downloads', path], cwd=root, timeout=180)
    env = dict(os.environ, UV_CACHE_DIR=str(Path(root) / 'outputs/cache/reproduction-uv'),
               UV_NO_PROGRESS='1', UV_HTTP_TIMEOUT='60', UV_HTTP_RETRIES='0',
               UV_PYTHON_DOWNLOADS='never')
    commands = install_commands(root, name, uv)
    if name == 'gemma' and os.environ.get('REPRO_DIRECT_PYPI') == '1':
        # Some hosts can reach PyPI directly but not the PyTorch mirror's
        # duplicate NVIDIA wheels. Preserve every pin while separating indexes.
        pins = [line.strip() for line in lock.read_text().splitlines() if line.strip() and not line.startswith('#')]
        cuda = [line for line in pins if line.split('==')[0] in ('torch', 'torchvision')]
        other = [line for line in pins if line not in cuda]
        base = [uv, 'pip', 'install', '--python', str(path / 'bin/python'), '--no-deps']
        pypi_index = os.environ.get('REPRO_PYPI_INDEX', 'https://pypi.org/simple')
        cuda_index = os.environ.get('REPRO_CUDA_INDEX', 'https://download.pytorch.org/whl/cu128')
        for index in (pypi_index, cuda_index):
            parsed = urlsplit(index)
            if parsed.scheme != 'https' or parsed.username or parsed.password:
                raise ValueError('Package indexes require public HTTPS URLs without credentials')
        commands = [base + ['--default-index', pypi_index, *other, 'pip==24.3.1'],
                    base + ['--default-index', cuda_index, *cuda]]
        wheelhouse = os.environ.get('REPRO_TORCH_WHEELHOUSE')
        if wheelhouse:
            for filename, expected in CUDA_WHEELS.items():
                wheel_digest = hashlib.sha256()
                with (Path(wheelhouse) / filename).open('rb') as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        wheel_digest.update(block)
                if wheel_digest.hexdigest() != expected:
                    raise ValueError('Cached CUDA wheel differs from official SHA256: ' + filename)
            commands[-1] = base + ['--no-index', '--find-links', wheelhouse, *cuda]
    for command in commands:
        run_command(command, cwd=root, timeout=7200, env=env)
    run_command([uv, 'pip', 'check', '--python', path / 'bin/python'], cwd=root, timeout=120, env=env)
    write_marker(path, 'environment', name, ready=True, lock_sha256=digest, python_minor=version)


def model_files(files):
    seen = set()
    for item in files:
        path = PurePosixPath(item['path'])
        if (path.is_absolute() or '..' in path.parts or not path.parts
                or '\\' in str(path) or str(path) in seen
                or item['size'] < 0 or not re.fullmatch(r'[0-9a-f]{64}', item['sha256'])):
            raise ValueError('Invalid or duplicate model manifest file')
        seen.add(str(path))
    if not seen:
        raise ValueError('Model manifest file list is empty')
    return files


def verify_model(path, files):
    for item in model_files(files):
        file_path = Path(path) / item['path']
        if not file_path.is_file() or file_path.stat().st_size != item['size']:
            raise ValueError('Missing model file or size mismatch: ' + str(file_path))
        digest = hashlib.sha256()
        with file_path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != item['sha256']:
            raise ValueError('Model SHA256 mismatch: ' + str(file_path))


DOWNLOAD_CODE = '''import json, sys
from huggingface_hub import snapshot_download
config = json.load(sys.stdin)
snapshot_download(repo_id=config['repo_id'], revision=config['revision'],
                  local_dir=config['path'], allow_patterns=config['files'], max_workers=2)
'''


def ensure_model(root, record):
    path = resource_path(root, 'models', record)
    files = model_files(record['files'])
    if path.exists():
        try:
            verify_model(path, files)
            print('Model already verified:', record['name'], flush=True)
            return
        except ValueError:
            pass
    ownership(path, 'model', record['name'])
    python = Path(root) / 'envs/gemma/bin/python'
    if not python.is_file():
        raise ValueError('Prepare the Gemma environment before model downloads')
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(parent).free < sum(f['size'] for f in files) + 5 * 1024**3:
        raise ValueError('Insufficient free disk for model files plus 5 GiB reserve')
    if not path.exists():
        path.mkdir(exist_ok=False)
        write_marker(path, 'model', record['name'], revision=record['revision'])
    env = dict(os.environ, HF_HOME=str(Path(root) / 'outputs/cache/huggingface'),
               HF_HUB_DOWNLOAD_TIMEOUT='60', HF_HUB_DISABLE_PROGRESS_BARS='1')
    request = dict(repo_id=record['repo_id'], revision=record['revision'],
                   path=str(path), files=[f['path'] for f in files])
    run_command([python, '-B', '-c', DOWNLOAD_CODE], cwd=root, input_text=json.dumps(request),
                timeout=10800, env=env)
    verify_model(path, files)


def plan(root, all_resources=False):
    sources = manifest_records(root, 'third_party', all_resources)
    models = manifest_records(root, 'models', all_resources)
    return {'scope': 'all archived resources' if all_resources else 'current five-game Gemma experiment',
            'sources': [{'name': r['name'], 'commit': r['commit']} for r in sources],
            'models': [{'name': r['name'], 'repo_id': r['repo_id'], 'revision': r['revision'],
                        'bytes': sum(f['size'] for f in model_files(r['files']))} for r in models],
            'environments': {'gemma': 'Python 3.12, repro/locks/gemma.txt, CUDA 12.8 wheels',
                             'balrog-games': 'Python 3.10, repro/locks/balrog-games.txt'},
            'constraints': ['Existing unowned environments are never changed.',
                            'Current protocol requires 65000 MiB free GPU memory; bootstrap uses no GPU.',
                            '--all restores archived resources; only current two environments are bootstrapped.',
                            'Each network command is bounded; failed directories are preserved.']}


def verify(root, all_resources=False, skip_models=False):
    root = Path(root)
    receipt = {'kind': 'reproduction-resource-verification', 'schema_version': 1,
               'root': str(root.resolve()), 'sources': [], 'models': [],
               'model_verification': 'skipped' if skip_models else 'passed',
               'scope': 'all' if all_resources else 'balrog-gemma',
               'manifest_sha256': {category: hashlib.sha256((root / category / 'manifest.json').read_bytes()).hexdigest()
                                   for category in ('third_party', 'models')}}
    for record in manifest_records(root, 'third_party', all_resources):
        expected = source_patch(root, record['name'])
        patched = check_checkout(resource_path(root, 'third_party', record), record['commit'], expected)
        if expected and not patched:
            raise ValueError('Required project patch is not applied: ' + record['name'])
        receipt['sources'].append({'name': record['name'], 'commit': record['commit'],
                                   'patch_sha256': hashlib.sha256(expected).hexdigest() if expected else None})
        print('Source verified:', record['name'], file=sys.stderr, flush=True)
    if not skip_models:
        for record in manifest_records(root, 'models', all_resources):
            verify_model(resource_path(root, 'models', record), record['files'])
            receipt['models'].append({'name': record['name'], 'revision': record['revision'],
                                      'verified_files': len(record['files']),
                                      'verified_bytes': sum(f['size'] for f in record['files'])})
            print('Model verified:', record['name'], file=sys.stderr, flush=True)
    receipt['verified_at'] = datetime.now().astimezone().isoformat()
    return receipt


def write_report(path, receipt):
    # The caller chooses an existing archive directory. Never replace a prior
    # receipt or silently invent an unindexed experimental directory.
    with Path(path).open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')


def directory(path, description):
    path.mkdir(parents=True, exist_ok=True)
    readme = path / 'README.md'
    if not readme.exists():
        readme.write_text(description + '\n')
    parent_readme = path.parent / 'README.md'
    link = f'({path.name}/README.md)'
    if parent_readme.is_file() and link not in parent_readme.read_text():
        with parent_readme.open('a') as parent:
            parent.write(f'\n- [{path.name}/]{link}: reproduction setup archive and navigation.\n')
    return path


def recorded_operation(root, command, operation):
    """Archive setup outcomes, index them, and never replace an existing run."""
    global _OPERATION_LOG
    root = Path(root)
    stamp = datetime.now().astimezone()
    run_tag = stamp.strftime('%Y%m%d-%H%M%S') + '-reproduction-' + command + '-' + uuid.uuid4().hex[:8]
    launch_id = stamp.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    for name in ('outputs', 'outputs/experiments', 'outputs/experiments/smoke',
                 'outputs/experiments/smoke/reproduction-bootstrap', 'outputs/logs',
                 'outputs/logs/other', 'outputs/logs/other/smoke', 'outputs/tmp', 'outputs/tmp/smoke'):
        directory(root / name, 'Reproduction artifacts, grouped by purpose and run type. '
                  'Follow child README links; new runs use a unique dated directory.')
    out = directory(Path(root) / 'outputs/experiments/smoke/reproduction-bootstrap' / run_tag,
                    'Reproduction setup: run.json records the command; summary.json records its outcome. No subdirectories.')
    logs = directory(Path(root) / 'outputs/logs/other/smoke',
                     'CPU setup and other smoke logs; filenames include run and launch identifiers.')
    prefix = logs / f'{run_tag}.{launch_id}'
    log_path, status_path = Path(str(prefix) + '.launcher.log'), Path(str(prefix) + '.status')
    temporary = directory(root / 'outputs/tmp/smoke' / run_tag,
                          'Temporary build files for this bootstrap invocation; no permanent results.')
    run = dict(run_tag=run_tag, run_type='smoke', purpose='Restore pinned reproduction resources: ' + command,
               command=[sys.executable, *sys.argv],
               started_at=stamp.isoformat(), log=str(log_path.relative_to(root)),
               status=str(status_path.relative_to(root)),
               budget={'automatic_retries': 0, 'git_command_seconds': 300,
                       'environment_install_seconds': 7200, 'model_download_seconds': 10800, 'gpu_calls': 0})
    (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    print('Setup record:', out, flush=True)
    code, error = 1, None
    with log_path.open('x') as log:
        log.write(json.dumps(run) + '\n')
        old_tmp = os.environ.get('TMPDIR')
        os.environ['TMPDIR'] = str(temporary)
        _OPERATION_LOG = log
        try:
            operation()
            code = 0
        except (KeyboardInterrupt, SystemExit):
            code, error = 130, 'Interrupted'
        except Exception as exc:
            error = str(exc)
        finally:
            _OPERATION_LOG = None
            if old_tmp is None:
                os.environ.pop('TMPDIR', None)
            else:
                os.environ['TMPDIR'] = old_tmp
        finished = datetime.now().astimezone().isoformat()
        summary = dict(run_tag=run_tag, run_type='smoke', check_passed=code == 0,
                       exit_code=code, error=error, finished_at=finished, log=run['log'])
        log.write(json.dumps(summary) + '\n')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with status_path.open('x') as status:
        status.write(f'exit_code={code}\nfinished_at={finished}\n')
    index = root / 'outputs/README.md'
    content = index.read_text()
    entry = (f'\n- reproduction-bootstrap / `{run_tag}`: {command}, exit={code}; '
             f'[run]({out.relative_to(root / "outputs")}/run.json), '
             f'[summary]({out.relative_to(root / "outputs")}/summary.json), '
             f'[log]({log_path.relative_to(root / "outputs")}), '
             f'[status]({status_path.relative_to(root / "outputs")}).\n')
    heading = re.search(r'^## Smoke\s*$', content, flags=re.MULTILINE | re.IGNORECASE)
    if heading:
        content = content[:heading.end()] + '\n' + entry + content[heading.end():]
    else:
        content += '\n## Smoke\n' + entry
    for label in ('Formal', 'Debug'):
        if not re.search(r'^## ' + label + r'\s*$', content, flags=re.MULTILINE | re.IGNORECASE):
            content += f'\n## {label}\n\nNo bootstrap runs of this type.\n'
    index.write_text(content)
    if error:
        print(error, file=sys.stderr)
    print('Setup summary:', out / 'summary.json', flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    for name in ('plan', 'sources', 'models', 'verify'):
        child = sub.add_parser(name)
        child.add_argument('--all', action='store_true', dest='all_resources')
        if name == 'verify':
            child.add_argument('--skip-models', action='store_true')
            child.add_argument('--report', type=Path, help='Create an exclusive JSON receipt in an existing directory')
    child = sub.add_parser('environments')
    child.add_argument('--only', choices=('games', 'gemma', 'all'), default='all')
    child.add_argument('--python-games', default='python3.10')
    child.add_argument('--python-gemma', default='python3.12')
    child.add_argument('--uv', default='uv', help='uv executable; tested version: 0.13.5')
    args = parser.parse_args(argv)
    command = args.command or 'plan'
    if command == 'plan':
        print(json.dumps(plan(ROOT, getattr(args, 'all_resources', False)), indent=2))
        return 0
    if command == 'verify':
        receipt = verify(ROOT, args.all_resources, args.skip_models)
        if args.report:
            write_report(args.report, receipt)
        print(json.dumps(receipt, indent=2))
        return 0
    def operation():
        if command == 'sources':
            for record in manifest_records(ROOT, 'third_party', args.all_resources):
                print('Preparing source:', record['name'], flush=True)
                ensure_source(ROOT, record)
        elif command == 'models':
            for record in manifest_records(ROOT, 'models', args.all_resources):
                print('Preparing model:', record['name'], flush=True)
                ensure_model(ROOT, record)
        else:
            choices = [('balrog-games', args.python_games), ('gemma', args.python_gemma)]
            selected = [c for c in choices if args.only == 'all' or c[0] == ('balrog-games' if args.only == 'games' else 'gemma')]
            # Check all destinations first, avoiding a partial install when one
            # selected environment belongs to an active or unrelated workflow.
            for name, interpreter in selected:
                ownership(ROOT / 'envs' / name, 'environment', name)
            for name, interpreter in selected:
                print('Preparing environment:', name, flush=True)
                ensure_environment(ROOT, name, interpreter, args.uv)
    return recorded_operation(ROOT, command, operation)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
