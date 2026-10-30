#!/usr/bin/env python3
"""Restore manifest-pinned public model files concurrently, then verify hashes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import bootstrap_reproduction as bootstrap
MIRROR = 'huggingface'
RESUME_FROM = None
MIRROR_FILES = {}


def direct_environment():
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    return dict(env, no_proxy='*', NO_PROXY='*')


def prepare_mirror(record):
    url = f"https://modelscope.cn/api/v1/models/{record['repo_id']}/repo/files?Revision=master&Recursive=true"
    data = json.loads(bootstrap.run_command(['curl', '--fail', '--silent', '--show-error',
        '--location', '--connect-timeout', '8', '--max-time', '30', url], env=direct_environment(), timeout=35))
    files = {item['Path']: item for item in data['Data']['Files'] if item['Type'] == 'blob'}
    (Path(os.environ['TMPDIR']) / (record['name'] + '.modelscope.json')).write_text(json.dumps(data, indent=2) + '\n')
    MIRROR_FILES[record['name']] = files


def adopt_partial(temporary, record, item):
    if RESUME_FROM is None:
        return
    source = RESUME_FROM / record['name'] / item['path']
    control = source.with_name(source.name + '.aria2')
    if not source.exists():
        return
    if source.is_symlink() or control.is_symlink() or not control.is_file():
        raise ValueError('Resume requires a stopped regular aria2 file and control file')
    for old, new in ((source, temporary), (control, temporary.with_name(temporary.name + '.aria2'))):
        if new.exists() or new.is_symlink():
            raise FileExistsError(new)
        old.rename(new)
        old.symlink_to(os.path.relpath(new, old.parent))
    (temporary.parent / (temporary.name + '.resume.json')).write_text(json.dumps({
        'source': str(source), 'destination': str(temporary), 'sha256': item['sha256'],
        'note': 'Existing aria2 ranges retained; old paths remain symlinks; complete file must pass original SHA256.'}, indent=2) + '\n')


def fetch(record, item):
    model = bootstrap.resource_path(ROOT, 'models', record)
    destination = model / item['path']
    if destination.is_file() and destination.stat().st_size == item['size']:
        bootstrap.verify_model(model, [item])
        return item['path']
    temporary = Path(os.environ['TMPDIR']) / record['name'] / item['path']
    temporary.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{record['repo_id']}/resolve/{record['revision']}/{item['path']}"
    env = None
    if MIRROR == 'modelscope':
        entry = MIRROR_FILES[record['name']].get(item['path'])
        if entry is None or entry['Size'] != item['size'] or entry.get('Sha256') != item['sha256']:
            raise ValueError('ModelScope file differs from pinned manifest: ' + str(destination))
        url = f"https://modelscope.cn/models/{record['repo_id']}/resolve/{entry['Revision']}/{quote(item['path'])}"
        env = direct_environment()
    adopt_partial(temporary, record, item)
    if item['size'] > 1024 * 1024:
        command = ['aria2c', '--split=16', '--max-connection-per-server=16',
                   '--min-split-size=1M', '--max-tries=1', '--connect-timeout=30',
                   '--timeout=60', '--file-allocation=none', '--auto-file-renaming=false',
                   '--allow-overwrite=false', '--continue=true', '--console-log-level=warn',
                   '--summary-interval=60', '--download-result=hide',
                   '--dir', temporary.parent, '--out', temporary.name, url]
    else:
        command = ['curl', '--fail', '--location', '--silent', '--show-error',
                   '--connect-timeout', '30', '--max-time', '120', '--output', temporary, url]
    bootstrap.run_command(command, timeout=7200, env=env)
    if temporary.stat().st_size != item['size']:
        raise ValueError('Downloaded size differs from manifest: ' + str(destination))
    digest = hashlib.sha256()
    with temporary.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != item['sha256']:
        raise ValueError('Downloaded SHA256 differs from manifest: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Preserve any pre-existing unexpected file for diagnosis.
    if destination.exists():
        raise FileExistsError(destination)
    temporary.rename(destination)
    print('Verified:', record['name'], item['path'], item['size'], flush=True)
    return item['path']


def operation():
    jobs = []
    for record in bootstrap.manifest_records(ROOT, 'models'):
        path = bootstrap.resource_path(ROOT, 'models', record)
        bootstrap.ownership(path, 'model', record['name'])
        if not path.exists():
            path.mkdir()
            bootstrap.write_marker(path, 'model', record['name'], revision=record['revision'])
        if MIRROR == 'modelscope':
            prepare_mirror(record)
        jobs.extend((record, item) for item in bootstrap.model_files(record['files']))
    # Start the largest files first so short metadata transfers fill the tail.
    jobs.sort(key=lambda pair: pair[1]['size'], reverse=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch, *pair) for pair in jobs]
        for future in as_completed(futures):
            future.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mirror', choices=('huggingface', 'modelscope'), default='huggingface')
    parser.add_argument('--resume-from', type=Path, help='Stopped bootstrap run temporary directory containing aria2 controls')
    args = parser.parse_args()
    MIRROR = args.mirror
    if args.resume_from:
        RESUME_FROM = args.resume_from.resolve()
        if RESUME_FROM.parent != ROOT / 'outputs/tmp/smoke':
            parser.error('Resume source must be an existing project smoke temporary directory')
        previous = ROOT / 'outputs/experiments/smoke/reproduction-bootstrap' / RESUME_FROM.name / 'summary.json'
        if not previous.is_file() or json.loads(previous.read_text()).get('exit_code') is None:
            parser.error('The source download must have stopped and saved its exit status')
    raise SystemExit(bootstrap.recorded_operation(ROOT, 'parallel-model-download', operation))
