#!/usr/bin/env python3
"""Download only the official pre-generated text games, preserving source bytes."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import traceback
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, append_once, archive, directory, digest, launch, now, prepare_launcher, write

URL = 'https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip'
SIZE = 36507267
DATA = ROOT / 'outputs/data/alfworld/tw-pddl-2.1.3'


def prepare():
    if DATA.exists():
        raise FileExistsError('Dataset already exists; inspect its manifest before reuse')
    out, run = archive('alfworld-text-data', purpose='data')
    tmp = directory(ROOT / 'outputs/tmp/smoke' / out.name,
        '# ALFWorld data preparation\n\nPartial archive and download sidecar belong to this run.')
    run.update(purpose='Prepare official ALFWorld 2.1.3 pre-generated text games; no visual detector or expert policy download',
        source_url=URL, release_asset_size=SIZE, dataset=str(DATA),
        budget={'gpu_count': 0, 'model_calls': 0, 'download_bytes': SIZE, 'max_extracted_bytes': 1024**3,
                'download_attempts': 2, 'wall_seconds': None, 'cpu_threads': 2},
        acceptance=['Official release asset has the declared size and valid ZIP CRCs',
                    'All extracted file SHA256 values are recorded', 'Train and evaluation split paths are kept separate'],
        code_sha256=digest(__file__), tmp=str(tmp))
    prepare_launcher(out, run, [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)])
    launch(out, run)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    summary = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'state': 'running', 'check_passed': False,
               'started_at': now(), 'logs': run['logs']}
    write(out / 'summary.json', summary)
    code = 1
    try:
        tmp = Path(run['tmp'])
        command = ['aria2c', '--all-proxy=http://127.0.0.1:7891', '--file-allocation=none', '--auto-file-renaming=false',
            '--allow-overwrite=false', '--continue=true', '--max-connection-per-server=8', '--split=8', '--min-split-size=1M',
            '--max-tries=2', '--retry-wait=5', '--connect-timeout=15', '--timeout=30', '--summary-interval=15',
            '--console-log-level=warn', '--download-result=full', '--dir=' + str(tmp), '--out=games.zip', run['source_url']]
        write(out / 'download-command.json', command)
        print(json.dumps({'started_at': now(), 'command': command}), flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
        zipped = tmp / 'games.zip'
        if zipped.stat().st_size != run['release_asset_size']:
            raise ValueError('Release asset size mismatch')
        archive_hash = digest(zipped)
        with zipfile.ZipFile(zipped) as z:
            if sum(i.file_size for i in z.infolist()) > run['budget']['max_extracted_bytes']:
                raise ValueError('Archive exceeds the extraction budget')
            for entry in z.infolist():
                p = PurePosixPath(entry.filename)
                if p.is_absolute() or '..' in p.parts or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Unsafe ZIP path')
            bad = z.testzip()
            if bad:
                raise ValueError('ZIP CRC failed: ' + bad)
            directory(ROOT / 'outputs/data', '# Reusable datasets\n\n[ALFWorld](alfworld/README.md): versioned text game releases. Raw source files are preserved.')
            directory(DATA.parent, '# ALFWorld datasets\n\n[tw-pddl-2.1.3](tw-pddl-2.1.3/README.md): official pre-generated PDDL text games. New versions use separate directories.')
            DATA.mkdir()
            z.extractall(DATA)
        files = {str(p.relative_to(DATA)): {'sha256': digest(p), 'bytes': p.stat().st_size}
                 for p in sorted(DATA.rglob('*')) if p.is_file()}
        games = [p for p in files if p.endswith('.tw-pddl')]
        if not games:
            raise ValueError('No pre-generated text games in archive')
        cache = directory(ROOT / 'outputs/cache/alfworld/archives',
            '# ALFWorld official archives\n\nImmutable ZIP files are named by SHA256; provenance is in the corresponding dataset manifest.')
        stored = cache / (archive_hash + '.zip')
        if stored.exists():
            if digest(stored) != archive_hash:
                raise ValueError('Existing cache hash mismatch')
        else:
            shutil.move(zipped, stored)
        manifest = {'source_url': run['source_url'], 'source_release': '0.4.2', 'data_version': 'tw-pddl-2.1.3',
            'archive_sha256': archive_hash, 'archive_bytes': SIZE, 'archive': str(stored),
            'integrity_scope': 'Official HTTPS release, declared byte size, ZIP CRC and locally recorded SHA256; upstream release does not publish SHA256',
            'created_at': now(), 'preparation_run': str(out), 'files': files, 'games': games}
        write(DATA / 'manifest.json', manifest, exclusive=True)
        children = sorted(p for p in DATA.iterdir() if p.is_dir())
        (DATA / 'README.md').write_text('# ALFWorld text games 2.1.3\n\nOfficial release source bytes are read-only inputs. '
            '[Manifest](manifest.json) records source, archive identity and every file hash. No demonstrations or expert policies are sent to the model.\n\n'
            + '\n'.join('- [' + p.name + '](' + p.name + '/): original release directory, containing its train/evaluation splits.' for p in children) + '\n')
        append_once(ROOT / 'outputs/README.md', '- [Reusable ALFWorld text data](data/alfworld/README.md): official versioned games and file hashes.')
        append_once(ROOT / 'outputs/cache/alfworld/README.md', '- [archives](archives/README.md): immutable official game ZIPs.')
        summary.update(check_passed=True, state='completed', game_count=len(games), file_count=len(files),
            extracted_bytes=sum(v['bytes'] for v in files.values()), dataset=str(DATA), manifest=str(DATA / 'manifest.json'), archive_sha256=archive_hash)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        summary.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    summary.update(exit_code=code, finished_at=now())
    write(out / 'summary.json', summary)
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'execute'])
    p.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare()
    else:
        raise SystemExit(execute(a.run_dir))
