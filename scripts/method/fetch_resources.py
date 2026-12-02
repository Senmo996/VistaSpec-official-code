"""Download the extra models and offline agent data for the extended formal experiments.

prepare [--run-type debug]   archive a run and start the downloads in tmux
execute --run-dir DIR        download, verify and register everything (called by the launcher)

The proxy limits hub downloads to about 0.3 MB/s, so files are fetched with parallel direct connections:
Qwen3-VL-8B from ModelScope, the EAGLE-3 drafters and GUI-Odyssey files from the hf-mirror endpoint.
Every file is verified against the pinned Hugging Face revision (SHA-256 for LFS files, git blob SHA-1
otherwise); a file whose ModelScope copy does not match is fetched again from the mirror. Models are
registered in models/manifest.json; GUI-Odyssey annotations and splits go to
outputs/data/gui-odyssey/<revision>/raw/ (screenshots are fetched later, per selected episode).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

HF_API, MIRROR = 'https://huggingface.co/api', 'https://hf-mirror.com'
MODELS = [
    dict(name='Qwen3-VL-8B-Instruct', repo_id='Qwen/Qwen3-VL-8B-Instruct', revision='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
         role='target', modelscope='Qwen/Qwen3-VL-8B-Instruct'),
    dict(name='EAGLE3-Qwen3-VL-8B-AQ-MedAI', repo_id='AQ-MedAI/Qwen3-VL-8B-Instruct-eagle3', revision='29ffa460d80e1d88a015902ae0333ff87ffe3184',
         role='draft'),
    dict(name='EAGLE3-Qwen3-VL-8B-taobao-mnn', repo_id='taobao-mnn/Qwen3-VL-8B-Instruct-Eagle3', revision='6aa70d2eb79a30eb267b612ab19bf7945b631732',
         role='draft'),
]
# Added 2026-11-09 for the Qwen2.5-VL drafter comparison; fetched with --only (no GUI-Odyssey data).
EXTRA_MODELS = [
    dict(name='EAGLE3-Qwen2.5-VL-7B-Cloudriver', repo_id='Cloudriver/EAGLE3-Qwen2.5-VL-7B-Instruct',
         revision='b65f7a353e3c9e524bb5a0803ac087256a21b9bf', role='draft'),
]
GUI_ODYSSEY = dict(repo_id='OpenGVLab/GUI-Odyssey', files=['all_anno.json', 'README.md', 'splits/app_split.json', 'splits/device_split.json',
                                                         'splits/random_split.json', 'splits/task_split.json'])
DIRECT = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy')}


def api_json(url):
    """Small metadata calls go through the proxy (reliable, tiny payloads)."""
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def listing(repo_id, revision, kind='models', folders=None):
    """Pinned file metadata; `folders` limits the (non-recursive) listing for very large repositories."""
    if folders is None:
        files = api_json(f'{HF_API}/{kind}/{repo_id}/tree/{revision}?recursive=true')
    else:
        files = [f for d in folders for f in api_json(f'{HF_API}/{kind}/{repo_id}/tree/{revision}/{d}'.rstrip('/'))]
    return {f['path']: dict(size=f['size'], sha256=(f.get('lfs') or {}).get('oid'), git_oid=f['oid']) for f in files if f['type'] == 'file'}


def verify(path, expected):
    data_sha256, blob = hashlib.sha256(), hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            data_sha256.update(chunk)
            blob.update(chunk)
    ok = path.stat().st_size == expected['size'] and (
        data_sha256.hexdigest() == expected['sha256'] if expected['sha256'] else blob.hexdigest() == expected['git_oid'])
    return ok, data_sha256.hexdigest()


def curl(url, dest):
    """Hugging Face itself is reachable only through the proxy; mirrors and ModelScope are faster directly."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ) if url.startswith('https://huggingface.co/') else DIRECT
    subprocess.run(['curl', '-sS', '-L', '--fail', '--retry', '8', '--retry-delay', '5', '-C', '-', '-o', str(dest), url],
                   env=env, check=True)


def curl_ranges(url, dest, size, parts=32):
    """Large mirror files redirect to a slow per-connection store; fetch byte ranges in parallel and join them."""
    bounds = [(i * size // parts, (i + 1) * size // parts - 1) for i in range(parts)]
    pieces = [dest.with_name(f'{dest.name}.part{i:02d}') for i in range(parts)]

    def get(i):
        """Resume the part from its current size; abort stalled connections (<10 kB/s for 60 s) and retry."""
        a, b = bounds[i]
        need = b - a + 1
        for _ in range(40):
            have = pieces[i].stat().st_size if pieces[i].exists() else 0
            if have == need:
                return
            if have > need:
                pieces[i].unlink()
                continue
            with open(pieces[i], 'ab') as f:
                subprocess.run(['curl', '-sS', '-L', '--fail', '--speed-limit', '10000', '--speed-time', '60',
                                '--connect-timeout', '30', '-r', f'{a + have}-{b}', url], env=DIRECT, stdout=f)
        raise subprocess.CalledProcessError(1, 'curl range ' + str(i))

    dest.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=parts) as pool:
        list(pool.map(get, range(parts)))
    with open(dest, 'wb') as out:
        for p in pieces:
            out.write(p.read_bytes())
    for p in pieces:
        p.unlink()


def fetch_file(urls, dest, expected):
    if dest.exists() and dest.stat().st_size == expected['size']:
        ok, sha = verify(dest, expected)
        if ok:  # already fetched by an earlier launch
            return dict(size=expected['size'], sha256=sha, source='local')
    for url in urls:
        for attempt in range(4):  # the mirror occasionally fails under parallel load; back off and retry
            if attempt:
                time.sleep(15 * attempt)
            if dest.exists():
                dest.unlink()
            try:
                if expected['size'] > (100 << 20) and 'hf-mirror' in url:
                    curl_ranges(url, dest, expected['size'])
                else:
                    curl(url, dest)
            except subprocess.CalledProcessError:
                continue
            ok, sha = verify(dest, expected)
            if ok:
                return dict(size=expected['size'], sha256=sha, source=url.split('/')[2])
            dest.unlink()
    raise ValueError(f'No source matched the pinned file {dest}')


def fetch_hub_weight(url, dest, expected, parallel, chunk_bytes=8 << 20):
    """Keep a prior contiguous prefix and resume each missing byte range independently."""
    size = expected['size']
    dest.parent.mkdir(parents=True, exist_ok=True)
    prefix = dest.stat().st_size if dest.exists() else 0
    if prefix > size:
        raise ValueError(f'Invalid partial weight size: {dest}')
    chunks = []
    for start in range(prefix, size, chunk_bytes):
        end = min(start + chunk_bytes, size)
        chunks.append((start, end, dest.with_name(f'{dest.name}.{start}-{end}.range')))

    def transfer(chunk):
        start, end, piece = chunk
        for attempt in range(4):
            offset = start + (piece.stat().st_size if piece.exists() else 0)
            if offset == end:
                return
            if offset > end:
                raise ValueError(f'Oversized range: {piece}')
            req = urllib.request.Request(url, headers={'Range': f'bytes={offset}-{end-1}', 'Accept-Encoding': 'identity'})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    if resp.status != 206 or resp.headers.get('Content-Range') != f'bytes {offset}-{end-1}/{size}':
                        raise ValueError(f'Incorrect Content-Range for {piece.name}')
                    with piece.open('ab') as f:
                        shutil.copyfileobj(resp, f, length=128 << 10)
                if piece.stat().st_size == end - start:
                    print(now(), 'range_complete', dest.parent.name, start, end, flush=True)
                    return
                raise IOError(f'Short response for {piece.name}')
            except (OSError, http.client.IncompleteRead) as exc:
                print(now(), 'range_retry', dest.parent.name, offset, type(exc).__name__, flush=True)
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    print(now(), 'resuming_weight', dest.parent.name, 'verified_after_assembly', 'prefix_bytes', prefix,
          'total_bytes', size, 'connections', parallel, flush=True)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(transfer, chunks))
    if chunks:
        assembled = dest.with_name(dest.name + '.assembled')
        with assembled.open('wb') as out_file:
            for p in ([dest] if prefix else []) + [c[2] for c in chunks]:
                with p.open('rb') as inp:
                    shutil.copyfileobj(inp, out_file, length=1 << 20)
    else:
        assembled = dest
    valid, checksum = verify(assembled, expected)
    if not valid:
        raise ValueError(f'Assembled weight differs from the pinned revision: {dest}')
    if chunks:
        os.replace(assembled, dest)
        for _, _, piece in chunks:
            piece.unlink()
    return dict(size=size, sha256=checksum, source='huggingface.co')


def fetch(out, run):
    records = []
    for m in run['models']:
        expected = listing(m['repo_id'], m['revision'])
        local = ROOT / 'models' / m['name']

        def one(path):
            if m.get('hub_download'):
                url = f'https://huggingface.co/{m["repo_id"]}/resolve/{m["revision"]}/{path}'
                staging = Path(run['tmp_dir']) / m['name'] / path
                dest = local / path
                if dest.is_file():
                    ok, checksum = verify(dest, expected[path])
                    if not ok:
                        raise ValueError(f'Existing model file differs from pinned revision: {dest}')
                    return path, dict(size=expected[path]['size'], sha256=checksum, source='local')
                if expected[path]['size'] > (100 << 20):
                    info = fetch_hub_weight(url, staging, expected[path], run['parallel'])
                else:
                    info = fetch_file([url], staging, expected[path])
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging, dest)
                return path, info
            urls = [f'{MIRROR}/{m["repo_id"]}/resolve/{m["revision"]}/{path}']
            if m.get('modelscope'):
                urls.insert(0, f'https://www.modelscope.cn/models/{m["modelscope"]}/resolve/master/{path}')
            return path, fetch_file(urls, local / path, expected[path])

        with ThreadPoolExecutor(max_workers=run['parallel']) as pool:
            files = [dict(path=p, **info) for p, info in pool.map(one, sorted(expected))]
        records.append(dict({k: v for k, v in m.items() if k != 'modelscope'}, local_path=str(local.relative_to(ROOT)),
                            status='verified', files=files, downloaded_at=now()))
        write(out / 'results' / 'live.json', dict(at=now(), done=m['name']))
    if run.get('receipt_only'):
        # Active Gemma jobs pin the entire shared manifest. Keep a separate verified inventory.
        write(out / 'results' / 'models.json', records, exclusive=True)
        return dict(models=records, receipt='results/models.json')
    manifest_path = ROOT / 'models' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    known = {m['name'] for m in manifest['models']}
    manifest['models'] += [r for r in records if r['name'] not in known]
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    if not run.get('gui_odyssey'):
        return dict(models=[dict(name=r['name'], files=len(r['files']), bytes=sum(f['size'] for f in r['files']),
                                 sources=sorted({f['source'] for f in r['files']})) for r in records])
    revision = api_json(f'{HF_API}/datasets/{GUI_ODYSSEY["repo_id"]}')['sha']
    expected = listing(GUI_ODYSSEY['repo_id'], revision, 'datasets', folders=['', 'splits'])
    base = ROOT / 'outputs' / 'data' / 'gui-odyssey' / revision[:12]
    data_files = [dict(path=p, **fetch_file([f'{MIRROR}/datasets/{GUI_ODYSSEY["repo_id"]}/resolve/{revision}/{p}'], base / 'raw' / p, expected[p]))
                  for p in GUI_ODYSSEY['files']]
    write(base / 'provenance.json', dict(repo_id=GUI_ODYSSEY['repo_id'], revision=revision, license='cc-by-4.0', files=data_files,
          downloaded_at=now(), screenshots='fetched later per selected episode'))
    (base / 'README.md').write_text('# GUI-Odyssey ' + revision[:12] + '\n\nOffline cross-app mobile GUI navigation episodes '
        '(OpenGVLab/GUI-Odyssey, CC-BY-4.0). [raw/](raw/README.md) holds unmodified upstream files at the pinned revision; '
        '[provenance.json](provenance.json) lists them with SHA-256. derived/ holds frozen requests built from them.\n')
    (base / 'raw' / 'README.md').write_text('# raw\n\nUnmodified upstream files (annotations, splits and, later, the screenshots of '
                                             'selected episodes under screenshots/); read-only.\n')
    return dict(models=[dict(name=r['name'], files=len(r['files']), bytes=sum(f['size'] for f in r['files']),
                             sources=sorted({f['source'] for f in r['files']})) for r in records],
                gui_odyssey=dict(revision=revision, dir=str(base.relative_to(ROOT)), files=len(data_files)))


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        result = fetch(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, **result))
    print(json.dumps(result, indent=1))
    return code


def prepare(run_type, only=(), qwen35=False):
    models = [m for m in MODELS + EXTRA_MODELS if m['name'] in only] if only else MODELS
    if only and len(models) != len(set(only)):
        raise ValueError('Unknown model name in --only')
    if qwen35:
        if only:
            raise ValueError('--qwen35 and --only select alternative sets of models')
        matrix = json.loads((ROOT / 'configs/qwen35-9b-main.json').read_text())
        models = [dict(name=Path(matrix['methods'][method]).name, role='draft', hub_download=True,
                       **spec) for method, spec in matrix['draft_downloads'].items()]
        only = [m['name'] for m in models]
    out, run = archive(run_type, 'fetch-models' if only else 'fetch-models-and-gui-data', 'data')
    directory(out / 'results', '# results\n\nlive.json tracks the download; files live in models/ and outputs/data/gui-odyssey/.')
    run.update(purpose=('Download ' + ', '.join(m['name'] for m in models) + ' (hf-mirror), each file verified against the pinned Hugging Face revision.') if only else
               'Download Qwen3-VL-8B-Instruct (ModelScope), two community EAGLE-3 drafters and the GUI-Odyssey annotations '
               '(hf-mirror) over parallel direct connections, each file verified against the pinned Hugging Face revision.',
               models=models, gui_odyssey=None if only else GUI_ODYSSEY, parallel=6, budget=dict(gpu_count=0, download_gb='about 20', wall_clock_limit=None),
               source_hashes={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))})
    if qwen35:
        run.update(purpose='Fetch the two pinned Qwen3.5-9B baseline drafts from Hugging Face and verify every file.',
                   receipt_only=True, budget=dict(gpu_count=0, download_gb=3.1, wall_clock_limit=None))
    seal(out, run, ['env', 'HF_HUB_OFFLINE=0', str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug', 'smoke'], default='debug')
    parser.add_argument('--only', action='append', default=[], help='fetch only these model names (no GUI-Odyssey data)')
    parser.add_argument('--qwen35', action='store_true', help='fetch the missing drafts for the FP32 Qwen3.5-9B main table')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.only, args.qwen35) if args.action == 'prepare' else execute(args.run_dir))
