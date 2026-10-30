#!/usr/bin/env python3
"""Restore only the pinned Qwen/ViSpec/HiViS resources, without modifying Gemma."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.reproduction import bootstrap_reproduction as bootstrap

NAMES = ('Qwen2.5-VL-7B-Instruct', 'ViSpec-Qwen2.5-VL-7B-Instruct', 'HiViS-Qwen2.5-VL-7B-Instruct')
SCRIPT = Path(__file__).resolve()


def direct_env():
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    env.update(no_proxy='*', NO_PROXY='*')
    return env


def mirror_files(record, out):
    url = f"https://modelscope.cn/api/v1/models/{record['repo_id']}/repo/files?Revision=master&Recursive=true"
    try:
        data = json.loads(bootstrap.run_command(['curl', '--fail', '--silent', '--show-error', '--location',
            '--connect-timeout', '8', '--max-time', '30', url], env=direct_env(), timeout=35))
        write(out / 'results' / (record['name'] + '.mirror.json'), data, exclusive=True)
        return {x['Path']: x for x in data['Data']['Files'] if x['Type'] == 'blob'}
    except (RuntimeError, ValueError, KeyError):
        print('No verified mirror metadata:', record['name'], flush=True)
        return {}


def fetch(record, item, mirrors, tmp):
    dest = ROOT / 'models' / record['name'] / item['path']
    if dest.exists():
        bootstrap.verify_model(dest.parent, [{**item, 'path': dest.name}])
        return {'model': record['name'], 'file': item['path'], 'state': 'reused', 'bytes': item['size']}
    part = tmp / record['name'] / item['path']
    part.parent.mkdir(parents=True, exist_ok=True)
    entry = mirrors.get(item['path'], {})
    routes = []
    if entry.get('Size') == item['size'] and entry.get('Sha256') == item['sha256']:
        routes.append(('modelscope', f"https://modelscope.cn/models/{record['repo_id']}/resolve/{entry['Revision']}/{quote(item['path'])}", direct_env()))
    routes.append(('huggingface', f"https://huggingface.co/{record['repo_id']}/resolve/{record['revision']}/{quote(item['path'])}", None))
    for route, url, env in routes:
        try:
            if item['size'] > 1 << 20:
                command = ['aria2c', '--split=16', '--max-connection-per-server=16', '--min-split-size=1M',
                    '--max-tries=1', '--connect-timeout=20', '--timeout=60', '--file-allocation=none',
                    '--auto-file-renaming=false', '--allow-overwrite=false', '--continue=true',
                    '--console-log-level=warn', '--summary-interval=60', '--download-result=hide',
                    '--checksum=sha-256=' + item['sha256'], '--dir', part.parent, '--out', part.name, url]
            else:
                command = ['curl', '--fail', '--location', '--silent', '--show-error', '--connect-timeout', '15',
                    '--max-time', '120', '--output', part, url]
            bootstrap.run_command(command, timeout=21600 if item['size'] > 1 << 20 else 130, env=env)
            if part.stat().st_size != item['size'] or digest(part) != item['sha256']:
                raise ValueError('Downloaded file does not match the pinned model manifest')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists(): raise FileExistsError(dest)
            part.rename(dest)
            print('Verified', record['name'], item['path'], item['size'], route, flush=True)
            return {'model': record['name'], 'file': item['path'], 'state': 'verified', 'bytes': item['size'], 'route': route}
        except RuntimeError:
            if route == routes[-1][0]: raise
            print('Route failed; attempting the pinned upstream source:', record['name'], item['path'], flush=True)


def models(out, run):
    records = run['models'];mirrors = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(mirror_files, r, out): r for r in records}
        for f in as_completed(futures):mirrors[futures[f]['name']] = f.result()
    receipts = []
    # Install upstream READMEs before beginning the large transfers.
    for record in records:
        path = ROOT / 'models' / record['name']
        if path.exists() and not (path / '.stage2-ownership.json').exists():
            raise ValueError('Refusing to modify an unowned model directory: ' + str(path))
        readme = next(x for x in record['files'] if x['path'] == 'README.md')
        receipts.append(fetch(record, readme, mirrors[record['name']], Path(run['tmp_dir'])))
        if not (path / '.stage2-ownership.json').exists():
            write(path / '.stage2-ownership.json', {'owner': 'multimodal-stage2', 'revision': record['revision'], 'run': str(out)}, exclusive=True)
    jobs = sorted([(r, f) for r in records for f in r['files'] if f['path'] != 'README.md'],
                  key=lambda pair: pair[1]['size'], reverse=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, r, f, mirrors[r['name']], Path(run['tmp_dir'])) for r, f in jobs]
        for f in as_completed(futures):
            receipts.append(f.result());write(out / 'results/download-progress.json', {'files': receipts, 'updated_at': now()})
    for r in records:bootstrap.verify_model(ROOT / 'models' / r['name'], r['files'])
    write(out / 'results/models.json', {'state': 'verified', 'files': receipts, 'finished_at': now()}, exclusive=True)


def sources(out, run):
    for record in run['repositories']:
        bootstrap.ensure_source(ROOT, record)
        print('Source ready:', record['name'], flush=True)
    write(out / 'results/sources.json', {'state': 'verified', 'repositories': run['repositories'], 'finished_at': now()}, exclusive=True)


def environments(out, run):
    uv = ROOT / 'envs/repro-tools/bin/uv'
    python = ROOT / 'envs/python/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10'
    env = direct_env()
    env.update(UV_CACHE_DIR=str(ROOT / 'outputs/cache/reproduction-uv'), UV_NO_PROGRESS='1', UV_HTTP_TIMEOUT='60',
               UV_HTTP_RETRIES='1', UV_PYTHON_DOWNLOADS='never', PIP_DISABLE_PIP_VERSION_CHECK='1')
    common = ['torch==2.7.1', 'torchvision==0.22.1', 'qwen-vl-utils==0.0.11', 'shortuuid==1.0.13',
              'numpy==1.26.4', 'Pillow==11.3.0', 'huggingface-hub==0.35.3', 'einops==0.8.1']
    records = []
    for name, packages in [('qwen-vispec', ['transformers==4.51.3','accelerate==1.6.0','safetensors==0.5.3']),
                           ('qwen-hivis', ['transformers==4.54.0','accelerate==1.9.0','safetensors==0.7.0'])]:
        path = ROOT / 'envs' / name
        if path.exists() and not (path / '.stage2-ownership.json').exists():
            raise ValueError('Refusing to modify an unowned environment: ' + str(path))
        if not path.exists():
            directory(path, '# ' + name + '\n\nIsolated Python 3.10 environment for stage-two Qwen inference. bin/ and lib/ are managed by uv; pinned packages are recorded in the setup run.')
            write(path / '.stage2-ownership.json', {'owner': 'multimodal-stage2', 'run': str(out)}, exclusive=True)
        bootstrap.run_command([uv,'venv','--allow-existing','--python',python,'--no-python-downloads',path],env=env,timeout=180)
        bootstrap.run_command([uv,'pip','install','--python',path/'bin/python','--index-url','https://pypi.org/simple',
                               *common,*packages],env=env,timeout=14400)
        check = bootstrap.run_command([path/'bin/python','-B','-c',
            'import json,torch,torchvision,transformers,accelerate;print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,torchvision=torchvision.__version__,transformers=transformers.__version__,accelerate=accelerate.__version__)))'],env=env,timeout=180)
        record = {'name': name, 'versions': json.loads(check), 'packages': bootstrap.run_command([uv,'pip','freeze','--python',path/'bin/python'],env=env,timeout=60).splitlines()}
        records.append(record);write(out / 'results/environments.json', {'state': 'installing', 'environments': records})
        print('Environment ready:', name, record['versions'], flush=True)
    write(out / 'results/environments.json', {'state': 'verified', 'environments': records, 'finished_at': now()})


def execute(out):
    run = json.loads((out / 'run.json').read_text());code,error = 1,None
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:raise ValueError('Frozen setup source changed: ' + path)
        with (out / 'results/operations.jsonl').open('x',buffering=1) as log:
            bootstrap._OPERATION_LOG = log
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = {pool.submit(fn,out,run):fn.__name__ for fn in (models,sources,environments)}
                failures=[]
                for future in as_completed(futures):
                    try:future.result()
                    except Exception as exc:failures.append({'phase':futures[future],'type':type(exc).__name__,'message':str(exc)})
                    write(out / 'live.json', {'phase_finished':futures[future],'failures':failures,'updated_at':now()})
                if failures:raise RuntimeError(json.dumps(failures))
        code=0
    except BaseException as exc:
        traceback.print_exc();error={'type':type(exc).__name__,'message':str(exc)}
    finally:
        bootstrap._OPERATION_LOG=None
        write(out / 'summary.json', {'run_tag':out.name,'run_type':'smoke','state':'completed' if code==0 else 'failed',
            'check_passed':code==0,'exit_code':code,'error':error,'finished_at':now(),'logs':run['logs'],
            'model_calls':0,'gpu_calls':0,'results':'results','note':'Resource readiness only; model capacity and Agent protocols require separate checks.'})
    return code


def prepare():
    records=json.loads((ROOT/'models/manifest.json').read_text())['models']
    records=[r for r in records if r['name'] in NAMES];assert len(records)==3
    repositories=[r for r in json.loads((ROOT/'third_party/manifest.json').read_text())['repositories'] if r['name'] in ('ViSpec','HiViS')]
    out,run=archive('smoke','qwen-vispec-hivis-resources',purpose='other')
    directory(out/'results','# Resource receipts\n\nModelScope metadata, per-file hashes/route receipts, source pins, environment packages and operations.jsonl; no inference results.')
    run.update(purpose='Restore Qwen2.5-VL-7B-Instruct, pinned ViSpec/HiViS drafts, patched sources and isolated environments for the authorized second experiment',
        models=records,repositories=repositories,budget={'model_bytes':sum(f['size'] for r in records for f in r['files']),
        'max_new_disk_gib':120,'model_files_parallel':8,'max_routes_per_file':2,'gpu_calls':0,'model_calls':0},
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [SCRIPT,ROOT/'scripts/multimodal_transfer/stage2_runs.py',ROOT/'scripts/reproduction/bootstrap_reproduction.py',ROOT/'models/manifest.json',ROOT/'third_party/manifest.json',ROOT/'repro/patches/ViSpec.patch',ROOT/'repro/patches/HiViS.patch']})
    seal(out,run,[sys.executable,'-B','-u',SCRIPT,'execute','--run-dir',out]);append_once(out/'README.md','[Results](results/README.md) stores per-file and environment evidence. Existing Gemma resources and archived manifests are unchanged.')
    launch(out,run);print(json.dumps({'run_dir':str(out),'tmux_session':run['tmux_session'],'logs':run['logs']}),flush=True)
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path);args=p.parse_args()
    raise SystemExit(prepare() if args.action=='prepare' else execute(args.run_dir.resolve()))
