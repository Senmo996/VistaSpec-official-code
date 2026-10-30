#!/usr/bin/env python3
"""Archive the paired FP32 native/AR/HiViS/HiViS+ViSkip correctness matrix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.check_msd_backend import reuse_resource_identity, file_identity, wait_resource
from sdbench.client import StreamWorkerClient
from sdbench.multimodal_stage2 import parse_visible_answer
from sdbench.runner import compare_matrix
from scripts.multimodal_transfer.check_stage2_agent import compare

OLD_MATRIX = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-141435-msd-viskip-paired-gpu-matrix-178225'
METHODS = ('ar', 'hivis', 'hivis_vskip')


def source_hashes():
    paths = [*(ROOT / 'sdbench').rglob('*.py'), Path(__file__),
             ROOT / 'repro/patches/HiViS.patch', ROOT / 'repro/patches/MMSpec.patch']
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def verify_sources(run):
    for path, sha in run['source_hashes'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Frozen source changed: ' + path)
    for name, pin in [('HiViS', '6db36b241eaf733ec313cbc9b86206c0f20762c9'),
                      ('MMSpec', '290486861eabd746075ca776adb66175636c1fc0')]:
        repo = ROOT / 'third_party' / name
        head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        patch = subprocess.check_output(['git', '-C', str(repo), 'diff', '--binary', 'HEAD'])
        if head != pin or patch != (ROOT / 'repro/patches' / (name + '.patch')).read_bytes():
            raise ValueError('Upstream differs from pinned source/patch: ' + name)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, records, exits, checks = 1, None, {}, {}, None
    try:
        for path in run['prerequisites']:
            wait_resource(Path(path), out)
        verify_sources(run)
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen input changed: ' + path)
        reuse = run['reuse_resource_check']
        if digest(reuse['receipt']) != reuse['receipt_sha256']:
            raise ValueError('Target resource receipt changed')
        for path, identity in reuse['files'].items():
            if file_identity(Path(path)) != identity:
                raise ValueError('Target file identity changed')
        receipt = json.loads((Path(run['resource_run']) / 'results/model.json').read_text())
        draft = run['models'][1]
        if receipt['model']['revision'] != draft['revision'] or receipt['model']['files'] != draft['files']:
            raise ValueError('HiViS manifest differs from actual verification receipt')
        for name, identity in receipt['identities'].items():
            if file_identity(ROOT / 'models' / draft['name'] / name) != identity:
                raise ValueError('HiViS weight identity changed')
        write(out / 'results/resources.json', dict(at=now(), models=[dict(name=m['name'], revision=m['revision'], sha256_verified=True) for m in run['models']],
            files={str(ROOT / 'models' / m['name'] / f['path']): file_identity(ROOT / 'models' / m['name'] / f['path']) for m in run['models'] for f in m['files']},
            source_receipts=[reuse['receipt'], str(Path(run['resource_run']) / 'results/model.json')]), exclusive=True)
        requests = [json.loads(s) for s in (out / 'requests.jsonl').read_text().splitlines()]
        def group(name):
            pair = run['gpu_pairs'][name]
            used = subprocess.check_output(['nvidia-smi', '-i', ','.join(pair), '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
            if any(int(v) > 500 for v in used.splitlines()):
                raise ValueError('Diagnostic pair occupied')
            prefix = run['logs']['launcher'].removesuffix('.launcher.log') + '.' + name
            worker = StreamWorkerClient(python='envs/qwen-msd/bin/python', config=out / 'workers' / (name + '.json'),
                gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=1200, shutdown_timeout=60,
                log_path=prefix + '.worker.log', output_path=out / 'results' / (name + '.jsonl'))
            records[name] = []
            try:
                with worker:
                    for request in requests:
                        row = worker.send(request)
                        records[name].append(row)
                        print(json.dumps(dict(worker=name, request=request['request_id'], tokens=len(row['response']['output_token_ids']))), flush=True)
                exits[name] = worker.returncode
            finally:
                write(out / 'results' / (name + '-exit.json'), dict(exit_code=worker.returncode, finished_at=now()), exclusive=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(group, name) for name in run['workers']]
            for future in futures:
                future.result()
        checks = compare_matrix(requests, records, dict(custom_ar='native_ar', hivis='custom_ar', hivis_vskip='custom_ar'), worker_configs=run['workers'])
        write(out / 'results/comparison.json', checks, exclusive=True)
        parsed = []
        for name, rows in records.items():
            row = next(r['response'] for r in rows if r['response']['request_id'] == 'visible-protocol')
            answer = parse_visible_answer(row['output_text'], ['red', 'blue'])
            parsed.append(dict(method=name, final=answer.final, valid=row['stop_reason'] == 'eos' and answer.final == 'red'))
        write(out / 'results/protocol.json', parsed, exclusive=True)
        if not checks['passed'] or any(exits.values()) or not all(x['valid'] for x in parsed):
            raise ValueError('Native/AR/SD or visible protocol acceptance failed')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        exit_code=code, check_passed=code == 0, finished_at=now(), logs=run['logs'], error=error,
        responses=sum(map(len, records.values())), worker_exits=exits, comparison=checks,
        scope='Complete 7B weights, paired FP32 short/multi-image/chunked-prefill correctness; long capacity and full Agent checks are separate.'))
    return code


def prepare(resource, cpu):
    old = json.loads((OLD_MATRIX / 'run.json').read_text())
    models = json.loads((ROOT / 'models/manifest.json').read_text())['models']
    target = next(m for m in models if m['name'] == 'Qwen2.5-VL-7B-Instruct')
    draft = next(m for m in models if m['name'] == 'HiViS-Qwen2.5-VL-7B-Instruct')
    out, run = archive('smoke', 'hivis-viskip-paired-correctness', 'eval')
    for name in ('workers', 'results'):
        directory(out / name, '# ' + name + '\n\nFrozen settings or raw output, exits, resource and exact-token evidence.')
    requests = [json.loads(s) for s in (OLD_MATRIX / 'requests.jsonl').read_text().splitlines()]
    requests.append(dict(request_id='chunked-prefill-text', benchmark='stage2-development', task_id='chunked-prefill-text', turn_id=0,
        messages=[dict(role='user', content='Neutral context:' + ' data' * 1200 + '\nAnswer briefly: what is 2 plus 3?')],
        generation=dict(temperature=0.0, max_new_tokens=64)))
    (out / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in requests))
    workers = {'native_ar': deepcopy(old['workers']['native_ar'])}
    for method in METHODS:
        config = deepcopy(old['workers']['custom_ar'])
        config.update(backend='qwen-hivis-long', method=method, max_context_tokens=65535,
            draft_path=str(ROOT / 'models' / draft['name']), draft_revision=draft['revision'], prefill_chunk_size=512)
        workers['custom_ar' if method == 'ar' else method] = config
    for name, config in workers.items():
        write(out / 'workers' / (name + '.json'), config, exclusive=True)
    image_hashes = {}
    for request in requests:
        for message in request['messages']:
            for block in message['content'] if isinstance(message['content'], list) else []:
                if block['type'] == 'image':
                    image_hashes[block['path']] = digest(block['path'])
    pairs = {name: pair for name, pair in zip(workers, old['gpu_pairs'].values())}
    run.update(purpose='Verify paired FP32 AR/HiViS/HiViS+ViSkip against unmodified native Qwen, including multi-image and chunked prefill',
        resource_run=str(resource), prerequisites=[str(resource), str(cpu)], models=[target, draft], workers=workers, gpu_pairs=pairs,
        reuse_resource_check=reuse_resource_identity(OLD_MATRIX, [target]), source_hashes=source_hashes(),
        input_hashes={**image_hashes, **{str(p): digest(p) for p in [out / 'requests.jsonl', *(out / 'workers').glob('*.json')]}},
        seed=1234, budget=dict(gpu_count=8, responses=20, max_new_tokens=128, automatic_retries=0, diagnostic_request_timeout_seconds=1200),
        acceptance='20 successful responses, 15 exact pairings, strict visible final values, all four worker exit codes zero')
    seal(out, run, [ROOT / 'envs/qwen-msd/bin/python', '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--resource-run', type=Path)
    p.add_argument('--cpu-run', type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.resource_run.absolute(), a.cpu_run.absolute()) if a.action == 'prepare' else execute(a.run_dir))
