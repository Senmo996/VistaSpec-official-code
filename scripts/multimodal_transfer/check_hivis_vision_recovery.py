#!/usr/bin/env python3
"""Bounded multi-image recovery check; no task labels or performance tuning."""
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
from scripts.multimodal_transfer.check_hivis_backend import source_hashes, verify_sources
from scripts.multimodal_transfer.check_msd_backend import file_identity, reuse_resource_identity
from scripts.multimodal_transfer.check_stage2_agent import compare
from sdbench.client import StreamWorkerClient

METHODS = ('ar', 'hivis', 'hivis_vskip')
OLD = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-161539-hivis-viskip-paired-correctness-c13a87'
AUDIT = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e'


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    records, exits, comparisons, baseline_checks = {}, {}, [], []
    code, error = 1, None
    try:
        verify_sources(run)
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen recovery input changed: ' + path)
        reuse = run['reuse_resource_check']
        if digest(reuse['receipt']) != reuse['receipt_sha256']:
            raise ValueError('Model verification receipt changed')
        for path, identity in reuse['files'].items():
            if file_identity(Path(path)) != identity:
                raise ValueError('Model file identity changed')
        subprocess.run([str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-m', 'unittest',
                        'discover', '-s', 'tests', '-p', 'test_hivis_long.py', '-v'], cwd=ROOT, check=True)
        requests = [json.loads(x) for x in (out / 'requests.jsonl').read_text().splitlines()]
        baseline = {x['response']['request_id']: x for x in
                    map(json.loads, (OLD / 'results/native_ar.jsonl').read_text().splitlines()) if 'response' in x}
        def group(method):
            pair = run['gpu_pairs'][method]
            used = subprocess.check_output(['nvidia-smi', '-i', ','.join(pair), '--query-gpu=memory.used',
                                            '--format=csv,noheader,nounits'], text=True)
            if any(int(v) > 500 for v in used.splitlines()):
                raise ValueError('Recovery diagnostic pair occupied')
            prefix = run['logs']['launcher'].removesuffix('.launcher.log')
            worker = StreamWorkerClient(python='envs/qwen-msd/bin/python', config=out / 'workers' / (method + '.json'),
                gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=1800, shutdown_timeout=60,
                log_path=prefix + '.' + method + '.worker.log', output_path=out / 'results' / (method + '.jsonl'))
            records[method] = []
            try:
                with worker:
                    for request in requests:
                        row = worker.send(request)
                        records[method].append(row)
                        print(json.dumps(dict(method=method, request=request['request_id'],
                            tokens=len(row['response']['output_token_ids']), input=row['response']['metadata']['input'])), flush=True)
                exits[method] = worker.returncode
            finally:
                write(out / 'results' / (method + '-exit.json'), dict(exit_code=worker.returncode, finished_at=now()), exclusive=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(group, m) for m in METHODS]
            for f in futures:
                f.result()
        for i, request in enumerate(requests):
            for method in METHODS[1:]:
                comparisons.append(dict(request_id=request['request_id'], method=method,
                                        result=compare(records['ar'][i], records[method][i])))
            if request['request_id'] in baseline:
                for method in METHODS:
                    baseline_checks.append(dict(request_id=request['request_id'], method=method,
                                                result=compare(baseline[request['request_id']], records[method][i])))
        write(out / 'results/comparisons.json', dict(paired=comparisons, original_native=baseline_checks), exclusive=True)
        if any(exits.values()) or not all(c['result']['matched'] for c in comparisons + baseline_checks):
            raise ValueError('Multi-image recovery output comparison failed')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, error=error, finished_at=now(), logs=run['logs'],
        responses=sum(map(len, records.values())), worker_exits=exits, paired_comparisons=comparisons,
        original_native_comparisons=baseline_checks,
        scope='7 tiny-model tests; original 5 native fixtures; actual 44-image OOM request with full 8192 output allowance; synthetic 64-image capacity. No scientific task-success evidence reused from this smoke.',
        static_control_reuse='Single-image forward executes the exact original call; prior ScienceQA single-image timing remains applicable. All future paired agent methods use this same vision implementation.'))
    return code


def prepare(failed):
    source = json.loads((AUDIT / 'run.json').read_text())
    old = json.loads((failed / 'run.json').read_text())
    queue = json.loads((failed / 'queue.json').read_text())
    samples = json.loads((failed / 'candidates.json').read_text())
    unfinished = [int(r) for r in queue['assigned'] if r not in queue['outcomes']]
    if len(unfinished) != 1:
        raise ValueError('Expected the one diagnosed vision OOM task')
    episode = failed / 'episodes' / samples[unfinished[0]]['task_id']
    failed_request = json.loads((episode / 'requests.jsonl').read_text().splitlines()[-1])
    requests = list(map(json.loads, (OLD / 'requests.jsonl').read_text().splitlines()))
    requests.append(failed_request)
    image_paths = [b['path'] for m in failed_request['messages'] if isinstance(m['content'], list)
                   for b in m['content'] if b['type'] == 'image']
    assert len(image_paths) == 44
    requests.append(dict(request_id='vision-capacity-64-images', benchmark='stage2-capacity-development',
        task_id='vision-capacity-64-images', turn_id=0,
        messages=[dict(role='user', content=[dict(type='image', path=image_paths[i % 44]) for i in range(64)]
            + [dict(type='text', text='Briefly describe the last game board.')])],
        generation=dict(temperature=0.0, max_new_tokens=32, eos_token_ids=[])))
    out, run = archive('smoke', 'hivis-vision-oom-recovery', 'eval')
    for name in ('results', 'workers'):
        directory(out / name, '# ' + name + '\n\nRecovery validation settings and raw exact-output evidence.')
    (out / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in requests))
    workers = {}
    for method in METHODS:
        config = deepcopy(source['workers']['custom_ar' if method == 'ar' else method])
        workers[method] = config
        write(out / 'workers' / (method + '.json'), config, exclusive=True)
    hashes = source_hashes()
    hashes.update({str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'tests/test_hivis_long.py', ROOT / 'tests/test_msd_tiny_models.py']})
    inputs = [out / 'requests.jsonl', * (out / 'workers').glob('*.json'), OLD / 'results/native_ar.jsonl']
    inputs += [Path(b['path']) for r in requests for m in r['messages'] if isinstance(m['content'], list)
               for b in m['content'] if b['type'] == 'image']
    run.update(purpose='Validate memory-bounded FP32 image encoding before resuming the diagnosed BALROG OOM',
        failed_run=str(failed), models=source['models'], workers=workers,
        gpu_pairs=dict(zip(METHODS, old['gpu_pairs'][:3])), source_hashes=hashes,
        input_hashes={str(p): digest(p) for p in inputs}, reuse_resource_check=reuse_resource_identity(AUDIT, source['models']),
        budget=dict(gpu_count=6, model_responses=21, max_new_tokens=8192, max_context_tokens=65535,
                    diagnostic_request_timeout_seconds=1800, automatic_retries=0),
        acceptance='7 actual tiny tests; 21 responses; 14 exact method pairings and 15 exact original-native comparisons; all workers exit0')
    seal(out, run, [ROOT / 'envs/qwen-msd/bin/python', '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--failed-run', type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.failed_run.absolute()) if a.action == 'prepare' else execute(a.run_dir))
