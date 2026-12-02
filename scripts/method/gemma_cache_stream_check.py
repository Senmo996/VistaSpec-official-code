"""After the long-cache gate, validate a full development trajectory through the real worker."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method import runs
from scripts.method.gemma_sd_check import select, config, PYTHON
from scripts.method.gemma_formal import gpu_table
from scripts.method.gemma_cache_rollout import CachedCollectionClient


def prepare(after):
    selected = select(); requests = []
    for bench in ('sokoban', 'crafter'):
        first = next(q for q in selected if q['benchmark'] == bench)
        rows = [json.loads(line) for line in Path(first['task_file']).read_text().splitlines()]
        last = max(q['turn'] for q in selected if q['task_id'] == first['task_id']) if bench == 'sokoban' else 1
        for row in rows[:last + 1]:
            q = deepcopy(row['conditions']['full_history'])
            q['generation'] = dict(max_new_tokens=128, temperature=0., repetition_penalty=1.)
            requests.append(q)
    out, run = runs.archive('smoke', 'gemma-cache-stream-trajectory', 'profile')
    directory(out / 'results', '# Stream trajectory validation\n\ninputs.json freezes development requests; '
        'worker.jsonl stores actual subprocess responses. No subdirectories. No rows enter the formal table.')
    write(out / 'results/inputs.json', requests, exclusive=True)
    write(out / 'worker.json', dict(config('dflash'), target_split_layer=24,
                                 collection_cache='verified_prompt_prefix_v1'), exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/method/gemma_cached_backend.py',
             ROOT / 'scripts/method/gemma_cache_worker.py', ROOT / 'scripts/method/gemma_cache_rollout.py',
             ROOT / 'tests/test_gemma_vision_prefix.py', ROOT / 'tests/test_gemma_cached_backend.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    table = gpu_table()
    run.update(purpose='Validate complete sequential prefix reuse, process protocol and task reset through the '
        'actual cached collection worker; after the four-benchmark long-request gate.',
        after=str(after.resolve()), gpu_indices=[4, 5], gpu_uuids=[table[g]['uuid'] for g in (4, 5)],
        config=json.loads((out / 'worker.json').read_text()),
        input_hash=digest(out / 'results/inputs.json'),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        budget=dict(gpu_count=2, project_gpu_limit=7, extra_gpus_authorized=2,
                    requests=len(requests), max_new_tokens=128, retries=0, request_timeout=1200),
        acceptance='Long gate passed; every request returns successfully, every consecutive turn reuses a '
            'positive prefix, each task starts cold, saved worker responses match the full planned workload. '
            'BF16 equality is reported by the preceding comparison and is not a rejection criterion per user.')
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    run['logs'].update(wait=prefix + '.wait.log', worker=prefix + '.worker.log')
    runs.seal(out, run, [PYTHON, '-B', '-u', __file__, 'execute', '--run-dir', out])
    append_once(out / 'README.md', '\n[results/](results/README.md) contains frozen requests and worker evidence; '
                '[worker.json](worker.json) fixes the opt-in collection backend configuration.')
    runs.launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


def execute(out):
    run = json.loads((out / 'run.json').read_text()); code, error = 1, None
    completed, reused, cold, last_task = 0, 0, 0, None
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Execution source changed: ' + path)
        subprocess.run([str(PYTHON), '-B', '-m', 'unittest',
                        'tests.test_gemma_vision_prefix', '-v'], check=True, cwd=ROOT,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        gate = Path(run['after']); gate_run = json.loads((gate / 'run.json').read_text())
        with Path(run['logs']['wait']).open('x') as wait:
            while not Path(gate_run['logs']['status']).exists():
                if subprocess.run(['tmux', 'has-session', '-t', '=' + gate_run['tmux_session']],
                                  capture_output=True).returncode:
                    raise RuntimeError('Long gate disappeared without exit status')
                wait.write(now() + ' waiting for long-cache gate; interval_s=30 GPUs=4,5\n'); wait.flush()
                time.sleep(30)
            summary = json.loads((gate / 'summary.json').read_text())
            if not summary.get('adoption_ready') or 'exit_code=0\n' not in Path(gate_run['logs']['status']).read_text():
                raise RuntimeError('Long-cache adoption gate failed')
            # Launcher completion can precede CUDA process teardown by a moment.
            for _ in range(12):
                table = gpu_table()
                if all(table[g]['memory'] < 500 for g in (4, 5)):
                    break
                wait.write(now() + ' awaiting GPU teardown; threshold_mib=500 interval_s=5\n'); wait.flush()
                time.sleep(5)
            else:
                raise RuntimeError('Extra GPUs still occupied after gate completion')
            wait.write(now() + ' starting cached stream on GPUs 4,5\n')
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        qs = json.loads((out / 'results/inputs.json').read_text())
        with CachedCollectionClient(python=PYTHON, config=out / 'worker.json', gpu_uuid=run['gpu_uuids'][0],
            gpu_uuids=run['gpu_uuids'], cwd=ROOT, request_timeout=1200, shutdown_timeout=60,
            log_path=run['logs']['worker'], output_path=out / 'results/worker.jsonl') as worker:
            for q in qs:
                bundle = worker.send(q); response = bundle['response']
                info = response['metadata']['cross_turn_cache']
                is_new = q['task_id'] != last_task
                if (info['reused_tokens'] == 0) != is_new:
                    raise ValueError('Unexpected cache reuse/reset at ' + q['request_id'])
                last_task = q['task_id']; completed += 1
                cold += int(is_new); reused += int(not is_new)
                write(out / 'results/live.json', dict(at=now(), completed=completed, planned=len(qs),
                    task=q['task_id'], turn=q['turn_id'], cross_turn_cache=info))
                print(now(), 'stream', completed, '/', len(qs), q['task_id'], q['turn_id'],
                      round(response['timings']['total_seconds'], 3), 'seconds', info, flush=True)
        rows = sum(1 for _ in (out / 'results/worker.jsonl').open())
        if rows != len(qs) or completed != len(qs):
            raise ValueError('Incomplete saved worker workload')
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, adoption_ready=code == 0, exit_code=code, finished_at=now(), logs=run['logs'],
        error=error, completed=completed, planned=run['budget']['requests'], warm_calls=reused,
        cold_task_starts=cold, raw_results='results/worker.jsonl'))
    append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: ' + ('passed' if code == 0 else 'failed') +
                f'; [summary]({out.relative_to(ROOT / "outputs")}/summary.json).')
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--after', type=Path)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.after)
    else:
        raise SystemExit(execute(args.run_dir))
