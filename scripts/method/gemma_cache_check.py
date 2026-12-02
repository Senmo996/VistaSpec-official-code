"""Bounded checks of Gemma collection prefix reuse on additional GPUs 4,5."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method import runs
from scripts.method.gemma_sd_check import config, select, PYTHON
from scripts.method.gemma_formal import gpu_table, active_project_gpus


def prepare(phase, dtype='bfloat16', allow_numerical_differences=False):
    table = gpu_table()
    if {4, 5} & active_project_gpus(table) or any(table[g]['memory'] >= 500 for g in (4, 5)):
        raise RuntimeError('Additional GPUs 4,5 are not free')
    selected = select()
    plans = []
    for bench in ('balrog', 'sokoban', 'crafter', 'osworld'):
        first = next(q for q in selected if q['benchmark'] == bench)
        rows = [json.loads(line) for line in Path(first['task_file']).read_text().splitlines()]
        last = max(q['turn'] for q in selected if q['task_id'] == first['task_id'])
        turns = [0, 1, 2] if phase == 'short' else [last - 1, last]
        if phase == 'trajectory':
            if bench not in ('sokoban', 'crafter'):
                continue
            turns = list(range(last + 1))
        plans.append(dict(benchmark=bench, source=first['task_file'], source_sha256=digest(first['task_file']),
            turns=turns, requests=[rows[t]['conditions']['full_history'] for t in turns]))
    kind = 'smoke' if phase == 'short' else 'debug'
    out, run = runs.archive(kind, 'gemma-round-cache-' + dtype + '-' + phase, 'profile')
    directory(out / 'results', '# Round-cache check evidence\n\ninputs.json freezes the development requests; '
              'records.jsonl contains cold/seed/warm responses and memory peaks; comparisons.json checks paired '
              'outputs, reuse and speed. No subdirectories. Add this run\'s diagnostics here.')
    write(out / 'results/inputs.json', plans, exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/method/gemma_cached_backend.py',
             ROOT / 'tests/test_gemma_cached_backend.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose='Validate verified prompt-prefix KV/feature reuse for Gemma plain-DFlash collection; '
        'measure cold versus warm requests without changing formal cold-request main-table timing.',
        phase=phase, allow_numerical_differences=allow_numerical_differences,
        gpu_indices=[4, 5], gpu_uuids=[table[g]['uuid'] for g in (4, 5)],
        config=dict(config('dflash'), target_split_layer=24, dtype=dtype, vision_dtype=dtype), seed=0,
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        input_hash=digest(out / 'results/inputs.json'),
        budget=dict(gpu_count=2, extra_gpus_authorized=2, project_gpu_limit=7,
                    requests=sum((2 * len(p['requests']) - 1) if phase != 'trajectory'
                                 else len(p['requests']) + 3 for p in plans), max_new_tokens=128,
                    retries=0, wall_clock_limit=None),
        acceptance='CPU cache checks pass, every model call succeeds and has finite timings, warm calls reuse '
            'the exact verified prefix. Token/stop equality with cold DFlash is reported per request. '
            + ('2026-11-17 user explicitly accepts BF16 output differences; FP32 short comparison passed 8/8. '
               if allow_numerical_differences else 'Output differences block adoption. ')
            + 'Long warm total-time speedup must exceed 2x.',
        scope='Development requests used by earlier Gemma screening; no training or method parameters change. '
              'GPU permission is specific to this optimization work; existing four GPUs continue formal runs.')
    runs.seal(out, run, [PYTHON, '-B', '-u', __file__, 'execute', '--run-dir', out])
    append_once(out / 'README.md', '\n[results/](results/README.md) contains frozen inputs and raw comparisons.')
    runs.launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


def execute(out):
    run = json.loads((out / 'run.json').read_text()); code, error = 1, None
    records, comparisons = [], []
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(run['gpu_uuids'])
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Source changed: ' + path)
        subprocess.run([str(PYTHON), '-B', '-m', 'unittest', 'tests.test_gemma_cached_backend', '-v'], check=True)
        import torch
        from sdbench.backends.gemma import GemmaBackend
        from scripts.method.gemma_cached_backend import GemmaCachedBackend
        base = GemmaBackend(run['config'])
        cached = GemmaCachedBackend.sharing(base)
        plans = json.loads((out / 'results/inputs.json').read_text())
        with (out / 'results/records.jsonl').open('x') as stream:
            def infer(backend, q, kind, bench):
                q = deepcopy(q)
                q['generation'] = dict(max_new_tokens=run['budget']['max_new_tokens'], temperature=0., repetition_penalty=1.)
                for device in (0, 1):
                    torch.cuda.reset_peak_memory_stats(device)
                print(now(), 'start', bench, q['turn_id'], kind, flush=True)
                response, _ = backend.generate(q)
                if response['status'] != 'ok' or not all(math.isfinite(v) and v >= 0 for v in response['timings'].values()):
                    raise ValueError('Failed/nonfinite response')
                r = dict(benchmark=bench, turn=q['turn_id'], kind=kind, response=response,
                         peak_allocated_bytes=[torch.cuda.max_memory_allocated(g) for g in (0, 1)])
                records.append(r); stream.write(json.dumps(r) + '\n'); stream.flush()
                backend.release_idle_resources()
                print(now(), 'done', bench, q['turn_id'], kind, 'tokens', len(response['output_token_ids']),
                      'prefill', round(response['timings']['prefill_seconds'], 3),
                      'total', round(response['timings']['total_seconds'], 3),
                      'cache', response['metadata'].get('cross_turn_cache'), flush=True)
                return response

            for plan in plans:
                cached.reset_round_cache(); cached.release_idle_resources()
                # Compute all cold references before keeping a warm cache resident.
                qs = plan['requests']
                refs = qs[1:] if run['phase'] != 'trajectory' else [qs[1], qs[len(qs) // 2], qs[-1]]
                cold = {q['turn_id']: infer(base, q, 'cold', plan['benchmark']) for q in refs}
                for i, q in enumerate(qs):
                    warm = infer(cached, q, 'seed' if i == 0 else 'warm', plan['benchmark'])
                    if i and warm['metadata']['cross_turn_cache']['reused_tokens'] == 0:
                        raise ValueError('Consecutive development prompt did not reuse its prefix')
                    if q['turn_id'] in cold:
                        c = cold[q['turn_id']]
                        comparison = dict(benchmark=plan['benchmark'], turn=q['turn_id'],
                            equal=c['output_token_ids'] == warm['output_token_ids'] and c['stop_reason'] == warm['stop_reason'],
                            cold_seconds=c['timings']['total_seconds'], warm_seconds=warm['timings']['total_seconds'],
                            speedup=c['timings']['total_seconds'] / warm['timings']['total_seconds'],
                            reused_tokens=warm['metadata']['cross_turn_cache']['reused_tokens'],
                            computed_tokens=warm['metadata']['cross_turn_cache']['computed_tokens'])
                        comparisons.append(comparison)
                        print(now(), 'compare', json.dumps(comparison), flush=True)
                        write(out / 'results/comparisons.json', comparisons)
        assert len(records) == run['budget']['requests']
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
        completed=len(records), planned=run['budget']['requests'], comparisons=comparisons,
        identical=sum(c['equal'] for c in comparisons), compared=len(comparisons),
        adoption_ready=code == 0 and bool(comparisons)
            and (run.get('allow_numerical_differences', False) or all(c['equal'] for c in comparisons))
            and (run['phase'] != 'long' or min(c['speedup'] for c in comparisons) > 2),
        raw_results='results/records.jsonl'))
    append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: ' + ('completed' if code == 0 else 'failed') +
                f'; [summary]({out.relative_to(ROOT / "outputs")}/summary.json).')
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--phase', choices=['short', 'long', 'trajectory'], default='short')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--dtype', choices=['float32', 'bfloat16'], default='bfloat16')
    parser.add_argument('--allow-numerical-differences', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.phase, args.dtype, args.allow_numerical_differences)
    else:
        raise SystemExit(execute(args.run_dir))
