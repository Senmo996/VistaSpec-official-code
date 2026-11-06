#!/usr/bin/env python3
"""Archive a read-only paired comparison of cached and uncached pilot-2 replies."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal
from scripts.multimodal_transfer.stage2_history import aggregate, COUNT_KEYS, METHODS

BASE = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer'
OLD = BASE / '20261029-092511-balrog-hivis-history-100-8be71a'
NEW = BASE / '20261102-211634-balrog-hivis-cached-history-100-03b8b9'
STATS = BASE / '20261102-163535-pilot2-all-outcome-statistics-369973'


def read(path):
    return json.loads(Path(path).read_text())


def execute(out):
    run = read(out/'run.json')
    code, error, result = 1, None, {}
    try:
        for path, sha in run['input_hashes'].items():
            assert digest(path) == sha, path
        for source in (OLD, NEW, STATS):
            s, r = read(source/'summary.json'), read(source/'run.json')
            assert s['run_type'] == 'formal' and s['check_passed'] and s['exit_code'] == 0
            assert 'exit_code=0' in Path(r['logs']['status']).read_text()
        old_run, new_run = read(OLD/'run.json'), read(NEW/'run.json')
        assert old_run['manifest'] == new_run['manifest']
        assert old_run['gpu_pairs'] == new_run['gpu_pairs']
        assert old_run['method_orders'] == new_run['method_orders']
        for method in METHODS:
            old_config, new_config = dict(old_run['workers'][method]), dict(new_run['workers'][method])
            assert new_config.pop('cross_turn_cache') is True
            assert old_config == new_config
        data = {}
        for name, source in [('uncached', OLD), ('cached', NEW)]:
            rows = [json.loads(line) for p in sorted((source/'results').glob('group?-measurements.jsonl')) for line in p.open()]
            assert len(rows) == (28404 if name == 'uncached' else 14202)
            data[name] = rows
        cells = {(r['request_id'], r['method']): r for r in data['uncached'] if r['condition'] == 'full_history'}
        assert len(cells) == 14202
        compared, count_differences = 0, []
        for row in data['cached']:
            old = cells[(row['request_id'], row['method'])]
            for key in ('task_id', 'turn', 'lane', 'comparison_fingerprint', 'input_tokens', 'image_count',
                        'visual_tokens', 'output_token_ids', 'stop_reason', 'source_success', 'source_termination'):
                assert old[key] == row[key], (row['request_id'], key)
            for key in COUNT_KEYS:
                if old[key] != row[key]:
                    count_differences.append(dict(request_id=row['request_id'], method=row['method'],
                                                  field=key, uncached=old[key], cached=row[key]))
            compared += 1
        metrics = []
        for name, condition in [('uncached', 'full_history'), ('cached', 'full_history'), ('uncached', 'no_history')]:
            groups = {m: [r for r in data[name] if r['condition'] == condition and r['method'] == m] for m in METHODS}
            sums = {m: aggregate(rows) for m, rows in groups.items()}
            for method, a in sums.items():
                saved = read((OLD if name == 'uncached' else NEW)/'summary.json')['metrics'][condition][method]
                assert a['decode_counts'] == saved['decode_counts']
                assert a['responses'] == saved['responses'] and a['output_tokens'] == saved['output_tokens']
                for key, value in a['timing_seconds'].items():
                    assert math.isclose(value, saved['timing_seconds'][key], rel_tol=1e-12)
                timing = a['timing_seconds']
                item = dict(condition=condition, cache=name, method=method, responses=a['responses'],
                    output_tokens=a['output_tokens'], **timing, **a['decode_counts'],
                    mean_accepted_length=a['mean_accepted_length'], mean_committed_length=a['mean_committed_length'],
                    mean_input_tokens=math.fsum(r['input_tokens'] for r in groups[method])/a['responses'],
                    mean_image_count=math.fsum(r['image_count'] for r in groups[method])/a['responses'],
                    amortized_decode_seconds_per_cycle=timing['decode_seconds']/a['decode_counts']['cycle_count'],
                    acceptance_rate=a['acceptance_rate'], prefill_fraction=a['prefill_fraction'],
                    mean_prefill_seconds=timing['prefill_seconds']/a['responses'],
                    mean_model_seconds=timing['model_seconds']/a['responses'],
                    decode_tokens_per_second=a['output_tokens']/timing['decode_seconds'])
                item.update({scope+'_speedup_vs_ar': sums['ar']['timing_seconds'][scope+'_seconds']/timing[scope+'_seconds']
                             for scope in ('model', 'decode', 'total')})
                metrics.append(item)
        for r in read(STATS/'results/statistics.json')['metrics']:
            if r['condition'] == 'scienceqa':
                metrics.append(dict(r, cache='uncached', mean_prefill_seconds=r['prefill_seconds']/r['responses'],
                                    mean_model_seconds=r['model_seconds']/r['responses']))
        changes = {}
        for method in METHODS:
            a = next(r for r in metrics if r['method'] == method and r['condition'] == 'full_history' and r['cache'] == 'uncached')
            b = next(r for r in metrics if r['method'] == method and r['condition'] == 'full_history' and r['cache'] == 'cached')
            changes[method] = {scope+'_time_reduction_percent': 100*(1-b[scope+'_seconds']/a[scope+'_seconds']) if a[scope+'_seconds'] else None
                               for scope in ('prefill', 'decode', 'model', 'total')}
            changes[method]['model_acceleration_from_cache'] = a['model_seconds']/b['model_seconds']
        result = dict(compared_responses=compared, paired_input_output_exact=True,
                      count_differences=count_differences,
                      paired_committed_acceptance_and_cycles_exact=not any(r['field'] in
                          ('accepted_committed', 'verification_cycle_count', 'committed_token_count') for r in count_differences),
                      metrics=metrics, cache_changes=changes, definitions=run['definitions'], limitations=run['limitations'])
        directory(out/'results', '# Cached versus uncached comparison\n\nNo subdirectories. [comparison.json](comparison.json) contains paired audit, metrics and definitions; [metrics.csv](metrics.csv) contains all four conditions and three methods. Source measurements remain read-only in runs referenced by run.json.\n')
        write(out/'results/comparison.json', result, exclusive=True)
        with (out/'results/metrics.csv').open('x') as f:
            writer = csv.DictWriter(f, fieldnames=sorted({key for r in metrics for key in r}))
            writer.writeheader(); writer.writerows(metrics)
        append_once(out/'README.md', '[Results](results/README.md): all-outcome tables and paired audit. [Analysis source](analysis-source.py): exact archived calculation.')
        code = 0
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc)); traceback.print_exc()
    write(out/'summary.json', dict(run_tag=out.name, run_type='formal', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
        results_path=str(out/'results/comparison.json'), **result))
    return code


def prepare():
    out, run = archive('formal', 'pilot2-cached-versus-uncached', 'profile')
    files = [p for source in (OLD, NEW, STATS) for p in (source/'run.json', source/'summary.json')]
    files += [p for source in (OLD, NEW) for p in sorted((source/'results').glob('group?-measurements.jsonl'))]
    files += [STATS/'results/statistics.json', Path(__file__).resolve(), ROOT/'scripts/multimodal_transfer/stage2_history.py']
    shutil.copyfile(__file__, out/'analysis-source.py')
    run.update(purpose='Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately.',
        analysis_only=True, source_runs=list(map(str, (OLD, NEW, STATS))),
        input_hashes={str(p): digest(p) for p in files},
        cohort='All 100 BALROG tasks and 4734 source turns per method, including 28 source successes and 72 failures; static reference has 100 ScienceQA questions.',
        budget=dict(gpu_count=0, new_model_calls=0, wall_clock_limit=None),
        acceptance='Verify finished formal sources, same model/GPU/requests and exact per-response outputs; report any decode-count differences, reproduce source aggregates and save JSON/CSV.',
        definitions=dict(model_seconds='Cumulative prefill + decode; not parallel wall time.',
            speedup='Cumulative AR time / method time within each condition and run.',
            throughput='Cumulative generated tokens / cumulative decode time.',
            accepted_length='Cumulative committed draft tokens / verification cycles; excludes root/correction.',
            uncached_full_history='One reply per independently prefetched request; full conversation history remains present.'),
        limitations=['Different execution dates; old run alternated full/no-history, new run uses only full history.',
            'New implementation reuses target KV, draft KV and image features together; no isolated component ablation.',
            'No-history changes information and outputs; ScienceQA changes task distribution and used three GPU pairs versus four.',
            'One measured pass per run; no repeat-timing uncertainty estimate. All outcomes retained.'])
    seal(out, run, [ROOT/'envs/qwen-msd/bin/python', '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out])
    code = subprocess.run(['bash', str(out/'launch.sh')], cwd=ROOT).returncode
    print(out, flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare() if args.action == 'prepare' else execute(args.run_dir))
