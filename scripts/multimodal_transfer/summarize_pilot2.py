#!/usr/bin/env python3
"""Read-only all-outcome statistics for the completed HiViS pilot experiment."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal
from scripts.multimodal_transfer.stage2_history import COUNT_KEYS, aggregate, compare_measurements
from sdbench.metrics import summarize_cycles

BASE = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer'
STATIC = BASE / '20261028-172637-scienceqa-hivis-balanced-static-100-f9d047'
HISTORY = BASE / '20261029-092511-balrog-hivis-history-100-8be71a'
METHODS = ('ar', 'hivis', 'hivis_vskip')
CONDITIONS = ('scienceqa', 'full_history', 'no_history')
SEED, REPLICATES = 20261102, 10000


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def prepare():
    out, run = archive('formal', 'pilot2-all-outcome-statistics', 'profile')
    files = [p for d in (STATIC, HISTORY) for p in (d/'run.json', d/'summary.json')]
    files += [STATIC/'requests.json', STATIC/'results/protocol.json', STATIC/'results/comparison.json',
              HISTORY/'completion-verification.json']
    files += sorted((HISTORY/'results').glob('group*-measurements.jsonl'))
    files += [STATIC/f'results/group{i}-{m}.jsonl' for i in range(3) for m in METHODS]
    files += [HISTORY/f'results/group{i}-hivis_vskip-attempt0.jsonl' for i in range(4)]
    code = [Path(__file__).resolve(), ROOT/'scripts/multimodal_transfer/stage2_history.py',
            ROOT/'sdbench/metrics.py', ROOT/'sdbench/contracts.py']
    shutil.copyfile(__file__, out/'analysis-source.py')
    run.update(purpose='Recompute all-outcome pilot-2 timing, throughput, acceptance, quality and ViSkip activation statistics.',
        question='How do static, full-history and no-history conditions differ under the completed frozen protocol?',
        analysis_only=True, source_runs=[str(STATIC), str(HISTORY)],
        source_hashes={str(p): digest(p) for p in files}, code_hashes={str(p): digest(p) for p in code},
        code_snapshot='analysis-source.py', model_data_configuration='Inherited from source run.json; Qwen2.5-VL-7B, FP32, TF32 off, 65535 context, 8192 output.',
        cohort='100 static questions and all 100 BALROG tasks, including 28 source successes and 72 failures. Exclude only warmups.',
        primary_metrics=['model_speedup_vs_ar', 'decode_speedup_vs_ar', 'decode_tokens_per_second', 'mean_accepted_length'],
        statistics={'replicates': REPLICATES, 'seed': SEED, 'ci': '95% percentile intervals, numpy linear quantiles',
                    'resampling': 'Paired task clusters; same draws across methods and both BALROG conditions, stratified by game. Static questions sampled independently, unstratified.'},
        budget={'gpu_count': 0, 'new_model_calls': 0, 'cpu_threads': 2, 'wall_clock_limit': None},
        acceptance=['Source completion and recorded audit hashes match.', 'All existing timing/count aggregates reproduce.',
                    'Every request is paired across methods; no quality/outcome filtering.', 'JSON/CSV summaries and source evidence archived.'],
        limitations=['Historical results use fresh target/draft caches for each request; no cross-turn reuse.',
                     'Static uses three GPU pairs, BALROG four; single measurement, bootstrap does not capture hardware/time effects.',
                     'No-history replay changes information and output distribution and is not a closed-loop success evaluation.'])
    seal(out, run, [ROOT/'envs/qwen-msd/bin/python', '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out])
    print(out, flush=True)


def gate_counts(cycles):
    ratios = [c['visual_attention_ratio'] for c in cycles if c.get('visual_attention_ratio') is not None]
    return dict(probes=len(ratios), gate_hits=sum(bool(c.get('visual_gate_hit')) for c in cycles),
                forced_ar_cycles=sum(bool(c.get('viskip_forced_ar')) for c in cycles), max_visual_attention_ratio=max(ratios, default=0.0))


def collect():
    for d in (STATIC, HISTORY):
        s, r = read(d/'summary.json'), read(d/'run.json')
        assert s['exit_code'] == 0 and s['check_passed'] and s['run_type'] == 'formal'
        assert 'exit_code=0' in Path(r['logs']['status']).read_text()
    cert = read(HISTORY/'completion-verification.json')
    assert cert['check_passed']
    for relative, sha in cert['sha256'].items():
        assert digest(HISTORY/relative) == sha, relative
    history = [r for p in sorted((HISTORY/'results').glob('group*-measurements.jsonl')) for r in jsonl(p)]
    assert len(history) == 28404
    requests = {r['request_id']: r for r in read(STATIC/'requests.json')}
    protocol = {(r['request_id'], r['method']): r for r in read(STATIC/'results/protocol.json')}
    rows, gates = list(history), []
    for lane in range(3):
        for method in METHODS:
            for record in jsonl(STATIC/f'results/group{lane}-{method}.jsonl'):
                r = record['response']
                if r['request_id'] not in requests:
                    continue
                assert r['status'] == 'ok' and r['method'] == method and r['request'] == requests[r['request_id']]
                counts = summarize_cycles(record['cycles'])
                assert all(counts[k] == r['metrics'][k] for k in COUNT_KEYS)
                assert [t for c in record['cycles'] for t in c['committed_token_ids']] == r['output_token_ids']
                inp, times, quality = r['metadata']['input'], r['timings'], protocol[r['request_id'], method]
                rows.append(dict(condition='scienceqa', method=method, task_id=r['request']['task_id'], request_id=r['request_id'],
                    lane=lane, game='scienceqa', source_success=None, source_termination=None,
                    output_tokens=len(r['output_token_ids']), output_token_ids=r['output_token_ids'], stop_reason=r['stop_reason'],
                    input_tokens=inp['input_token_count'], image_count=inp['image_count'], visual_tokens=inp['visual_token_count'],
                    request_fingerprint=r['request_fingerprint'], comparison_fingerprint=json.dumps(r['metadata']['comparison'], sort_keys=True),
                    protocol_valid=quality['valid'], correct=quality['correct'],
                    model_seconds=times['prefill_seconds']+times['decode_seconds'],
                    **{k: times[k] for k in ('prefill_seconds', 'decode_seconds', 'total_seconds')},
                    **{k: counts[k] for k in COUNT_KEYS}))
                if method == 'hivis_vskip':
                    gates.append(dict(condition='scienceqa', task_id=r['request']['task_id'], request_id=r['request_id'], **gate_counts(record['cycles'])))
    cells = {}
    for r in rows:
        key = (r['request_id'], r['method'])
        assert key not in cells
        cells[key] = r
    assert len(rows) == 28704
    for r in rows:
        assert r['output_tokens'] == r['committed_token_count']
        assert math.isclose(r['model_seconds'], r['prefill_seconds']+r['decode_seconds'], rel_tol=1e-12)
        if r['method'] != 'ar':
            assert compare_measurements(cells[r['request_id'], 'ar'], r)['matched']
    print('All 28704 measurements paired; scanning measured ViSkip cycles.', flush=True)
    seen = set()
    for lane in range(4):
        for record in jsonl(HISTORY/f'results/group{lane}-hivis_vskip-attempt0.jsonl'):
            response = record['response']
            key = (response['request_id'], 'hivis_vskip')
            if key not in cells:
                continue
            assert key not in seen
            seen.add(key)
            r = cells[key]
            counts = summarize_cycles(record['cycles'])
            assert all(counts[k] == r[k] for k in COUNT_KEYS)
            assert response['output_token_ids'] == r['output_token_ids']
            gates.append(dict(condition=r['condition'], task_id=r['task_id'], request_id=r['request_id'], **gate_counts(record['cycles'])))
    assert len(seen) == 9468 and len(gates) == 9568
    return rows, gates


def matrix(rows):
    result = []
    for condition in CONDITIONS:
        group = [r for r in rows if r['condition'] == condition]
        if not group:
            continue
        by_method = {m: aggregate([r for r in group if r['method'] == m]) for m in METHODS}
        for method in METHODS:
            a = by_method[method]
            item = dict(condition=condition, method=method, tasks=a['tasks'], responses=a['responses'], output_tokens=a['output_tokens'],
                        **a['timing_seconds'], **a['decode_counts'], acceptance_rate=a['acceptance_rate'],
                        mean_accepted_length=a['mean_accepted_length'], mean_committed_length=a['mean_committed_length'],
                        model_tokens_per_second=a['model_tokens_per_second'], prefill_fraction=a['prefill_fraction'],
                        decode_tokens_per_second=a['output_tokens']/a['timing_seconds']['decode_seconds'], protocol_valid=a['protocol_valid'])
            item.update({scope+'_speedup_vs_ar': by_method['ar']['timing_seconds'][scope+'_seconds']/a['timing_seconds'][scope+'_seconds']
                         for scope in ('model', 'decode', 'total')})
            result.append(item)
    return result


def uncertainty(rows, metrics):
    import numpy as np
    keys = ('prefill_seconds', 'decode_seconds', 'model_seconds', 'output_tokens', 'accepted_committed', 'verification_cycle_count', 'proposed_path_token_count')
    sums = defaultdict(Counter)
    games = {}
    for r in rows:
        sums[r['task_id'], r['condition'], r['method']].update({k: r[k] for k in keys})
        games[r['task_id']] = r['game']
    sampled, intervals, task_rows = {}, [], []
    rng = np.random.default_rng(SEED)
    for family, conditions in [('static', ('scienceqa',)), ('balrog', ('full_history', 'no_history'))]:
        tasks = sorted({r['task_id'] for r in rows if r['condition'] == conditions[0]})
        strata = defaultdict(list)
        for i,t in enumerate(tasks):
            strata[games[t]].append(i)
        draws = np.concatenate([rng.choice(v, (REPLICATES,len(v)),replace=True) for _,v in sorted(strata.items())],axis=1)
        for c in conditions:
            for m in METHODS:
                for k in keys:
                    values = np.array([sums[t,c,m][k] for t in tasks])
                    sampled[c,m,k] = values[draws].sum(axis=1)
                for t in tasks:
                    task_rows.append(dict(task_id=t, game=games[t], condition=c, method=m, **sums[t,c,m]))
    for row in metrics:
        c,m = row['condition'],row['method']
        draws = {
            'model_speedup_vs_ar': sampled[c,'ar','model_seconds']/sampled[c,m,'model_seconds'],
            'decode_speedup_vs_ar': sampled[c,'ar','decode_seconds']/sampled[c,m,'decode_seconds'],
            'decode_tokens_per_second': sampled[c,m,'output_tokens']/sampled[c,m,'decode_seconds'],
            'prefill_fraction': sampled[c,m,'prefill_seconds']/sampled[c,m,'model_seconds']}
        if m != 'ar':
            draws.update(mean_accepted_length=sampled[c,m,'accepted_committed']/sampled[c,m,'verification_cycle_count'],
                         acceptance_rate=sampled[c,m,'accepted_committed']/sampled[c,m,'proposed_path_token_count'])
        for k,v in draws.items():
            intervals.append(dict(condition=c,method=m,metric=k,point=row[k],ci95=np.quantile(v,[.025,.975]).tolist()))
    return intervals, task_rows


def execute(out):
    run = read(out/'run.json')
    code, result, error = 1, {}, None
    try:
        for p,sha in {**run['source_hashes'], **run['code_hashes']}.items():
            assert digest(p) == sha, p
        rows, gates = collect()
        metrics = matrix(rows)
        for r in metrics:
            old = read((STATIC if r['condition']=='scienceqa' else HISTORY)/'summary.json')['metrics']
            if r['condition']=='scienceqa':
                a=old[r['method']]
                assert r['output_tokens']==a['completion_tokens'] and r['responses']==a['samples']
                for k,v in a['timings_seconds'].items(): assert math.isclose(r[k],v,rel_tol=1e-11)
                assert sum(x['correct'] for x in rows if x['condition']=='scienceqa' and x['method']==r['method'])==a['correct']
            else:
                a=old[r['condition']][r['method']]
                assert r['output_tokens']==a['output_tokens'] and r['responses']==a['responses']
                for k,v in {**a['timing_seconds'], **a['decode_counts']}.items(): assert math.isclose(r[k],v,rel_tol=1e-11)
            assert r['protocol_valid']==a['protocol_valid']
            assert math.isclose(r['model_speedup_vs_ar'],a['model_speedup_vs_ar'],rel_tol=1e-11)
        intervals, task_rows = uncertainty(rows,metrics)
        cohorts = {name: matrix([r for r in rows if r['source_success'] is success])
                   for name,success in [('source_success',True),('source_failure',False)]}
        import numpy as np
        distributions, activation = {}, {}
        for c in CONDITIONS:
            group = [r for r in rows if r['condition']==c and r['method']=='ar']
            distributions[c] = dict(tasks=len({r['task_id'] for r in group}), requests=len(group), stop_counts=dict(Counter(r['stop_reason'] for r in group)))
            for key in ('input_tokens','output_tokens','image_count','visual_tokens'):
                values=[r[key] for r in group]
                distributions[c][key]=dict(mean=math.fsum(values)/len(values),minimum=min(values),maximum=max(values),
                                           p50=float(np.median(values)),p95=float(np.quantile(values,.95)))
            selected = [r for r in gates if r['condition']==c]
            activation[c] = dict(responses=len(selected), **{k:sum(r[k] for r in selected) for k in ('probes','gate_hits','forced_ar_cycles')},
                responses_with_gate_hit=sum(r['gate_hits']>0 for r in selected),max_visual_attention_ratio=max(r['max_visual_attention_ratio'] for r in selected))
        source_tasks={r['task_id']:(r['source_success'],r['source_termination']) for r in rows if r['condition']=='full_history'}
        result = dict(measured_responses=len(rows), tasks={'scienceqa':100,'balrog':100}, metrics=metrics,
            response_distributions=distributions, viskip_activation=activation,
            balrog_source_outcomes=dict(Counter(v[1] for v in source_tasks.values())),
            scienceqa_correct_by_method={m:sum(r['correct'] for r in rows if r['condition']=='scienceqa' and r['method']==m) for m in METHODS},
            confidence_intervals=intervals, source_outcome_cohorts=cohorts,
            statistics=run['statistics'], limitations=run['limitations'], source_runs=run['source_runs'],
            definitions={'mean_accepted_length':'sum accepted_committed / sum verification_cycle_count, excludes root/correction',
                         'acceptance_rate':'sum accepted_committed / sum proposed_path_token_count; selected tree path, not all tree nodes',
                         'decode_tokens_per_second':'sum output tokens / sum decode seconds; not parallel wall-clock throughput',
                         'model_seconds':'sum prefill plus decode; no cross-turn cache reuse; not environment end-to-end time',
                         'speedup':'ratio of cumulative AR time to cumulative method time in the same condition',
                         'cohort':'All formal tasks/outcomes; warmups excluded. Static and BALROG have different task sets.'})
        res=directory(out/'results','# Pilot-2 statistics\n\nNo subdirectories. [metrics.csv](metrics.csv) contains nine condition/method rows. [statistics.json](statistics.json) includes definitions, quality, distributions, source outcomes, bootstrap intervals and ViSkip activation. [task-totals.csv](task-totals.csv) contains task-level bootstrap inputs; [viskip-requests.csv](viskip-requests.csv) contains measured gate counts. Raw traces remain in the source runs linked from run.json.\n')
        write(res/'statistics.json',result,exclusive=True)
        for name,data in [('metrics',metrics),('task-totals',task_rows),('viskip-requests',gates)]:
            with (res/(name+'.csv')).open('x') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        append_once(out/'README.md','[Results](results/README.md): all-outcome metrics, task totals, confidence intervals and ViSkip cycle counts. [Source snapshot](analysis-source.py) preserves the analysis code.')
        code=0
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=str(exc));traceback.print_exc()
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,
        results_path=str(out/'results/statistics.json'),**result))
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','execute'])
    parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare': prepare()
    else: sys.exit(execute(args.run_dir))
