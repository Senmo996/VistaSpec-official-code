#!/usr/bin/env python3
"""Compare successful versus all completed Agent trajectories without generation."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, archive, directory, digest, now, prepare_launcher, write
from scripts.success_subset.summarize_agent_results import METHODS, SOURCES, TERMINAL

TRACE_KEYS = ('status', 'content', 'reasoning', 'action', 'finish_reason',
              'completion_tokens', 'prompt_tokens')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def aggregate(entries, tasks):
    result = {}
    for method in METHODS:
        episodes = [entries[(method, task)]['summary'] for task in tasks]
        counts = Counter()
        times = Counter()
        for episode in episodes:
            counts.update(episode['metrics']['decode_counts'])
            times.update(episode['metrics']['timings'])
        tokens = sum(e['metrics']['completion_tokens'] for e in episodes)
        n = len(episodes)
        result[method] = {
            'tasks': n, 'successful_tasks': sum(e['success'] for e in episodes),
            'completion_tokens': tokens,
            'responses': sum(e['metrics']['responses'] for e in episodes),
            'termination_counts': dict(Counter(e['termination'] for e in episodes)),
            'timings_seconds': dict(times), 'decode_counts': dict(counts),
            'mean_model_seconds_per_task': times['model_seconds'] / n if n else None,
            'median_model_seconds_per_task': statistics.median(
                e['metrics']['timings']['model_seconds'] for e in episodes) if n else None,
            'mean_tokens_per_task': tokens / n if n else None,
            'model_tokens_per_second': tokens / times['model_seconds'] if tokens else None,
            'prefill_fraction_of_model_time': times['prefill_seconds'] / times['model_seconds'] if n else None,
            'acceptance_rate': counts['accepted_committed'] / counts['proposed_path_token_count']
                if counts['proposed_path_token_count'] else None,
            'mean_accepted_length': counts['accepted_committed'] / counts['verification_cycle_count']
                if counts['verification_cycle_count'] else None,
            'request_wall_seconds': sum(e['metrics']['request_wall_seconds'] for e in episodes),
            'episode_wall_seconds': sum(e['episode_wall_seconds'] for e in episodes),
        }
    for method in METHODS:
        row = result[method]
        for scope in ('model', 'decode'):
            seconds = row['timings_seconds'].get(scope + '_seconds', 0)
            row[scope + '_time_ratio_vs_ar'] = (
                result['ar']['timings_seconds'][scope + '_seconds'] / seconds if seconds else None)
    return result


def cohort(entries, tasks):
    success = [t for t in tasks if all(entries[(m, t)]['summary']['success'] for m in METHODS)]
    failure = [t for t in tasks if all(not entries[(m, t)]['summary']['success'] for m in METHODS)]
    all_metrics = aggregate(entries, tasks)
    success_metrics = aggregate(entries, success)
    return {
        'task_ids': tasks, 'successful_task_ids': success, 'failed_task_ids': failure,
        'all': all_metrics, 'success': success_metrics, 'failure': aggregate(entries, failure),
        'success_speedup_change_percent': {
            m: 100 * (success_metrics[m]['model_time_ratio_vs_ar'] /
                      all_metrics[m]['model_time_ratio_vs_ar'] - 1)
            for m in METHODS if success and tasks},
    }


def analyze_source(name, source, evidence):
    raw = (source / 'summary.json').read_bytes()
    source_summary = json.loads(raw)
    (evidence / (name + '-source-summary.json')).write_bytes(raw)
    segments = {k: v['target_split_layer'] for k, v in source_summary.get('per_execution_segment', {}).items()}
    configs = {}
    if name == 'alfworld':
        for method in METHODS:
            path = source / 'workers' / (method + '.json')
            configs[method] = json.loads(path.read_text())
        write(evidence / (name + '-worker-configs.json'), configs, exclusive=True)
    records, snapshots = {}, []
    for path in sorted((source / 'results/episodes').glob('*/*/episode-summary.json')):
        raw = path.read_bytes()
        episode = json.loads(raw)
        assert episode['run_type'] == 'formal'
        item = {'source': str(path), 'sha256': hashlib.sha256(raw).hexdigest(), 'summary': episode}
        snapshots.append(item)
        if episode['termination'] not in TERMINAL | {'environment_step_limit'}:
            continue
        method, task = episode['method'], episode['task_id']
        assert (method, task) not in records
        response_path = path.parent / 'responses.jsonl'
        raw = response_path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        # Check archived aggregates against their original measured responses.
        assert len(rows) == episode['metrics']['responses']
        assert sum(r.get('completion_tokens') or 0 for r in rows if r.get('measurement_valid')) == episode['metrics']['completion_tokens']
        assert math.isclose(sum(r.get('timings', {}).get('model_seconds', 0) for r in rows),
                            episode['metrics']['timings']['model_seconds'], rel_tol=1e-9, abs_tol=1e-6)
        item.update(response_path=str(response_path), response_sha256=hashlib.sha256(raw).hexdigest(),
                    trace_sha256=fingerprint([[r.get(k) for k in TRACE_KEYS] for r in rows]),
                    split_layers=[configs[method]['target_split_layer'] if configs else
                                  segments.get(r.get('execution_segment')) for r in rows])
        records[(method, task)] = item
    write(evidence / (name + '-episode-snapshots.json'), snapshots, exclusive=True)
    common = sorted({t for m, t in records if all((other, t) in records for other in METHODS)})
    matched = [t for t in common if len({records[(m, t)]['trace_sha256'] for m in METHODS}) == 1]
    matched_split = [t for t in matched if None not in records[('ar', t)]['split_layers'] and
                     all(records[(m, t)]['split_layers'] == records[('ar', t)]['split_layers'] for m in METHODS)]
    success_sets = {m: sorted(t for (method, t), item in records.items()
                             if method == m and item['summary']['success']) for m in METHODS}
    cohorts = {
        'common_completed': cohort(records, common),
        'matched_visible_trace': cohort(records, matched),
        'matched_visible_trace_and_split': cohort(records, matched_split),
    }
    for split in sorted({x for t in matched_split for x in records[('ar', t)]['split_layers']}):
        tasks = [t for t in matched_split if set(records[('ar', t)]['split_layers']) == {split}]
        cohorts['matched_fixed_split_' + str(split)] = cohort(records, tasks)
    for key, value in cohorts.items():
        if key != 'common_completed':
            assert len({v['completion_tokens'] for v in value['all'].values()}) == 1
    return {
        'source': str(source), 'source_state': source_summary['state'],
        'source_completed_episodes': source_summary['completed_episodes'],
        'completed_by_method': dict(Counter(m for m, _ in records)),
        'successful_task_ids_by_method': success_sets,
        'success_task_sets_identical': all(success_sets[m] == success_sets['ar'] for m in METHODS),
        'excluded_trace_mismatch_task_ids': sorted(set(common) - set(matched)),
        'excluded_split_mismatch_task_ids': sorted(set(matched) - set(matched_split)),
        'cohorts': cohorts,
    }


def prepare():
    out, run = archive('success-vs-all-performance', purpose='profile', run_type='debug')
    run.update(
        purpose='Compare successful versus all completed formal Agent trajectories on common tasks, with visible-trace and layer-placement sensitivity checks',
        sources={k: str(v) for k, v in SOURCES.items()},
        script_sha256=digest(__file__),
        dependencies_sha256={p: digest(ROOT / 'scripts' / p) for p in ('common/alfworld_runs.py', 'success_subset/summarize_agent_results.py')},
        budget={'source_episode_records': 600, 'gpu_count': 0, 'model_calls': 0, 'retries': 0},
        acceptance=['Source response counts, token counts and summed model timing match episode summaries',
                    'All methods use identical task IDs within each cohort; successful task sets are reported',
                    'Visible-trace matched cohorts have identical generated-token totals'],
        timing_scope='Ratios of summed AR/model or AR/decode seconds on identical task sets; loading and warmup excluded. Episode and request wall totals separately retained, not overall parallel elapsed time.',
        limitations=['Post-hoc descriptive debug analysis of formal source records, not new formal inference',
                     'Unfinished tasks excluded from all common cohorts; ALFWorld is provisional while source remains running',
                     'Matching visible output and per-response prompt/output counts does not prove token-ID equality',
                     'BALROG common_completed mixes layer placements and retries; prefer matched_visible_trace_and_split and fixed-split sensitivity cohorts',
                     'Successful-only selection changes task/output mix; subgroup differences are not causal estimates',
                     'Timing is from concurrently scheduled GPU pairs with possible host-load differences'])
    prepare_launcher(out, run, [sys.executable, '-B', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)])
    code = subprocess.run(['bash', str(out / 'launch.sh')], cwd=ROOT).returncode
    print(json.dumps({'run_dir': str(out), 'exit_code': code}, ensure_ascii=False))
    return code


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    result = {'run_tag': run['run_tag'], 'run_type': 'debug', 'recorded_at': now(),
              'check_passed': False, 'timing_scope': run['timing_scope'],
              'limitations': run['limitations'], 'logs': run['logs']}
    evidence = directory(out / 'results', '# Success versus all trajectory evidence\n\n'
                         'Source summary snapshots, original per-episode summaries and response-file hashes. '
                         'Original responses remain in the formal source runs. No subdirectories or generated trajectories.')
    code = 1
    try:
        result['benchmarks'] = {name: analyze_source(name, Path(source), evidence)
                                for name, source in run['sources'].items()}
        result.update(state='completed', check_passed=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        result.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    result.update(exit_code=code, finished_at=now())
    write(out / 'summary.json', result)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'execute'))
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare() if args.mode == 'prepare' else execute(args.run_dir))
