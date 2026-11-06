#!/usr/bin/env python3
"""Extend the existing 72 cached BALROG failures to 100 using AR and HiViS only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.stage2_history import compare_measurements, metric_matrix
from scripts.multimodal_transfer import prepare_stage2_history, run_stage2_history

TOPIC = ROOT / 'outputs/experiments'
OLD = TOPIC / 'formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9'
SOURCE = run_stage2_history.SCREEN
DEV_DATA = TOPIC / 'smoke/multimodal-agent-transfer/20261029-091713-balrog-history-inputs-development-42e54c'
METHODS = ('ar', 'hivis')


def read(path):
    return json.loads(Path(path).read_text())


def passed(path):
    r, s = read(path / 'run.json'), read(path / 'summary.json')
    if s.get('exit_code') != 0 or not s.get('check_passed') or 'exit_code=0\n' not in Path(r['logs']['status']).read_text():
        raise ValueError('Required run did not finish successfully: ' + str(path))
    return s


def select_extra(old_tasks, candidates, outcomes, summaries, target=28):
    """Select by frozen rank, excluding old identities; never inspect SD performance."""
    old_ids = {t['task_id'] for t in old_tasks}
    old_keys = {(t['game'], t['seed']) for t in old_tasks}
    eligible, seen_ids, seen_keys = [], set(), set()
    for sample in sorted(candidates, key=lambda s: s['rank']):
        key = (sample['game'], sample['seed'])
        if sample['task_id'] in old_ids or key in old_keys:
            continue
        outcome = outcomes.get(str(sample['rank']))
        if outcome is None:
            continue
        summary = summaries[str(sample['rank'])]
        if summary['task_id'] != sample['task_id'] or summary.get('run_type') != 'formal':
            raise ValueError('Candidate outcome identity/type mismatch')
        if summary['success'] or summary['model_turns'] != 64 or summary['termination'] not in ('environment_limit', 'turn_limit'):
            continue
        if sample['task_id'] in seen_ids or key in seen_keys:
            raise ValueError('Duplicate candidate identity')
        seen_ids.add(sample['task_id'])
        seen_keys.add(key)
        eligible.append(sample)
    if len(eligible) < target:
        raise ValueError(f'Only {len(eligible)} eligible distinct failures for target {target}')
    return eligible[:target], eligible


def cpu(out):
    run = read(out / 'run.json')
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
        ['tests.test_stage2_history', 'tests.test_cached_failure_extension']))
    code = int(not result.wasSuccessful() or bool(result.skipped))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', exit_code=code,
        check_passed=code == 0, state='completed' if code == 0 else 'failed', finished_at=now(),
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        skipped=len(result.skipped), logs=run['logs'], gpu_calls=0))
    return code


def run_child(parent, name, child):
    run = read(child / 'run.json')
    write(parent / 'results' / (name + '.json'), dict(run_dir=str(child), logs=run['logs'], started_at=now()), exclusive=True)
    print(json.dumps(dict(stage=name, run_dir=str(child), logs=run['logs'])), flush=True)
    subprocess.run(['bash', str(child / 'launch.sh')], cwd=ROOT, check=True)
    return passed(child)


def augmented_metrics(rows):
    metrics = metric_matrix(rows, ('full_history',), METHODS)['full_history']
    for method in METHODS:
        entry = metrics[method]
        seconds = entry['timing_seconds']['decode_seconds']
        cycles = entry['decode_counts'].get('verification_cycle_count', 0)
        entry['decode_tokens_per_second'] = entry['output_tokens'] / seconds if seconds else None
        entry['decode_ms_per_verification_cycle'] = 1000 * seconds / cycles if cycles else None
    return metrics


def combine(out, run, extra):
    sources = [('original_gemma_selected_72', Path(run['base_run']), set(run['base_task_ids'])),
               ('additional_candidate_failures_28', extra, {t['task_id'] for t in read(out / 'results/selection.json')['tasks']})]
    rows, receipts, strata = [], [], {}
    old_config = read(Path(run['base_run']) / 'run.json')
    new_config = read(extra / 'run.json')
    if old_config['gpu_pairs'] != new_config['gpu_pairs'] or any(
            old_config['workers'][m] != new_config['workers'][m] for m in METHODS):
        raise ValueError('Old/new paired GPU or worker settings differ')
    for stratum, source, chosen in sources:
        passed(source)
        strata[stratum] = sorted(chosen)
        for path in sorted((source / 'results').glob('group?-measurements.jsonl')):
            receipts.append(dict(path=str(path), sha256=digest(path)))
            for line in path.open():
                row = json.loads(line)
                if row['method'] not in METHODS or row['task_id'] not in chosen:
                    continue
                if row['condition'] != 'full_history' or row['source_success'] or not row['source_output_exact']:
                    raise ValueError('Invalid combined failure measurement')
                if not row['cross_turn_cache']['enabled']:
                    raise ValueError('Missing cross-turn cache')
                row.update(measurement_run=str(source), selection_stratum=stratum)
                rows.append(row)
    expected = {(t, m, turn) for ids in strata.values() for t in ids for m in METHODS for turn in range(64)}
    actual = {(r['task_id'], r['method'], r['turn']) for r in rows}
    if len(expected) != 12800 or actual != expected or len(rows) != len(expected):
        raise ValueError('Combined 100 x 64 x 2 matrix incomplete or duplicated')
    lookup = {(r['task_id'], r['turn'], r['method']): r for r in rows}
    for task, method, turn in expected:
        if method == 'hivis' and not compare_measurements(lookup[task, turn, 'ar'], lookup[task, turn, method])['matched']:
            raise ValueError('Combined paired outputs/inputs differ')
    with (out / 'results/measurements.jsonl').open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    cohorts = {'all100': rows, **{name: [r for r in rows if r['selection_stratum'] == name] for name in strata}}
    bins = {name: [dict(first_turn=start + 1, last_turn=start + 8, metrics=augmented_metrics(
        [r for r in selected if start <= r['turn'] < start + 8])) for start in range(0, 64, 8)]
        for name, selected in cohorts.items()}
    write(out / 'results/turn-bins.json', bins, exclusive=True)
    write(out / 'results/source-receipts.json', receipts, exclusive=True)
    write(out / 'results/cohorts.json', dict(task_ids=strata,
        metrics={k: augmented_metrics(v) for k, v in cohorts.items()},
        per_game={game: augmented_metrics([r for r in rows if r['game'] == game]) for game in sorted({r['game'] for r in rows})}), exclusive=True)
    return dict(completed_tasks=100, reused_tasks=72, newly_measured_tasks=28, completed_responses=12800,
        newly_measured_responses=3584, paired_output_checks=6400, methods=list(METHODS),
        metrics=augmented_metrics(rows), raw_results=str(out / 'results/measurements.jsonl'),
        source_runs=[str(s[1]) for s in sources],
        statistics='Cumulative tokens / cumulative seconds; accepted committed draft tokens / verification cycles. All 64 turns included; original and additional selection strata reported separately.',
        limitations='Outcome-conditioned long-failure cohort; not an unfiltered BALROG success-rate estimate. Original72 were Gemma-success-selected; extra28 were next candidates without that filter. Frozen original Qwen trajectories, not fresh independent agent rollouts. Old/new timings are separate measurement sessions.')


def execute(out):
    run = read(out / 'run.json')
    code, error, result = 1, None, {}
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Extension code changed: ' + path)
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Extension input changed: ' + path)
        passed(Path(run['base_run']))
        check, check_run = archive('smoke', 'balrog-failure-extension-cpu')
        check_run.update(purpose='Verify paired replay aggregation and rank-stable failure selection with excluded existing identities',
            source_hashes=run['source_hashes'], budget=dict(gpu_count=0, model_calls=0))
        seal(check, check_run, [sys.executable, '-B', '-u', __file__, 'cpu', '--run-dir', check])
        run_child(out, 'cpu-check', check)
        data = prepare_stage2_history.prepare(Path(run['screen_run']), False, out / 'results/selection.json', start=False)
        smoke = run_stage2_history.prepare('smoke', DEV_DATA, check, cross_turn_cache=True, methods=METHODS, start=False)
        write(out / 'live.json', dict(at=now(), stage='validating_data_and_two_method_gpu_runner', data_run=str(data), gpu_smoke=str(smoke)))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_child, out, name, path) for name, path in [('data-check', data), ('gpu-check', smoke)]]
            for future in futures:
                future.result()
        extra = run_stage2_history.prepare('formal', data, check, smoke, True, METHODS, start=False)
        write(out / 'live.json', dict(at=now(), stage='measuring_28_extra_failures', formal_run=str(extra),
            progress=str(extra / 'live.json'), completed_base_tasks=72, target_tasks=100, expected_new_responses=3584))
        run_child(out, 'formal-extension', extra)
        result = combine(out, run, extra)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='formal', state='completed' if code == 0 else 'failed',
        exit_code=code, check_passed=code == 0, finished_at=now(), logs=run['logs'], error=error, **result))
    write(out / 'live.json', dict(at=now(), stage='completed' if code == 0 else 'failed', error=error,
        completed_tasks=result.get('completed_tasks'), new_completed_responses=result.get('newly_measured_responses')))
    return code


def prepare():
    passed(OLD)
    base_manifest = Path(read(OLD / 'run.json')['manifest'])
    old_tasks = read(base_manifest)['tasks']
    base = [t for t in old_tasks if not t['source_success'] and t['turns'] == 64]
    if len(base) != 72:
        raise ValueError('Expected 72 existing long failures')
    queue, candidates = read(SOURCE / 'queue.json'), read(SOURCE / 'candidates.json')
    summaries = {rank: read(o['episode']) for rank, o in queue['outcomes'].items()}
    selected, eligible = select_extra(old_tasks, candidates, queue['outcomes'], summaries)
    out, run = archive('formal', 'balrog-cached-failure100-extension')
    directory(out / 'results', '# Failure cohort extension\n\nSelection fixes the additional28 task identities before inference. Child run pointers link independent CPU/data/GPU smoke and formal28 measurements. After completion, measurements.jsonl combines original72 and additional28 for AR/HiViS; cohorts and turn-bins preserve both selection strata. Add derived comparisons here without editing source results.')
    selection = dict(created_at=now(), source_run=str(SOURCE), eligible_count=len(eligible), tasks=selected,
        excluded_task_ids=[t['task_id'] for t in old_tasks], eligible_ranks=[t['rank'] for t in eligible],
        criterion='First28 distinct naturally failed 64-turn formal Qwen/HiViS trajectories in original candidate-rank order, excluding all original100 task IDs and game/seed identities. No throughput, acceptance or output-length filtering. Additional tasks do not require Gemma success.',
        game_counts=dict(Counter(t['game'] for t in selected)))
    write(out / 'results/selection.json', selection, exclusive=True)
    source_paths = [Path(__file__), ROOT / 'scripts/multimodal_transfer/run_stage2_history.py',
        ROOT / 'scripts/multimodal_transfer/prepare_stage2_history.py', ROOT / 'scripts/multimodal_transfer/stage2_history.py',
        ROOT / 'tests/test_stage2_history.py', ROOT / 'tests/test_cached_failure_extension.py']
    inputs = [base_manifest, OLD / 'summary.json', SOURCE / 'queue.json', SOURCE / 'candidates.json', out / 'results/selection.json']
    run.update(purpose='Complete 100 long failed BALROG trajectories by reusing measured72 and adding28 paired full-history cached AR/HiViS tasks',
        question='Do within-trajectory decode throughput, acceptance and AR-relative speed trends persist across 100 complete64-turn failures?',
        base_run=str(OLD), base_manifest=str(base_manifest), base_task_ids=[t['task_id'] for t in base], screen_run=str(SOURCE),
        methods=list(METHODS), selection=selection['criterion'],
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        input_hashes={str(p): digest(p) for p in inputs},
        budget=dict(gpu_count=8, parallel_pairs=4, reused_tasks=72, new_tasks=28, total_tasks=100,
            formal_measured_responses=3584, smoke_measured_responses=20, smoke_cache_check_responses=60,
            smoke_warmups=16, formal_warmups=16, precision='float32', max_context_tokens=65535,
            max_new_tokens=8192, max_turns=64, wall_clock_limit=None, formal_request_timeout=None,
            maximum_worker_restarts=3, retries_per_failed_request=1),
        acceptance='Separate finite CPU/data/GPU checks pass before formal inference; 3584 new source-exact and pair-exact responses, real cache reuse and successful exits. Combined matrix exactly100 tasks x64 turns x2methods with paired timing on the same physical pair. No ViSkip measurement.')
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                         eligible_tasks=len(eligible), selected_ranks=[t['rank'] for t in selected])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute', 'cpu'])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare() if args.action == 'prepare' else (cpu(args.run_dir) if args.action == 'cpu' else execute(args.run_dir)))
