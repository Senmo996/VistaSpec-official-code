#!/usr/bin/env python3
"""Frozen, read-only success/failure analysis of HiViS screening, not AR speedup."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, write
from scripts.multimodal_transfer.stage2_runs import archive, launch, seal
from sdbench.metrics import summarize_cycles

COUNT_KEYS = ('cycle_count', 'verification_cycle_count', 'proposal_count',
              'proposed_path_token_count', 'accepted_committed', 'accepted_verified', 'committed_token_count')
SUM_KEYS = ('output_tokens', 'input_tokens', 'image_count', 'visual_tokens', 'prefill_seconds',
            'decode_seconds', 'request_seconds', 'draft_seconds', 'verify_seconds', *COUNT_KEYS)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def aggregate(rows):
    totals = {k: math.fsum(r[k] for r in rows) for k in SUM_KEYS}
    n = len(rows)
    tasks = len({r['task_id'] for r in rows})
    model = totals['prefill_seconds'] + totals['decode_seconds']
    def ratio(a, b):
        return a / b if b else None
    return dict(tasks=tasks, responses=n, totals=totals, model_seconds=model,
        mean_turns_per_task=ratio(n, tasks), mean_output_tokens=ratio(totals['output_tokens'], n),
        median_output_tokens=statistics.median(r['output_tokens'] for r in rows) if rows else None,
        mean_input_tokens=ratio(totals['input_tokens'], n), mean_images=ratio(totals['image_count'], n),
        acceptance_rate=ratio(totals['accepted_committed'], totals['proposed_path_token_count']),
        mean_accepted_length=ratio(totals['accepted_committed'], totals['verification_cycle_count']),
        mean_committed_length=ratio(totals['committed_token_count'], totals['cycle_count']),
        tree_node_utilization=ratio(totals['accepted_committed'], totals['proposal_count']),
        decode_tokens_per_second=ratio(totals['output_tokens'], totals['decode_seconds']),
        model_tokens_per_second=ratio(totals['output_tokens'], model),
        prefill_fraction=ratio(totals['prefill_seconds'], model),
        mean_prefill_seconds=ratio(totals['prefill_seconds'], n), mean_decode_seconds=ratio(totals['decode_seconds'], n),
        mean_model_seconds=ratio(model, n), mean_model_seconds_per_task=ratio(model, tasks),
        mean_draft_seconds_per_cycle=ratio(totals['draft_seconds'], totals['verification_cycle_count']),
        mean_verify_seconds_per_cycle=ratio(totals['verify_seconds'], totals['verification_cycle_count']),
        speedup_vs_ar=None)


def groups(rows):
    return {name: aggregate([r for r in rows if r['success'] == success])
            for name, success in [('success', True), ('failure', False)]}


def bin_value(value, boundaries):
    lower = 0
    for upper in boundaries:
        if value <= upper:
            return str(lower) + '-' + str(upper)
        lower = upper + 1
    return str(lower) + '+'


def bootstrap(rows, seed=20261029, repetitions=2000):
    """Resample whole tasks, preserving all within-task dependent responses."""
    rng = random.Random(seed)
    task_totals = defaultdict(Counter)
    labels = {}
    for r in rows:
        task_totals[r['task_id']].update({k: r[k] for k in SUM_KEYS})
        labels[r['task_id']] = r['success']
    strata = {flag: [dict(v) for task, v in task_totals.items() if labels[task] == flag] for flag in (True, False)}
    values = defaultdict(list)
    for _ in range(repetitions):
        samples = {}
        for flag, tasks in strata.items():
            chosen = [tasks[rng.randrange(len(tasks))] for _ in tasks]
            total = {k: math.fsum(t[k] for t in chosen) for k in ('output_tokens', 'prefill_seconds', 'decode_seconds',
                'accepted_committed', 'proposed_path_token_count', 'verification_cycle_count')}
            samples[flag] = dict(
                acceptance=total['accepted_committed'] / total['proposed_path_token_count'],
                length=total['accepted_committed'] / total['verification_cycle_count'],
                decode_tps=total['output_tokens'] / total['decode_seconds'],
                model_tps=total['output_tokens'] / (total['prefill_seconds'] + total['decode_seconds']))
        for k in samples[True]:
            values[k + '_failure_minus_success'].append(samples[False][k] - samples[True][k])
    return dict(unit='task', seed=seed, repetitions=repetitions, percentile_95_ci={
        k: [sorted(v)[int(.025 * (repetitions - 1))], sorted(v)[int(.975 * (repetitions - 1))]]
        for k, v in values.items()}, note='Exploratory unadjusted group differences, not causal or paired AR/SD effects.')


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        for p, sha in run['source_hashes'].items():
            if digest(ROOT / p) != sha:
                raise ValueError('Analysis source changed')
        for p, sha in run['input_hashes'].items():
            if digest(p) != sha:
                raise ValueError('Frozen input changed')
        queue = json.loads((out / 'inputs/queue.json').read_text())
        samples = json.loads((out / 'inputs/candidates.json').read_text())
        tasks = {v['task_id']: dict(v, rank=int(rank), game=samples[int(rank)]['game'])
                 for rank, v in queue['outcomes'].items()}
        expected, episode_snapshots = {}, []
        for task, label in tasks.items():
            path = Path(label['episode'])
            episode = json.loads(path.read_text())
            events_path = path.parent / 'events.jsonl'
            events = list(map(json.loads, events_path.read_text().splitlines()))
            if episode['success'] != label['success'] or len(events) != episode['model_turns']:
                raise ValueError('Incomplete terminal episode: ' + task)
            for event in events:
                expected[event['request_id']] = event
            episode_snapshots.append(dict(path=str(path), sha256=digest(path), summary=episode,
                events_path=str(events_path), events_sha256=digest(events_path)))
        write(out / 'results/episode-snapshots.json', episode_snapshots, exclusive=True)
        rows, found, receipts = [], set(), []
        excluded = Counter()
        with (out / 'results/responses.jsonl').open('x') as dest:
            for source in run['raw_prefixes']:
                p = Path(source['path'])
                if (p.stat().st_dev, p.stat().st_ino) != (source['device'], source['inode']):
                    raise ValueError('Raw response file replaced')
                hashed, consumed, line_count = hashlib.sha256(), 0, 0
                with p.open('rb') as stream:
                    while consumed < source['bytes_at_snapshot']:
                        line = stream.readline(source['bytes_at_snapshot'] - consumed)
                        if not line.endswith(b'\n'):
                            excluded['incomplete_trailing_line'] += 1
                            break
                        offset = consumed
                        consumed += len(line)
                        hashed.update(line)
                        line_count += 1
                        record = json.loads(line)
                        response = record['response']
                        rid = response['request_id']
                        if rid not in expected:
                            excluded['warmup_or_unfinished_task_responses'] += 1
                            continue
                        if response['status'] != 'ok':
                            excluded['failed_infrastructure_attempt'] += 1
                            continue
                        if rid in found:
                            raise ValueError('Duplicate completed response: ' + rid)
                        event = expected[rid]
                        if (len(response['output_token_ids']) != event['output_tokens']
                                or response['output_text'] != event['output_text']
                                or response['stop_reason'] != event['stop_reason']):
                            raise ValueError('Response and environment event disagree: ' + rid)
                        if [t for cycle in record['cycles'] for t in cycle['committed_token_ids']] != response['output_token_ids']:
                            raise ValueError('Cycle committed tokens differ from response')
                        metrics = summarize_cycles(record['cycles'])
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)):
                                if not math.isclose(value, response['metrics'][key], rel_tol=1e-9, abs_tol=1e-8):
                                    raise ValueError('Cycle aggregate mismatch: ' + rid + ':' + key)
                        task = response['request']['task_id']
                        label = tasks[task]
                        inp = response['metadata']['input']
                        tm = response['timings']
                        row = dict(request_id=rid, task_id=task, rank=label['rank'], game=label['game'],
                            success=label['success'], termination=label['termination'], turn=response['request']['turn_id'],
                            source_run=source['run_tag'], source_file=str(p), byte_offset=offset, raw_line_sha256=hashlib.sha256(line).hexdigest(),
                            output_tokens=len(response['output_token_ids']), input_tokens=inp['input_token_count'],
                            image_count=inp['image_count'], visual_tokens=inp['visual_token_count'],
                            prefill_seconds=tm['prefill_seconds'], decode_seconds=tm['decode_seconds'],
                            request_seconds=tm['total_seconds'], draft_seconds=metrics['draft_seconds'], verify_seconds=metrics['verify_seconds'],
                            **{k: metrics[k] for k in COUNT_KEYS})
                        rows.append(row)
                        found.add(rid)
                        dest.write(json.dumps(row) + '\n')
                receipts.append(dict(source, consumed_complete_line_bytes=consumed, prefix_sha256=hashed.hexdigest(), complete_lines=line_count))
        if found != set(expected):
            raise ValueError('Missing terminal-episode responses: ' + str(len(set(expected) - found)))
        write(out / 'results/raw-prefix-receipts.json', receipts, exclusive=True)
        sources_by_task = defaultdict(set)
        for r in rows:
            sources_by_task[r['task_id']].add(r['source_run'])
        primary = [r for r in rows if sources_by_task[r['task_id']] == {run['current_run_tag']}]
        by_game = {game: groups([r for r in primary if r['game'] == game]) for game in sorted({r['game'] for r in primary})}
        strata = defaultdict(list)
        for r in primary:
            key = (r['game'], bin_value(r['input_tokens'], [1024, 4096, 8192, 16384, 32768]),
                   bin_value(r['output_tokens'], [64, 128, 256]))
            strata[key].append(r)
        stratified = [dict(game=k[0], input_bin=k[1], output_bin=k[2], cohorts=groups(v)) for k, v in sorted(strata.items())]
        write(out / 'results/strata.json', stratified, exclusive=True)
        result = dict(snapshot_at=run['snapshot_at'], completed_tasks=len(tasks),
            successful_tasks=sum(t['success'] for t in tasks.values()), failed_tasks=sum(not t['success'] for t in tasks.values()),
            verified_responses=len(rows), excluded=dict(excluded), termination_counts=dict(Counter(t['termination'] for t in tasks.values())),
            all_implementations_descriptive_only=groups(rows), primary_same_implementation=groups(primary),
            excluded_old_or_mixed_implementation_tasks=sorted(t for t in tasks if sources_by_task[t] != {run['current_run_tag']}),
            primary_without_token_limit=groups([r for r in primary if r['termination'] != 'token_limit']),
            primary_first_turn=groups([r for r in primary if r['turn'] == 0]),
            primary_by_game=by_game, bootstrap=bootstrap(primary),
            limitations=['Only HiViS screening is available: no paired AR/HiViS speedup can be computed.',
                'Success-conditioned exploratory comparison; prompt length, game, image count, generation length and execution order differ.',
                'Primary timings use only fully post-fix tasks; inherited and mixed-implementation tasks are separately retained.',
                'All completed task failures retained; running tasks, warmups and failed infrastructure attempts excluded.',
                'Output-token throughput includes the root token whose selection occurs during prefill; use the same accounting in both groups.'],
            metric_definitions=dict(acceptance_rate='sum accepted_committed / sum proposed_path_token_count; chosen tree paths, not all nodes',
                mean_accepted_length='accepted_committed / verification_cycle_count; excludes root/bonus/correction tokens',
                mean_committed_length='all committed output tokens / cycle_count; includes root/bonus/correction tokens',
                model_seconds='prefill_seconds + decode_seconds; loading and warmup excluded',
                throughput='total output token count / sum time, not mean of per-response ratios'))
        write(out / 'results/comparison.json', result, exclusive=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='debug', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
        completed_tasks=result.get('completed_tasks'), verified_responses=result.get('verified_responses'),
        primary_same_implementation=result.get('primary_same_implementation'),
        results=str(out / 'results/comparison.json'), inference_calls=0, gpu_count=0,
        scope='Interim descriptive comparison of completed formal screening trajectories; not a new formal performance experiment.'))
    return code


def prepare(current):
    source = json.loads((current / 'run.json').read_text())
    previous = Path(source['recovery']['previous_run'])
    out, run = archive('debug', 'hivis-success-failure-performance', 'eval')
    for name in ('inputs', 'results'):
        directory(out / name, '# ' + name + '\n\nFrozen screening labels, response-level extracted counts, prefix hashes and group comparisons; original raw data stay in source runs.')
    for name in ('queue.json', 'candidates.json'):
        (out / 'inputs' / name).write_bytes((current / name).read_bytes())
    raw = []
    for parent in (previous, current):
        for p in sorted((parent / 'results').glob('group?.jsonl')):
            info = p.stat()
            raw.append(dict(path=str(p), run_tag=parent.name, device=info.st_dev, inode=info.st_ino, bytes_at_snapshot=info.st_size))
    run.update(purpose='Compare successful and failed HiViS BALROG screening tasks using frozen outcomes and measured decode traces',
        snapshot_at=now(), current_run_tag=current.name, source_runs=[str(previous), str(current)], raw_prefixes=raw,
        question='How do acceptance, accepted length, prefill/decode cost and output throughput differ with task outcome?',
        budget=dict(inference_calls=0, gpu_count=0, bootstrap_repetitions=2000, seed=20261029),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'sdbench/metrics.py', ROOT / 'sdbench/contracts.py']},
        input_hashes={str(p): digest(p) for p in (out / 'inputs').glob('*.json')},
        acceptance='Every frozen terminal event matched to one successful measured response; cycle totals checked; timing versions separate; no claimed AR speedup.')
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--current-run', type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(a.current_run.absolute()) if a.action == 'prepare' else execute(a.run_dir))
