#!/usr/bin/env python3
"""Audit and resume a diagnosed BALROG screening failure with preserved rank order."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.stage2_recovery import PrefixReplay
from scripts.multimodal_transfer.screen_stage2_balrog import selected_prefix
from sdbench.stage2_balrog import run_episode


def recovery_inputs(previous):
    queue = json.loads((previous / 'queue.json').read_text())
    samples = json.loads((previous / 'candidates.json').read_text())
    prefixes, paths = {}, [previous / x for x in ('queue.json', 'candidates.json', 'run.json', 'worker.json', 'warmup.json')]
    for rank, group in queue['assigned'].items():
        if rank in queue['outcomes']:
            paths.append(Path(queue['outcomes'][rank]['episode']))
            continue
        episode = previous / 'episodes' / samples[int(rank)]['task_id']
        records = previous / 'results' / ('group' + str(group) + '.jsonl')
        prefixes[rank] = dict(episode=str(episode), records=str(records))
        paths += [records, episode / 'requests.jsonl', episode / 'events.jsonl', episode / 'summary.json']
        paths += list((episode / 'images').glob('*.png'))
    if not prefixes:
        raise ValueError('No interrupted candidate to recover')
    return queue, samples, prefixes, paths


def audit_execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, checked = 1, None, []
    try:
        for path, sha in {**run['source_hashes'], **run['input_hashes']}.items():
            if digest(ROOT / path) != sha:
                raise ValueError('Frozen recovery audit input/source changed')
        previous = Path(run['previous_run'])
        queue, samples, prefixes, _ = recovery_inputs(previous)
        for rank, result in queue['outcomes'].items():
            summary = json.loads(Path(result['episode']).read_text())
            if summary['termination'] in ('running', 'infrastructure_error') or summary['success'] != result['success']:
                raise ValueError('Inherited outcome is not a consistent terminal record')
            if summary['task_id'] != samples[int(rank)]['task_id']:
                raise ValueError('Inherited candidate identity mismatch')
        def no_model(request):
            raise AssertionError('CPU restoration audit must not request new model inference')
        for rank, prefix in prefixes.items():
            sample = samples[int(rank)]
            destination = out / 'episodes' / sample['task_id']
            replay = PrefixReplay(prefix['episode'], prefix['records'], no_model, destination)
            result = run_episode(sample=sample, infer=replay.infer, output_dir=destination,
                run_tag=out.name, run_type='smoke', method='hivis', max_turns=len(replay.events),
                max_new_tokens=8192, repeat_final_lines=True, progress=replay.progress)
            replay.annotate_summary()
            if replay.replayed != len(replay.events) or result['summary']['termination'] != 'turn_limit':
                raise ValueError('Restored prefix unexpectedly terminated')
            checked.append(dict(rank=int(rank), responses=replay.replayed, exact_request_event_restore=True,
                                next_request_id=replay.requests[-1]['request_id']))
        # Out-of-order success cannot freeze selection before a missing lower rank.
        if selected_prefix({'1': {'success': True}}, 1) is not None:
            raise ValueError('Rank-prefix selection changed')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, error=error, finished_at=now(), logs=run['logs'],
        checked_prefixes=checked, model_calls=0, inherited_outcomes=run['inherited_outcomes'],
        scope='Replay exact archived Qwen actions in a fresh environment; compare every input image/text and all event fields except CPU restore wall time.'))
    return code


def audit_prepare(previous):
    queue, _, prefixes, paths = recovery_inputs(previous)
    out, run = archive('smoke', 'balrog-screen-prefix-recovery', 'eval')
    directory(out / 'episodes', '# CPU replay\n\nFresh environment restoration; original model responses reused, no new inference.')
    run.update(purpose='Verify exact deterministic restoration of interrupted screening and retention of completed candidates',
        previous_run=str(previous), inherited_outcomes=len(queue['outcomes']), prefixes=prefixes,
        budget=dict(model_calls=0, gpu_count=0),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in
            [Path(__file__), ROOT / 'scripts/multimodal_transfer/screen_stage2_balrog.py', ROOT / 'scripts/multimodal_transfer/stage2_recovery.py',
             ROOT / 'sdbench/stage2_balrog.py', ROOT / 'sdbench/balrog_games.py']},
        input_hashes={str(p): digest(p) for p in paths})
    seal(out, run, [ROOT / 'envs/balrog-games/bin/python', '-B', '-u', __file__, 'audit-execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


def resume(previous, vision_check, prefix_check):
    old = json.loads((previous / 'run.json').read_text())
    queue, samples, prefixes, paths = recovery_inputs(previous)
    for check in (vision_check, prefix_check):
        record = json.loads((check / 'run.json').read_text())
        summary = json.loads((check / 'summary.json').read_text())
        status = Path(record['logs']['status']).read_text()
        if not summary.get('check_passed') or summary.get('exit_code') != 0 or 'exit_code=0' not in status:
            raise ValueError('Recovery smoke has not successfully exited: ' + str(check))
        for path, sha in record['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Recovery code changed after smoke: ' + path)
    if json.loads((prefix_check / 'run.json').read_text())['previous_run'] != str(previous):
        raise ValueError('Prefix smoke refers to a different prior run')
    out, run = archive('formal', 'balrog-hivis-vision-recovery-success100', 'eval')
    for name in ('episodes', 'results'):
        directory(out / name, '# ' + name + '\n\nContinuation evidence; original completed trajectories are referenced in queue.json and run.json.')
    for name in ('worker.json', 'candidates.json', 'warmup.json'):
        (out / name).write_bytes((previous / name).read_bytes())
    restored = deepcopy(queue)
    restored.update(fatal=[], pending_ranks=sorted(map(int, prefixes)), selected_ranks=selected_prefix(queue['outcomes'], 100))
    write(out / 'queue.json', restored, exclusive=True)
    for key in ('question', 'seed', 'candidate_policy', 'candidate_source', 'models', 'worker', 'gpu_pairs', 'reuse_resource_check'):
        run[key] = old[key]
    run.update(purpose='Continue HiViS BALROG screening after diagnosed multi-image eager-vision OOM; preserve completed results and restore interrupted prefix',
        prerequisites=old['prerequisites'] + [str(vision_check), str(prefix_check)], static_run=old['static_run'],
        resource_schedule='All four GPU pairs immediately after recovery checks. The original single-image static100 already exited0.',
        recovery=dict(previous_run=str(previous), inherited_outcomes=len(queue['outcomes']),
            inherited_successes=sum(v['success'] for v in queue['outcomes'].values()), prefixes=prefixes,
            diagnosed_retry=1, cause='Eager vision attention materialized cross-image masked entries',
            change='Encode each independent image in FP32; preserve complete history, order, context65535 and max_output8192',
            cost_policy='Inherited terminal episodes and reused response timings belong to the previous launch. New GPU timings live only in this run worker JSONL. Screening timing is not used as paired method performance.',
            static_reuse='Single-image original call unchanged; paired Agent replay must use the same updated backend for all three methods.'),
        budget=dict(old['budget'], automatic_retries=0, diagnosed_recovery_attempt=1),
        acceptance=old['acceptance'],
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in
            [ROOT / 'scripts/multimodal_transfer/screen_stage2_balrog.py', ROOT / 'scripts/multimodal_transfer/stage2_recovery.py', Path(__file__),
             ROOT / 'configs/balrog-easy-games.json', *(ROOT / 'sdbench').rglob('*.py')]},
        input_hashes={str(p): digest(p) for p in paths + [out / 'worker.json', out / 'candidates.json', out / 'warmup.json']})
    seal(out, run, [ROOT / 'envs/balrog-games/bin/python', '-B', '-u', ROOT / 'scripts/multimodal_transfer/screen_stage2_balrog.py', 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['audit-prepare', 'audit-execute', 'resume'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--previous-run', type=Path)
    p.add_argument('--vision-check', type=Path)
    p.add_argument('--prefix-check', type=Path)
    a = p.parse_args()
    if a.action == 'audit-prepare':
        audit_prepare(a.previous_run.absolute())
    elif a.action == 'audit-execute':
        raise SystemExit(audit_execute(a.run_dir))
    else:
        resume(a.previous_run.absolute(), a.vision_check.absolute(), a.prefix_check.absolute())
