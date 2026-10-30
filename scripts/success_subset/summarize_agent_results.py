#!/usr/bin/env python3
"""Archive an interim read-only audit of BALROG and ALFWorld formal results."""
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, archive, directory, digest, prepare_launcher, write

METHODS = ('ar', 'eagle3', 'dflash')
TERMINAL = {'environment_terminated', 'output_token_limit', 'context_token_limit', 'turn_limit', 'model_error'}
SOURCES = {
    'balrog': ROOT / 'outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21',
    'alfworld': ROOT / 'outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df',
}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def prepare():
    out, run = archive('balrog-alfworld-interim-audit', purpose='profile', run_type='debug')
    run.update(purpose='Audit formal completion and outcomes; estimate interim ALFWorld matched-trace model timing without mixing unfinished work',
        sources={k: str(v) for k, v in SOURCES.items()}, script_sha256=digest(__file__),
        budget={'source_episode_records': 600, 'alfworld_comparison_tasks': 100, 'model_calls': 0, 'gpu_count': 0, 'retries': 0},
        acceptance=['Archived source summaries match counted per-episode outcomes',
                    'Timing comparison uses the same completed task set and records excluded mismatches'],
        limitations=['Interim diagnostic analysis, not the final performance report',
                     'Visible reasoning/final text, action, stop reason and token-count equality does not prove token-ID equality',
                     'Concurrent GPU pairs and host load can affect observed timings; BALROG spans placement/recovery segments'])
    prepare_launcher(out, run, [sys.executable, '-B', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)])
    code = subprocess.run(['bash', str(out / 'launch.sh')], cwd=ROOT).returncode
    print(json.dumps({'run_dir': str(out), 'exit_code': code}, ensure_ascii=False))
    return code


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    result = {'run_tag': run['run_tag'], 'run_type': 'debug', 'check_passed': False, 'sources': run['sources'],
              'recorded_at': now(), 'logs': run['logs'], 'limitations': run['limitations']}
    snapshots = directory(out / 'results', '# Interim audit evidence\n\nSource summaries and per-episode metadata are snapshots; original trajectories remain in the source formal runs. No model generation occurs here.')
    code = 1
    try:
        entries = {}
        result['outcomes'] = {}
        for name, source in run['sources'].items():
            source = Path(source)
            raw = (source / 'summary.json').read_bytes()
            source_summary = json.loads(raw)
            (snapshots / (name + '-source-summary.json')).write_bytes(raw)
            records = {}
            saved = []
            for p in sorted((source / 'results/episodes').glob('*/*/episode-summary.json')):
                raw = p.read_bytes()
                value = json.loads(raw)
                key = (value['method'], value['task_id'])
                if key in records or value['run_type'] != 'formal':
                    raise ValueError('Duplicate or non-formal episode')
                records[key] = (value, p.parent)
                saved.append({'source': str(p), 'sha256': hashlib.sha256(raw).hexdigest(), 'summary': value})
            entries[name] = records
            write(snapshots / (name + '-episode-snapshots.json'), saved, exclusive=True)
            outcome = {}
            for method in METHODS:
                done = [v for (m, _), (v, _) in records.items() if m == method and v['termination'] in TERMINAL]
                outcome[method] = {'completed': len(done), 'successful': sum(v['success'] for v in done),
                    'termination_counts': dict(Counter(v['termination'] for v in done))}
            result['outcomes'][name] = outcome
            if source_summary['state'] == 'completed':
                assert sum(v['completed'] for v in outcome.values()) == source_summary['completed_episodes'] == 300
        alf = entries['alfworld']
        common = sorted({t for m, t in alf if all((x, t) in alf and alf[(x, t)][0]['termination'] in TERMINAL for x in METHODS)})
        same, mismatches = [], []
        for task in common:
            signatures, actions, files = {}, {}, {}
            for method in METHODS:
                path = alf[(method, task)][1] / 'responses.jsonl'
                raw = path.read_bytes()
                rows = [json.loads(line) for line in raw.splitlines()]
                visible = [[r.get(k) for k in ('content', 'reasoning', 'action', 'finish_reason', 'completion_tokens')] for r in rows]
                signatures[method] = hashlib.sha256(json.dumps(visible, sort_keys=True).encode()).hexdigest()
                actions[method] = [r.get('action') for r in rows]
                files[method] = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}
            if len(set(signatures.values())) == 1:
                same.append({'task_id': task, 'sources': files})
            else:
                mismatches.append({'task_id': task, 'signatures': signatures, 'sources': files,
                    'same_actions': actions['ar'] == actions['eagle3'] == actions['dflash'],
                    'completion_tokens': {m: alf[(m, task)][0]['metrics']['completion_tokens'] for m in METHODS}})
        timing = {}
        for method in METHODS:
            values = [alf[(method, s['task_id'])][0] for s in same]
            timing[method] = {'tasks': len(values), 'completion_tokens': sum(e['metrics']['completion_tokens'] for e in values),
                'model_seconds': sum(e['metrics']['timings']['model_seconds'] for e in values),
                'decode_seconds': sum(e['metrics']['timings']['decode_seconds'] for e in values),
                'episode_wall_seconds': sum(e['episode_wall_seconds'] for e in values)}
        for method in METHODS:
            timing[method]['model_time_ratio_vs_ar'] = timing['ar']['model_seconds'] / timing[method]['model_seconds']
        assert len({v['completion_tokens'] for v in timing.values()}) == 1
        result['alfworld_comparison'] = {'common_completed_tasks': len(common), 'same_visible_trace_tasks': len(same),
            'mismatches': mismatches, 'timing': timing, 'cohort': 'Completed tasks with identical visible reasoning/final output, actions, stop reasons and per-response token counts; incomplete and mismatched tasks excluded'}
        write(snapshots / 'matched-task-sources.json', same, exclusive=True)
        result.update(check_passed=True, state='completed')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        result.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    result.update(exit_code=code, finished_at=now())
    write(out / 'summary.json', result)
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'execute'])
    p.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    raise SystemExit(prepare() if a.mode == 'prepare' else execute(a.run_dir))
