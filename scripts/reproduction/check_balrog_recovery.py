#!/usr/bin/env python3
"""Replay archived game actions on CPU and verify exact pending observations."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from sdbench.balrog_formal import observation_signature
from sdbench.balrog_games import open_game
from sdbench.balrog_resume import restore_episode
from sdbench.formal_run import _signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_run.resolve()
    old = json.loads((source / 'run.json').read_text())
    state = json.loads((source / 'summary.json').read_text())
    if state.get('exit_code') in (0, None) or not Path(old['logs']['status']).is_file():
        raise ValueError('Source must be an archived failed campaign')
    samples = {s['task_id']: s for s in (json.loads(l) for l in (source / 'samples.jsonl').read_text().splitlines())}
    config = json.loads((source / 'config.json').read_text())
    pending = []
    for path in sorted((source / 'results/episodes').glob('*/*/episode-summary.json')):
        ep = json.loads(path.read_text())
        if ep['termination'] in ('infrastructure_error', 'interrupted', 'budget_exhausted'):
            pending.append((path.parent, ep))
    if len(pending) != state['started_episodes'] - state['completed_episodes']:
        raise ValueError('Source incomplete episode counts differ')
    tag = base.new_tag('balrog-recovery-state-check')
    out, launch_id, logs = base.create_archive(ROOT, 'smoke', tag)
    proof = base.evidence(ROOT)
    run = {'run_tag': tag, 'run_type': 'smoke', 'purpose': 'Restore archived unfinished environments without model calls',
           'command': [sys.executable, '-B', *sys.argv], 'source_run': str(source),
           'budget': {'episodes': len(pending), 'steps_per_episode': 64, 'model_calls': 0, 'gpu_count': 0, 'wall_seconds': 600},
           'logs': logs, 'launch_id': launch_id, **proof}
    base.write_json(out / 'run.json', run, exclusive=True)
    base.index_run(ROOT, out, 'smoke', logs)
    checks, code, error = [], 1, None
    with Path(logs['launcher']).open('x') as log, redirect_stdout(log), redirect_stderr(log):
        print(json.dumps(run), flush=True)
        try:
            with _signals(600):
                for path, ep in pending:
                    env, obs, metadata = open_game(ep['game'], seed=ep['seed'], max_steps=64, profiles_path=config['profiles_path'])
                    try:
                        sample = samples[ep['task_id']]
                        if metadata['max_steps'] != 64 or observation_signature(obs) != sample['initial_signature']:
                            raise ValueError('Initial state differs')
                        restored = restore_episode(path, sample=sample, config=config, method=ep['method'],
                            env=env, observation=obs, signature=observation_signature)
                        result = {'key': ep['method'] + '/' + ep['task_id'], 'restored_turns': restored['start_turn'],
                                  'replayed_actions': restored['steps'], 'passed': True}
                        checks.append(result)
                        print(json.dumps(result), flush=True)
                    finally:
                        env.close()
                if base.evidence(ROOT) != proof:
                    raise ValueError('Code or environment changed during recovery validation')
            code = 0
        except BaseException as exc:
            error = {'type': type(exc).__name__, 'message': str(exc)}
            traceback.print_exc()
    summary = {'run_tag': tag, 'run_type': 'smoke', 'source_run': str(source),
        'source_summary_sha256': base.sha256(source / 'summary.json'), 'check_passed': code == 0,
        'exit_code': code, 'checks': checks, 'error': error, 'logs': logs, 'finished_at': base.now().isoformat(), **proof}
    base.write_json(out / 'summary.json', summary, exclusive=True)
    with Path(logs['status']).open('x') as handle:
        handle.write(f'exit_code={code}\nfinished_at={summary["finished_at"]}\n')
    print(json.dumps({'run_dir': str(out), 'exit_code': code, 'checks': checks, 'error': error}), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
