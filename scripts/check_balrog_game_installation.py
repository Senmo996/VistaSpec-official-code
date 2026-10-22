#!/usr/bin/env python3
"""CPU-only deployment check: reset, images and at most two manual actions."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sdbench.balrog_games import game_profiles, open_game


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--games', nargs='+', help='Only these profiles after a diagnosed installation failure')
    parser.add_argument('--attempt', default='environment-check')
    args = parser.parse_args()
    run = json.loads((args.run_dir / 'run.json').read_text())
    if run['run_type'] != 'smoke' or run['budget']['model_calls'] != 0:
        raise ValueError('Expected CPU-only deployment run')
    if Path(args.attempt).name != args.attempt or args.attempt in ('.', '..'):
        raise ValueError('attempt must be a single directory name')
    profiles = game_profiles()
    if args.games:
        known = {p['key'] for p in profiles}
        if len(set(args.games)) != len(args.games) or not set(args.games) <= known:
            raise ValueError('Unknown or duplicate profile')
        profiles = [p for p in profiles if p['key'] in args.games]
    output = args.run_dir / 'results' / args.attempt
    output.mkdir(exist_ok=False)
    (output / 'README.md').write_text('# Environment deployment checks\n\nOne directory per named profile, containing screenshots and reset/action records. No model calls.\n')
    results = []
    for profile in profiles:
        target = output / profile['key']
        target.mkdir()
        (target / 'README.md').write_text('# ' + profile['key'] + '\n\nobservation-NNN.png and record.json store CPU-only reset/step evidence; no subdirectories.\n')
        record = {'key': profile['key'], 'seed': 42, 'status': 'failed', 'observations': [], 'steps': []}
        env = None
        try:
            env, obs, metadata = open_game(profile['key'], seed=42)
            record['metadata'] = metadata
            for index in range(3):
                path = target / f'observation-{index:03d}.png'
                image = obs['image']
                if min(image.size) <= 0 or not isinstance(obs['text']['long_term_context'], str):
                    raise ValueError('Missing image/text observation')
                image.save(path)
                record['observations'].append({'image': path.name, 'size': list(image.size),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'text': dict(obs['text']),
                    'mission': obs.get('mission')})
                if index == 2 or (record['steps'] and (record['steps'][-1]['terminated'] or record['steps'][-1]['truncated'])):
                    break
                action = profile['deployment_actions'][index]
                if action not in metadata['actions']:
                    raise ValueError('Deployment action not in legal action space')
                obs, reward, terminated, truncated, info = env.step(action)
                record['steps'].append({'action': action, 'reward': float(reward),
                    'terminated': bool(terminated), 'truncated': bool(truncated)})
            record['status'] = 'passed'
        except Exception as error:
            record['error'] = {'type': type(error).__name__, 'message': str(error)}
            traceback.print_exc()
        finally:
            if env is not None:
                env.close()
        (target / 'record.json').write_text(json.dumps(record, indent=2) + '\n')
        results.append(record)
        print(json.dumps({'key': profile['key'], 'status': record['status'], 'steps': len(record['steps'])}), flush=True)
    passed = all(r['status'] == 'passed' for r in results)
    summary = {'run_tag': run['run_tag'], 'run_type': 'smoke',
        'state': 'passed' if passed else 'needs_diagnosis', 'exit_code': 0 if passed else 1,
        'finished_at': datetime.now().astimezone().isoformat(), 'model_calls': 0, 'gpus_used': 0,
        'checked_profiles': len(results), 'passed_profiles': sum(r['status'] == 'passed' for r in results),
        'environment_steps': sum(len(r['steps']) for r in results),
        'profiles': [{'key': r['key'], 'status': r['status'],
                     'record': f'results/{args.attempt}/{r["key"]}/record.json'} for r in results],
        'versions': {name: importlib.metadata.version(name) for name in
                     ('minigrid', 'baba', 'crafter', 'gym', 'gymnasium', 'numpy')},
        'scope': 'Package installation and CPU environment I/O only; no Agent accuracy or performance evaluation.'}
    (args.run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
