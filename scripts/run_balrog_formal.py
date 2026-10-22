#!/usr/bin/env python3
"""Freeze or execute the authorized 5 x 20 x 3 offline game matrix."""
import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sdbench.balrog_formal import GAMES, METHODS, directory, execute, now, observation_signature, schedule
from sdbench.balrog_games import open_game
from sdbench.formal_run import sha256_file, write_json


def prepare(run_tag, validation):
    out = ROOT / 'outputs/experiments/formal/balrog-agent' / run_tag
    if out.exists():
        raise FileExistsError(out)
    validation = Path(validation).resolve()
    check = json.loads(validation.read_text())
    if check.get('exit_code') != 0 or not check.get('check_passed'):
        raise ValueError('A successful bounded CPU integration record is required')
    directory(out.parent, 'Formal offline BALROG game runs; each dated directory contains its own run/summary and README.')
    directory(out, '# BALROG five-task formal run\n\nFrozen [run](run.json), [config](config.json), [samples](samples.jsonl), '
        '[summary](summary.json), [live status](live.json), [results](results/README.md), '
        '[workers](workers/README.md), [initial observations](initial-observations/README.md). '
        'Each method uses 100 interleaved samples, at most 64 model decisions and environment steps per episode.')
    for name, description in (
        ('workers', 'Frozen AR/EAGLE-3/DFlash inference configurations.'),
        ('initial-observations', 'Initial PNG and JSON observations for the 100 frozen task seeds.'),
        ('results', 'Formal outputs: [episodes](episodes/README.md) and [workers](workers/README.md).'),
        ('results/episodes', 'Per-method/per-task directories contain requests, responses, events, raw assistant text, images and episode summaries.'),
        ('results/workers', 'Raw worker JSONL, including full token and cycle traces; warmup requests are excluded from formal metrics. Exit JSON records link worker logs.')):
        directory(out / name, description)
    log_dir = directory(ROOT / 'outputs/logs/eval/formal', 'Formal evaluation launcher, wait, worker and exit-status logs; indexed by run tag and launch ID.')
    launch = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S') + '-games'
    prefix = log_dir / f'{run_tag}.{launch}'
    logs = {key: str(prefix) + suffix for key, suffix in (
        ('launcher', '.launcher.log'), ('wait', '.wait.log'), ('status', '.status'))}
    if os.environ.get('BALROG_PREPARE_LOG'):
        logs['prepare'] = os.environ['BALROG_PREPARE_LOG']
        logs['prepare_status'] = os.environ['BALROG_PREPARE_STATUS']
    old = json.loads((ROOT / 'configs/stage1-formal-gemma-200-interlv-first-2048-rep108.json').read_text())
    config = {'profile': 'balrog-five-games-20-each-64-turns-8192-v2', 'samples_per_game': 20,
        'game_order': list(GAMES), 'block_size': 20, 'max_turns': 64,
        'gpu_uuid': 'GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7',
        'generation': {'max_new_tokens': 8192, 'temperature': 0.0, 'repetition_penalty': 1.0},
        'absolute_deadline': old['prior_run_budget']['conservative_original_deadline'],
        'request_seconds': None, 'trajectory_seconds': None, 'automatic_retries': 0,
        'sampler_seed': 20261022, 'excluded_development_seeds': [42, 4242],
        'warmup': old['warmup_requests'][0],
        'policy': {'history': 'all observations and final answers; thinking archived and handled by native template',
            'invalid_action': 'feedback without environment step; consumes one model turn',
            'repeated_legal_action': 'execute normally', 'length_or_context_limit': 'retain metrics and continue next sample',
            'sampling': 'no performance filtering; seeded procedural episodes, not unique puzzle templates'}}
    config['warmup']['generation']['repetition_penalty'] = 1.0
    write_json(out / 'config.json', config, exclusive=True)
    write_json(ROOT / 'configs/balrog-formal-gemma-100.json', config)
    (out / 'profiles.json').write_bytes((ROOT / 'configs/balrog-easy-games.json').read_bytes())
    for worker in old['workers']:
        worker['config']['native_tool_protocol'] = False
        write_json(out / 'workers' / f'{worker["config"]["method"]}.json', worker['config'], exclusive=True)
    command = ['envs/balrog-games/bin/python', '-B', '-u', 'scripts/run_balrog_formal.py', '--run', str(out)]
    tmp = directory(ROOT / 'outputs/tmp/formal' / run_tag, 'Run-local temporary files and Matplotlib cache; no unique experimental results here.')
    launcher = out / 'launch.sh'
    launcher.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd ' + shlex.quote(str(ROOT)) + '\n'
        + 'export TMPDIR=' + shlex.quote(str(tmp)) + '\n'
        + 'export MPLCONFIGDIR=' + shlex.quote(str(tmp / 'matplotlib')) + '\n'
        + 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
        + 'exec bash scripts/launch_job.sh ' + shlex.join([run_tag, logs['status'], *command])
        + ' > ' + shlex.quote(logs['launcher']) + ' 2>&1\n')
    # Redirects are exclusive, so accidental relaunch cannot overwrite logs.
    launcher.write_text(launcher.read_text().replace('set -euo pipefail', 'set -euo pipefail\nset -o noclobber'))
    repos = ['BALROG', 'Minigrid-BALROG', 'baba-is-ai', 'DeepSpec']
    versions = {name: subprocess.check_output(['git', '-C', str(ROOT / 'third_party' / name),
                 'rev-parse', 'HEAD'], text=True).strip() for name in repos}
    code_paths = list((ROOT / 'sdbench').rglob('*.py')) + [ROOT / 'scripts' / name for name in (
        'run_balrog_formal.py', 'run_decode_matrix.py', 'launch_job.sh')]
    for repo in repos:
        code_paths.extend((ROOT / 'third_party' / repo).rglob('*.py'))
    code_paths.append(ROOT / 'models/manifest.json')
    run = {'run_tag': run_tag, 'run_type': 'formal', 'created_at': now(),
        'purpose': 'Measure AR/EAGLE-3/DFlash decoding on interleaved offline multimodal agent games',
        'question': 'How do acceptance and latency change across game tasks and interaction depth?',
        'plan': 'docs/research/balrog-easy-games.md', 'command': command,
        'prepare_command': sys.argv, 'config_snapshot': 'config.json', 'samples': 'samples.jsonl',
        'matrix': {'samples': 100, 'methods': list(METHODS), 'episodes': 300, 'max_turns': 64},
        'models': {w['config']['method']: w['config'] for w in old['workers']},
        'source_versions': versions,
        'source_hashes': {str(p.relative_to(ROOT)): sha256_file(p) for p in code_paths},
        'validation': {'cpu': str(validation), 'cpu_sha256': sha256_file(validation),
            'existing_gpu': ['outputs/experiments/smoke/balrog-agent/20261022-152722-crafter-action-parser/summary.json',
                'outputs/experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/summary.json'],
            'scope': 'new finite CPU game/controller checks; existing Gemma thinking/image and greedy SD checks; no new exploratory GPU trial'},
        'budget': {'absolute_deadline': config['absolute_deadline'], 'request_seconds': None,
            'trajectory_seconds': None, 'max_turns': 64, 'max_new_tokens': config['generation']['max_new_tokens'],
            'gpu': 'GPU3 only', 'automatic_retries': 0},
        'acceptance': 'All 300 episodes reach a recorded terminal condition; all observed response metrics and errors retained; exit 0 and summary complete',
        'logs': logs, 'launch_id': launch, 'tmux_session': 'balrog-' + run_tag,
        'environment': {'controller_python': sys.executable, 'worker_python': 'envs/gemma/bin/python'},
        'metrics': 'accepted_committed/proposed_path_token_count; accepted length; token counts; model/decode/request/episode seconds; all observed responses including truncations'}
    write_json(out / 'run.json', run, exclusive=True)
    write_json(out / 'summary.json', {'run_tag': run_tag, 'run_type': 'formal', 'state': 'preparing', 'exit_code': None})
    write_json(out / 'live.json', {'stage': 'preparing', 'updated_at': now()})
    samples, seen = [], {42, 4242}
    rng = random.Random(config['sampler_seed'])
    try:
        for index in range(100):
            game = GAMES[index % 5]
            seed = rng.randrange(1, 2**31)
            while seed in seen:
                seed = rng.randrange(1, 2**31)
            seen.add(seed)
            task_id = f'{game}-{index // 5 + 1:02d}-s{seed}'
            env, obs, meta = open_game(game, seed=seed, max_steps=64, profiles_path=out / 'profiles.json')
            try:
                if meta['max_steps'] != 64:
                    raise ValueError('Environment did not adopt 64-step limit')
                signature = observation_signature(obs)
                obs['image'].save(out / 'initial-observations' / f'{task_id}.png')
                write_json(out / 'initial-observations' / f'{task_id}.json', {
                    'text': dict(obs['text']), 'mission': obs.get('mission'), 'metadata': meta})
            finally:
                env.close()
            samples.append({'index': index, 'task_id': task_id, 'game': game, 'seed': seed,
                            'initial_signature': signature})
        schedule(samples)
        with (out / 'samples.jsonl').open('x') as f:
            for sample in samples:
                f.write(json.dumps(sample) + '\n')
        write_json(out / 'sample-audit.json', {'samples': len(samples), 'per_game': dict(Counter(s['game'] for s in samples)),
            'unique_seeds': len(seen) - 2, 'unique_initial_observations_per_game': {
                game: len({s['initial_signature'] for s in samples if s['game'] == game}) for game in GAMES},
            'max_steps': 64, 'order': list(GAMES) * 20})
        (out / 'controller-freeze.txt').write_text('\n'.join(sorted(
            f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())) + '\n')
        frozen = ['run.json', 'config.json', 'profiles.json', 'samples.jsonl', 'sample-audit.json']
        frozen += [f'workers/{method}.json' for method in METHODS]
        write_json(out / 'seal.json', {name: sha256_file(out / name) for name in frozen}, exclusive=True)
        write_json(out / 'summary.json', {'run_tag': run_tag, 'run_type': 'formal', 'state': 'prepared',
            'expected_episodes': 300, 'completed_episodes': 0, 'exit_code': None, 'logs': logs})
        write_json(out / 'live.json', {'stage': 'prepared', 'updated_at': now()})
    except BaseException as exc:
        write_json(out / 'summary.json', {'run_tag': run_tag, 'run_type': 'formal', 'state': 'prepare_failed',
            'error': str(exc), 'exit_code': 1})
        raise
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': logs}), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare', metavar='RUN_TAG')
    modes.add_argument('--run', type=Path)
    parser.add_argument('--validation', type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.validation is None:
            parser.error('--prepare requires --validation')
        prepare(args.prepare, args.validation)
        return 0
    return execute(args.run)


if __name__ == '__main__':
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    raise SystemExit(main())
