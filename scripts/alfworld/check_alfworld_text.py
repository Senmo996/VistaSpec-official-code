#!/usr/bin/env python3
"""Archive a deterministic CPU smoke of six official ALFWorld text task types."""
import argparse
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, archive, directory, digest, launch, now, prepare_launcher, write
from scripts.alfworld.alfworld_text import open_game, public_observation, observation_message, select_development, signature


def prepare(dataset):
    # Validate prerequisites before creating a run directory.
    manifest_sha = digest(dataset / 'manifest.json')
    out, run = archive('alfworld-cpu-check')
    run.update(purpose='Verify six ALFWorld train-split development tasks: deterministic reset, real action feedback and observation isolation',
        dataset=str(dataset.resolve()), dataset_manifest_sha256=manifest_sha,
        budget={'samples': 6, 'resets_per_sample': 2, 'actions_per_sample': 2, 'model_calls': 0,
                'gpu_count': 0, 'automatic_retries': 0, 'wall_seconds': None},
        acceptance=['Six task types initialize and repeat their public initial observations exactly',
                    'One legal action and one follow-up look per task produce valid observations',
                    'Expert plans, internal state and reward never enter model observation text'],
        source_hashes={str(p): digest(p) for p in [Path(__file__), ROOT / 'scripts/alfworld/alfworld_text.py']})
    tmp = directory(ROOT / 'outputs/tmp/smoke' / out.name, '# ALFWorld CPU smoke temporary files\n\nNative environment scratch files for this run.')
    prepare_launcher(out, run, [ROOT / 'envs/alfworld-text/bin/python', '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out],
        {'OMP_NUM_THREADS': 2, 'OPENBLAS_NUM_THREADS': 2, 'TMPDIR': tmp})
    launch(out, run)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    summary = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'state': 'running', 'check_passed': False,
               'logs': run['logs'], 'started_at': now()}
    write(out / 'summary.json', summary)
    code, samples, checks = 1, [], []
    try:
        samples, counts = select_development(run['dataset'])
        write(out / 'selected-samples.json', samples, exclusive=True)
        results = directory(out / 'results', '# CPU environment evidence\n\nEach task JSON records public initial observations and real action feedback, separately from model inputs.')
        for sample in samples:
            env, state, obs = open_game(sample, run['dataset'])
            try:
                first = signature(obs)
                poisoned = dict(state)
                poisoned.update({'policy_commands': ['PRIVATE_ORACLE_SENTINEL'], 'facts': ['PRIVATE_STATE_SENTINEL'],
                                 'extra.expert_plan': ['PRIVATE_PLAN_SENTINEL']})
                text = json.dumps(observation_message(public_observation(poisoned)))
                if 'PRIVATE_' in text:
                    raise AssertionError('Internal environment data reached the observation prompt')
                actions = []
                for _ in range(2):
                    action = next((a for a in obs['actions'] if a.startswith('go to ')), obs['actions'][0]) if not actions else 'look'
                    if action not in obs['actions']:
                        action = obs['actions'][0]
                    state, reward, done = env.step(action)
                    obs = public_observation(state)
                    actions.append({'action': action, 'observation': obs, 'reward': float(reward), 'done': bool(done), 'won': bool(state['won'])})
                if not actions or actions[0]['observation']['text'] == 'Nothing happens.':
                    raise AssertionError('Expected a real valid action with observable feedback')
            finally:
                env.close()
            env, _, reset = open_game(sample, run['dataset'])
            try:
                if signature(reset) != first:
                    raise AssertionError('Repeated initialization differs')
            finally:
                env.close()
            sample['initial_signature'] = first
            sample['initial_observation'] = reset
            write(results / (sample['task_id'] + '.json'), {'sample': sample, 'actions': actions, 'deterministic_reset': True,
                                                         'private_state_excluded': True}, exclusive=True)
            checks.append(sample['task_id'])
            print(json.dumps({'task': sample['task_type'], 'check': 'passed'}), flush=True)
        # Check final-channel parsing against a plausible action hidden only in thought.
        from sdbench.crafter_worker import normalize_worker_record
        action = samples[0]['initial_observation']['actions'][0]
        marker = '<|ACTION|>' + action + '<|END|>'
        for text, expected in [('<|channel>thought\n' + marker, None),
                               ('<|channel>thought\n' + marker + '<channel|>No action.', None),
                               ('<|channel>thought\nplanning<channel|>' + marker, action)]:
            actual = normalize_worker_record({'response': {'output_text': text}}, 1.0, [action])['action']
            if actual != expected:
                raise AssertionError('Thought/final channel isolation failed')
        write(out / 'samples.json', samples, exclusive=True)
        summary.update(state='completed', check_passed=True, sample_count=len(samples), real_actions=12,
            deterministic_resets=6, action_channel_cases=3, raw_split_game_counts=counts, frozen_samples='samples.json', results='results')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        summary.update(state='failed', error={'type': type(exc).__name__, 'message': str(exc)}, completed_checks=checks)
    summary.update(exit_code=code, finished_at=now())
    write(out / 'summary.json', summary)
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'execute'])
    p.add_argument('--dataset', type=Path, default=ROOT / 'outputs/data/alfworld/tw-pddl-2.1.3')
    p.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.dataset)
    else:
        raise SystemExit(execute(a.run_dir))
