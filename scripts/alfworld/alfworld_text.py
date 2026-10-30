"""Text-only ALFWorld adapter using official PDDL dynamics and name rendering.

Kept outside sdbench while the independently sealed BALROG run is active.
Only public feedback and admissible commands cross the model boundary.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.balrog_sglang import ACTION_INSTRUCTION

TASK_TYPES = ('pick_and_place_simple', 'look_at_obj_in_light', 'pick_clean_then_place_in_recep',
              'pick_heat_then_place_in_recep', 'pick_cool_then_place_in_recep', 'pick_two_obj_and_place')
SYSTEM = ('You are interacting with a text-based household environment. Complete the task stated in the first observation. '
          'Each turn, choose exactly one command from the current admissible commands. '
          'Objects can be explored, picked up, placed, cleaned, heated, cooled, or examined using the environment commands. '
          'Use the observations and your previous actions to plan your next step.\n\n' + ACTION_INSTRUCTION)


class _NFSTemporaryFiles:
    """Limit the NFS workaround to fast_downward's loaded-library cleanup.

    Upstream unlinks a CDLL copy while it is still mapped; NFS keeps a .nfs
    file until dlclose, so TemporaryDirectory otherwise raises ENOTEMPTY.
    Keep the library's per-instance copy and native functions unchanged. The
    scratch directory remains under this run's TMPDIR for later cleanup.
    """
    @staticmethod
    def TemporaryDirectory(*args, **kwargs):
        kwargs['ignore_cleanup_errors'] = True
        return tempfile.TemporaryDirectory(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(tempfile, name)


def signature(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def public_observation(state):
    text = state['feedback']
    actions = list(state['admissible_commands'])
    if not isinstance(text, str) or not text or not actions or not all(isinstance(a, str) for a in actions):
        raise ValueError('ALFWorld returned an empty or malformed public observation')
    return {'text': text, 'actions': sorted(set(actions))}


def observation_message(observation, feedback=''):
    text = 'Current observation:\n' + observation['text'] + '\n\nAdmissible commands:\n' + '\n'.join(observation['actions'])
    if feedback:
        text += '\n\n' + feedback
    return {'role': 'user', 'content': [{'type': 'text', 'text': text}]}


def select_development(dataset):
    """Stable path order in train; upstream solvability flags, never model scores."""
    dataset = Path(dataset)
    manifest = json.loads((dataset / 'manifest.json').read_text())
    chosen = {}
    counts = {}
    for name in manifest['games']:
        parts = Path(name).parts
        split = next((p for p in parts if p in ('train', 'valid_seen', 'valid_unseen', 'tests_seen', 'tests_unseen')), 'unknown')
        counts[split] = counts.get(split, 0) + 1
        if split != 'train' or 'movable' in name or 'Sliced' in name:
            continue
        task_type = next((t for t in TASK_TYPES if any(p.startswith(t + '-') for p in parts)), None)
        if task_type is None or task_type in chosen:
            continue
        data = json.loads((dataset / name).read_text())
        if data.get('solvable') is not True:
            continue
        task_id = 'alfworld-dev-' + hashlib.sha256(name.encode()).hexdigest()[:12]
        chosen[task_type] = {'task_id': task_id, 'task_type': task_type, 'split': 'train', 'seed': 20261024,
            'gamefile': str(dataset / name), 'gamefile_relative': name,
            'gamefile_sha256': manifest['files'][name]['sha256']}
    if set(chosen) != set(TASK_TYPES):
        raise ValueError('Missing development task types: ' + str(set(TASK_TYPES) - set(chosen)))
    return [chosen[t] for t in TASK_TYPES], counts


def open_game(sample, dataset):
    import numpy as np
    os.environ['ALFWORLD_DATA'] = str(Path(dataset).resolve())
    import textworld
    import fast_downward.interface
    # Do not patch Python's global tempfile module or the installed package.
    fast_downward.interface.tempfile = _NFSTemporaryFiles()
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    path = Path(sample['gamefile'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != sample['gamefile_sha256']:
        raise ValueError('Frozen game file changed')
    random.seed(sample['seed'])
    np.random.seed(sample['seed'])
    env = textworld.start(str(path), request_infos=textworld.EnvInfos(won=True, admissible_commands=True),
                          wrappers=[AlfredDemangler(shuffle=False)])
    try:
        state = env.reset()
        obs = public_observation(state)
        return env, state, obs
    except BaseException:
        env.close()
        raise
