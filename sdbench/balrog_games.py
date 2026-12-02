"""Open installed offline BALROG games without importing a model backend."""
from __future__ import annotations

import json
import importlib.util
from functools import lru_cache
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'configs/balrog-easy-games.json'


def game_profiles(path=PROFILE):
    return json.loads(Path(path).read_text())['environments']


@lru_cache(maxsize=1)
def _legacy_compatibility():
    # BALROG wrappers/__init__.py eagerly imports NetHack. Load its unchanged
    # standalone Gym compatibility file without importing that unrelated game.
    path = ROOT / 'third_party/BALROG/balrog/environments/wrappers/gym_compatibility.py'
    spec = importlib.util.spec_from_file_location('_sdbench_balrog_gym_compatibility', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GymV21CompatibilityV0


def open_game(key, *, seed=42, max_steps=None, profiles_path=PROFILE):
    """Return (environment, initial observation, metadata) for a fresh episode.

    Subsequent calls use BALROG's five-value step(action) API. Use a fresh
    instance per seed so Crafter's internal episode counter also matches.
    The caller owns close(). There are no model calls or network requests.
    """
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('seed must be an integer in [0, 2**31)')
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError('max_steps must be a positive integer or None')
    profiles = {p['key']: p for p in game_profiles(profiles_path)}
    if key not in profiles:
        raise ValueError(f'Unknown game {key!r}; choose from {list(profiles)}')
    profile = profiles[key]
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    upstream = str(ROOT / 'third_party/BALROG')
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from omegaconf import OmegaConf
    from balrog.environments import make_env
    kwargs = dict(profile['kwargs'])
    if max_steps is not None:
        kwargs['max_episode_steps' if profile['family'] == 'crafter' else 'max_steps'] = max_steps
    if profile['family'] == 'crafter':
        kwargs['seed'] = seed
    if profile['family'] == 'babyai':
        config = OmegaConf.create({'envs': {'babyai_kwargs': kwargs}})
        env = make_env('babyai', profile['task'], config, render_mode=None)
    elif profile['family'] in ('nle', 'minihack'):
        # BALROG's own NetHack/MiniHack builders; max_image_history > 0 makes the
        # language wrapper render the tile image (BALROG's VLM mode).
        if max_steps is not None:
            kwargs['max_episode_steps'] = kwargs.pop('max_steps')
        config = OmegaConf.create({'envs': {f"{profile['family']}_kwargs": kwargs},
                                   'agent': {'max_image_history': 1}})
        env = make_env(profile['family'], profile['task'], config, render_mode=None)
    else:
        from balrog.environments.env_wrapper import EnvWrapper
        if profile['family'] == 'babaisai':
            import baba
            from balrog.environments.babaisai import BabaIsAIWrapper
            wrapped = BabaIsAIWrapper(baba.make(profile['task'], **kwargs))
        else:
            import crafter
            from balrog.environments.crafter import CrafterLanguageWrapper
            wrapper_keys = ('max_episode_steps', 'unique_items', 'precise_location',
                            'skip_items', 'edge_only_items')
            wrapper_kwargs = {k: kwargs.pop(k) for k in wrapper_keys if k in kwargs}
            for key in ('area', 'view', 'size'):
                kwargs[key] = tuple(kwargs[key])
            wrapped = CrafterLanguageWrapper(crafter.Env(**kwargs), profile['task'], **wrapper_kwargs)
        env = EnvWrapper(_legacy_compatibility()(env=wrapped, render_mode=None),
                         profile['family'], profile['task'])
    try:
        if profile['family'] == 'babaisai':
            # The pinned BALROG Gym-v21 shim calls old Env.seed(), while this
            # Baba release seeds in reset(seed=...). Use its language wrapper's
            # reset directly; step still goes through the official shim.
            observation, info = env.env.gym_env.reset(seed=seed), {}
        elif profile['family'] == 'crafter':
            observation, info = env.reset()
        elif profile['family'] in ('nle', 'minihack'):
            # Seed both NetHack RNGs (core and display) and turn off reseeding so
            # an episode is fully reproducible; the shim's seed() would leave the
            # display RNG random. The seeds take effect at the next reset.
            # MiniHack Boxoban draws its level with Python's global random at
            # reset; seed it for that call only and restore the caller's state.
            import random
            env.env.gym_env.unwrapped.seed(seed, seed, False)
            state = random.getstate()
            random.seed(seed)
            try:
                observation, info = env.reset()
            finally:
                random.setstate(state)
        else:
            observation, info = env.reset(seed=seed)
        metadata = {'profile': profile, 'seed': seed, 'max_steps': int(env.max_steps),
                    'actions': list(env.language_action_space), 'reset_info': info,
                    'instructions': env.get_instruction_prompt(instructions=observation.get('mission'))}
        return env, observation, metadata
    except BaseException:
        env.close()
        raise
