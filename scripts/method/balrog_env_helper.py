#!/usr/bin/env python3
"""Minimal JSON-line subprocess bridge to BALROG games (BabyAI / Baba / MiniHack)."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/home/weiyiliang/project/multimodal_agent_spec')
sys.path.insert(0, str(ROOT))

from sdbench.balrog_games import open_game


def open_game_any(game: str, seed: int):
    if not game.startswith('MiniHack-'):
        return open_game(game, seed=seed)
    import os, random
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    upstream = str(ROOT / 'third_party/BALROG')
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from omegaconf import OmegaConf
    from balrog.environments import make_env
    kwargs = {
        'character': '@', 'max_episode_steps': 100, 'penalty_step': -0.01,
        'penalty_time': 0.0, 'penalty_mode': 'constant', 'savedir': None,
        'save_ttyrec_every': 0, 'autopickup': False, 'skip_more': True,
    }
    task_name = game
    if game in ('MiniHack-GrandForest-42x11', 'MiniHack-GrandHall-40x11'):
        from minihack import LevelGenerator
        w = 42 if '42' in game else 40
        lvl = LevelGenerator(w=w, h=11, lit=True, flags=('premapped',))
        lvl.set_start_pos((1, 5))
        lvl.add_goal_pos((w - 2, 5))
        if game == 'MiniHack-GrandForest-42x11':
            # Scenic forest groves & sky clouds with open sightlines (forces gentle scenic weaving, 38-44 steps)
            for pt in [(8, 2), (8, 3), (8, 4), (8, 5), (8, 6), (15, 4), (15, 5), (15, 6), (15, 7), (15, 8),
                       (23, 2), (23, 3), (23, 4), (23, 5), (31, 5), (31, 6), (31, 7), (31, 8)]:
                lvl.add_terrain(pt, 'T')
            for pt in [(5, 8), (12, 1), (19, 9), (27, 8), (35, 2), (35, 8)]:
                lvl.add_terrain(pt, 'C')
        else:
            # Open grand sunlit gallery with decorative cloud & tree pillars along top/bottom borders (38-40 steps)
            for x in (7, 14, 21, 28, 34):
                lvl.add_terrain((x, 2), 'T')
                lvl.add_terrain((x, 8), 'T')
            for x in (10, 17, 24, 31):
                lvl.add_terrain((x, 1), 'C')
                lvl.add_terrain((x, 9), 'C')
        kwargs['des_file'] = lvl.get_des()
        task_name = 'MiniHack-Navigation-Custom-v0'
    config = OmegaConf.create({'envs': {'minihack_kwargs': kwargs}, 'agent': {'max_image_history': 1}})
    env = make_env('minihack', task_name, config, render_mode=None)
    env.env.gym_env.unwrapped.seed(seed, seed, False)
    st = random.getstate()
    random.seed(seed)
    try:
        obs, info = env.reset()
    finally:
        random.setstate(st)
    meta = {
        'seed': seed, 'max_steps': int(env.max_steps),
        'actions': list(env.language_action_space), 'reset_info': info,
        'instructions': env.get_instruction_prompt(instructions=obs.get('mission')),
    }
    return env, obs, meta


def obs_sig(obs):
    img = obs['image'].convert('RGB')
    payload = {
        'px': hashlib.sha256(img.tobytes()).hexdigest(),
        'sz': list(img.size),
        'txt': {str(k): str(v) for k, v in (obs.get('text') or {}).items()},
        'm': obs.get('mission'),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def save_obs_images(env, obs, out_img: Path):
    obs['image'].convert('RGB').save(out_img)
    # Also save full-room render for BabyAI if available (for optional visual clarity)
    try:
        unwrapped = getattr(env, 'unwrapped', None)
        if unwrapped is not None and hasattr(unwrapped, 'get_full_render'):
            arr = unwrapped.get_full_render(highlight=True, tile_size=32)
            from PIL import Image
            full_path = out_img.parent / f'full_{out_img.name}'
            Image.fromarray(arr).convert('RGB').save(full_path)
    except Exception:
        pass


def main():
    env = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        cmd = msg['cmd']
        try:
            if cmd == 'reset':
                if env is not None:
                    env.close()
                env, obs, meta = open_game_any(msg['game'], seed=int(msg['seed']))
                save_obs_images(env, obs, Path(msg['out_img']))
                text = '\n'.join(str(v) for v in (obs.get('text') or {}).values() if v)
                resp = {
                    'ok': True,
                    'goal': obs.get('mission') or 'Reach the winning state using the visible rules and the environment instructions.',
                    'instructions': meta['instructions'],
                    'actions': list(meta['actions']),
                    'text': text,
                    'sig': obs_sig(obs),
                }
            elif cmd == 'step':
                obs, reward, done, truncated, info = env.step(msg['action'])
                save_obs_images(env, obs, Path(msg['out_img']))
                text = '\n'.join(str(v) for v in (obs.get('text') or {}).values() if v)
                success = bool(done and not truncated and float(reward) > 0)
                resp = {
                    'ok': True,
                    'reward': float(reward),
                    'done': bool(done),
                    'truncated': bool(truncated),
                    'success': success,
                    'text': text,
                    'sig': obs_sig(obs),
                }
            elif cmd == 'close':
                if env is not None:
                    env.close()
                    env = None
                print(json.dumps({'ok': True}), flush=True)
                break
            else:
                resp = {'ok': False, 'error': f'unknown cmd {cmd}'}
        except Exception as exc:
            resp = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        print(json.dumps(resp), flush=True)


if __name__ == '__main__':
    main()
