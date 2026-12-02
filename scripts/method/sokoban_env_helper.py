#!/usr/bin/env python3
"""Minimal JSON-line subprocess bridge to VAGEN FrozenSokoban inside envs/sokoban/bin/python."""
import json
from pathlib import Path
import sys

ROOT = Path('/home/weiyiliang/project/multimodal_agent_spec')
sys.path.insert(0, str(ROOT))

from sdbench.sokoban_agent import ENV_ACTIONS, FrozenSokoban, save_image


def main():
    env = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        cmd = msg['cmd']
        if cmd == 'reset':
            if env is not None:
                env.close()
            state = json.loads(Path(msg['state_path']).read_text())
            env = FrozenSokoban(state)
            obs = env.render()
            save_image(obs, Path(msg['out_img']))
            resp = {'ok': True, 'state': env.get_init_state()}
        elif cmd == 'step':
            act = msg['action']
            obs, reward, done, truncated, info = env.step(ENV_ACTIONS[act])
            save_image(obs, Path(msg['out_img']))
            resp = {
                'ok': True,
                'reward': float(reward),
                'done': bool(done),
                'won': bool(info.get('all_boxes_on_target', False)),
                'truncated': bool(truncated),
                'feedback': str(info.get('env_feedback', '')),
                'moved_player': bool(info.get('action.moved_player', False)),
                'moved_box': bool(info.get('action.moved_box', False)),
                'state': env.get_init_state(),
            }
        elif cmd == 'close':
            if env is not None:
                env.close()
            print(json.dumps({'ok': True}), flush=True)
            break
        else:
            resp = {'ok': False, 'error': f'unknown cmd {cmd}'}
        print(json.dumps(resp), flush=True)


if __name__ == '__main__':
    main()
