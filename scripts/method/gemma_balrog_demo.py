#!/usr/bin/env python3
"""Live Gemma 4 12B BALROG rollout & 5-way exact per-cycle GPU trace recorder for ReTurn demo video.

Modes:
  --mode rollout : Roll out BALROG tasks (babyai / baba / minihack) LIVE with Gemma 4 12B (dflash_c3, lossless)
                   to collect genuine long-horizon solved trajectories (success=True, ideally 20-45 turns).
  --mode record  : Record exact per-cycle GPU timestamps across all 5 methods (ar, eagle3, eagle3_c3,
                   dflash, dflash_c3) for every turn of a chosen solved episode using 1x prefill snapshot.
  --mode merge   : Merge per-turn trace JSON files into gemma4_balrog_demo_trace.json.
"""
import argparse
from collections import Counter
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path('/home/weiyiliang/project/multimodal_agent_spec')
sys.path.insert(0, str(ROOT))

from scripts.method.gemma_batch_temp_eval import (
    METHODS,
    RECTIFIERS,
    build_gemma_backends,
    prefill_snapshot,
    run_batched_decode,
)
from scripts.method.gemma_sd_check import config as gemma_config
from scripts.method.gemma_sokoban_demo import decode_single_with_events
from sdbench.multimodal_stage2 import OUTPUT_INSTRUCTION, make_observation, parse_visible_answer

GAMES_PYTHON = ROOT / 'envs/balrog-games/bin/python'
NLE_PYTHON = ROOT / 'envs/balrog-nle/bin/python'
ENV_HELPER = ROOT / 'scripts/method/balrog_env_helper.py'

TRACK_TASKS = {
    'babyai': [
        ('babyai-pickupseq', 1073082105),
        ('babyai-pickupseq', 20260101),
        ('babyai-pickupseq', 20260102),
        ('babyai-pickupseq', 20260103),
        ('babyai-putnext', 20260201),
        ('babyai-putnext', 20260202),
        ('babyai-putnext', 20260203),
        ('babyai-open', 638940876),
        ('babyai-open', 1294327008),
        ('babyai-open', 797637619),
        ('babyai-goto', 271025733),
        ('babyai-goto', 502134560),
    ],
    'baba': [
        ('baba-two-room-break-stop-goto-win', 1850888149),
        ('baba-two-room-maybe-break-stop-goto-win', 1307879905),
        ('baba-two-room-make-win', 289533461),
        ('baba-two-room-goto-win', 1195339967),
        ('baba-two-room-break-stop-goto-win', 20260301),
        ('baba-two-room-maybe-break-stop-goto-win', 20260302),
        ('baba-two-room-make-win', 20260303),
        ('baba-two-room-goto-win', 20260304),
        ('baba-make-win-distr-obj-rule', 215969682),
        ('baba-make-win', 468961277),
        ('baba-goto-win-distr-obj', 1773039759),
        ('baba-goto', 1768689040),
    ],
    'minihack': [
        ('minihack-corridorbattle-dark', 1465686071),
        ('minihack-corridorbattle-dark', 1405398255),
        ('minihack-corridorbattle-dark', 1045720643),
        ('minihack-corridorbattle-dark', 734414778),
        ('minihack-mazewalk-9x9', 20260401),
        ('minihack-mazewalk-9x9', 20260402),
        ('minihack-mazewalk-9x9', 20260403),
        ('minihack-corridor-r3', 20260501),
        ('minihack-corridor-r3', 20260502),
        ('minihack-quest-easy', 20260601),
        ('minihack-quest-easy', 20260602),
        ('minihack-corridorbattle-dark', 20260701),
    ],
    'minihack_b': [
        ('minihack-corridorbattle-dark', 20260702),
        ('minihack-corridorbattle-dark', 20260703),
        ('minihack-corridorbattle-dark', 20260704),
        ('minihack-corridorbattle-dark', 20260705),
        ('minihack-corridor-r3', 20260503),
        ('minihack-corridor-r3', 20260504),
        ('minihack-corridor-r3', 20260505),
        ('minihack-mazewalk-9x9', 20260404),
        ('minihack-mazewalk-9x9', 20260405),
        ('minihack-corridorbattle-dark', 20260706),
    ],
    'baba_long': [
        ('baba-two-room-break-stop-goto-win', 20260801),
        ('baba-two-room-maybe-break-stop-goto-win', 20260802),
        ('baba-two-room-make-win', 20260803),
        ('baba-two-room-goto-win', 20260804),
        ('baba-two-room-break-stop-goto-win', 20260805),
        ('baba-two-room-maybe-break-stop-goto-win', 20260806),
        ('baba-two-room-make-win', 20260807),
        ('baba-two-room-goto-win', 20260808),
        ('baba-two-room-break-stop-goto-win', 20260809),
        ('baba-two-room-maybe-break-stop-goto-win', 20260810),
        ('baba-two-room-make-win', 20260811),
        ('baba-two-room-goto-win', 20260812),
        ('baba-two-room-break-stop-goto-win', 20260813),
        ('baba-two-room-maybe-break-stop-goto-win', 20260814),
        ('baba-two-room-make-win', 20260815),
        ('baba-two-room-goto-win', 20260816),
        ('baba-two-room-break-stop-goto-win', 20260817),
        ('baba-two-room-maybe-break-stop-goto-win', 20260818),
        ('baba-two-room-make-win', 20260819),
        ('baba-two-room-goto-win', 20260820),
    ],
    'baba_fast': [
        ('baba-two-room-goto-win', 20260901),
        ('baba-two-room-maybe-break-stop-goto-win', 20260902),
        ('baba-two-room-break-stop-goto-win', 20260903),
        ('baba-two-room-make-win', 20260904),
        ('baba-two-room-goto-win', 20260905),
        ('baba-two-room-maybe-break-stop-goto-win', 20260906),
        ('baba-two-room-break-stop-goto-win', 20260907),
        ('baba-two-room-make-win', 20260908),
        ('baba-two-room-goto-win', 20260909),
        ('baba-two-room-maybe-break-stop-goto-win', 20260910),
        ('baba-two-room-break-stop-goto-win', 20260911),
        ('baba-two-room-make-win', 20260912),
        ('baba-two-room-goto-win', 20260913),
        ('baba-two-room-maybe-break-stop-goto-win', 20260914),
        ('baba-two-room-break-stop-goto-win', 20260915),
        ('baba-two-room-make-win', 20260916),
        ('baba-two-room-goto-win', 20260917),
        ('baba-two-room-maybe-break-stop-goto-win', 20260918),
        ('baba-two-room-break-stop-goto-win', 20260919),
        ('baba-two-room-make-win', 20260920),
        ('baba-two-room-goto-win', 20260921),
        ('baba-two-room-maybe-break-stop-goto-win', 20260922),
        ('baba-two-room-break-stop-goto-win', 20260923),
        ('baba-two-room-make-win', 20260924),
    ],
    'minihack_nav': [
        ('minihack-corridorbattle-dark', 20261001),
        ('minihack-corridor-r3', 20261002),
        ('minihack-mazewalk-9x9', 20261003),
        ('minihack-corridorbattle-dark', 20261004),
        ('minihack-corridor-r3', 20261005),
        ('minihack-mazewalk-9x9', 20261006),
        ('minihack-corridorbattle-dark', 20261007),
        ('minihack-quest-easy', 20261008),
        ('minihack-corridor-r3', 20261009),
        ('minihack-corridorbattle-dark', 20261010),
        ('minihack-mazewalk-9x9', 20261011),
        ('minihack-corridorbattle-dark', 20261012),
    ],
    'minihack_r3_maze': [
        ('minihack-corridor-r3', 20261101),
        ('minihack-mazewalk-9x9', 20261102),
        ('minihack-corridor-r3', 20261103),
        ('minihack-mazewalk-9x9', 20261104),
        ('minihack-corridor-r3', 20261105),
        ('minihack-mazewalk-9x9', 20261106),
        ('minihack-corridor-r3', 20261107),
        ('minihack-mazewalk-9x9', 20261108),
        ('minihack-corridor-r3', 20261109),
        ('minihack-mazewalk-9x9', 20261110),
    ],
    'minihack_lava_room': [
        ('MiniHack-Room-15x15-v0', 20261201),
        ('MiniHack-Room-Monster-15x15-v0', 20261202),
        ('MiniHack-Room-Trap-15x15-v0', 20261203),
        ('MiniHack-Room-Random-15x15-v0', 20261204),
        ('MiniHack-Room-15x15-v0', 20261205),
        ('MiniHack-Room-Monster-15x15-v0', 20261206),
        ('MiniHack-Room-15x15-v0', 20261207),
        ('MiniHack-Room-Trap-15x15-v0', 20261208),
    ],
    'minihack_mapped': [
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261301),
        ('MiniHack-CorridorBattle-v0', 20261302),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261303),
        ('MiniHack-Room-Monster-15x15-v0', 20261304),
        ('MiniHack-MazeWalk-Mapped-15x15-v0', 20261305),
        ('MiniHack-CorridorBattle-v0', 20261306),
        ('MiniHack-Room-15x15-v0', 20261307),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261308),
    ],
    'minihack_long_a': [
        ('MiniHack-Room-Dark-15x15-v0', 20261501),
        ('MiniHack-Room-Dark-15x15-v0', 20261502),
        ('MiniHack-Room-Ultimate-15x15-v0', 20261503),
        ('MiniHack-ExploreMaze-Easy-Mapped-v0', 20261504),
        ('MiniHack-Corridor-R2-v0', 20261505),
        ('MiniHack-Room-Dark-15x15-v0', 20261506),
        ('MiniHack-KeyRoom-S15-v0', 20261507),
        ('MiniHack-ExploreMaze-Easy-Mapped-v0', 20261508),
    ],
    'minihack_long_b': [
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261601),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261602),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261603),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261604),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20261605),
        ('MiniHack-MazeWalk-Mapped-15x15-v0', 20261606),
        ('MiniHack-Room-Dark-15x15-v0', 20261607),
        ('MiniHack-Corridor-R2-v0', 20261608),
    ],
    'maze9_gold_0': [
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262140),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262114),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262088),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262153),
    ],
    'maze9_gold_1': [
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262086),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262149),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262055),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262053),
    ],
    'maze9_gold_2': [
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262052),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262075),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262147),
        ('MiniHack-MazeWalk-Mapped-9x9-v0', 20262010),
    ],
    'grandforest': [
        ('MiniHack-GrandForest-42x11', 20264001),
        ('MiniHack-GrandHall-40x11', 20264002),
        ('MiniHack-GrandForest-42x11', 20264003),
    ],
    'exploremaze': [
        ('MiniHack-ExploreMaze-Easy-Mapped-v0', 20264101),
        ('MiniHack-ExploreMaze-Easy-Mapped-v0', 20264102),
        ('MiniHack-ExploreMaze-Easy-Mapped-v0', 20264103),
        ('MiniHack-ExploreMaze-Easy-Mapped-v0', 20264104),
    ],
    'hidenseek': [
        ('MiniHack-HideNSeek-Mapped-v0', 20264201),
        ('MiniHack-HideNSeek-Mapped-v0', 20264202),
        ('MiniHack-HideNSeek-Mapped-v0', 20264203),
        ('MiniHack-HideNSeek-Mapped-v0', 20264204),
    ],
}


def parse_gemma_balrog_action(text, allowed_actions):
    clean = text.replace('<turn|>', '').replace('<eos>', '').strip()
    try:
        return parse_visible_answer(clean, allowed_actions).final
    except Exception:
        pass
    m = re.search(r'<\|FINAL\|>\s*(.*?)\s*<\|END\|>', clean, re.IGNORECASE | re.DOTALL)
    if m:
        cand = m.group(1).strip()
        for a in allowed_actions:
            if cand.lower() == a.lower():
                return a
    tail = clean[-100:].lower()
    best_pos, best_a = -1, None
    for a in sorted(allowed_actions, key=len, reverse=True):
        idx = tail.rfind(a.lower())
        if idx > best_pos:
            best_pos, best_a = idx, a
    return best_a


class BalrogBridge:
    def __init__(self, python_bin: Path):
        self.proc = subprocess.Popen(
            [str(python_bin), '-u', str(ENV_HELPER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def call(self, payload):
        self.proc.stdin.write(json.dumps(payload) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('BALROG helper exited unexpectedly')
        resp = json.loads(line)
        if not resp.get('ok'):
            raise RuntimeError(f'BALROG helper error: {resp}')
        return resp

    def close(self):
        try:
            self.call({'cmd': 'close'})
        except Exception:
            pass
        self.proc.wait(timeout=5)


def run_rollout(args):
    import torch
    from sdbench.backends.gemma import GemmaBackend

    tasks = TRACK_TASKS[args.track]
    py_bin = NLE_PYTHON if (args.track.startswith('minihack') or args.track.startswith('maze9') or args.track in ('grandforest', 'exploremaze', 'hidenseek')) else GAMES_PYTHON
    print(f'[rollout track={args.track}] Loading Gemma 4 12B + DFlash ReTurn for {len(tasks)} tasks...', flush=True)
    ref_b = GemmaBackend(dict(gemma_config('dflash_c3', RECTIFIERS), target_split_layer=20))
    tok = ref_b.processor.tokenizer
    bridge = BalrogBridge(py_bin)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        for idx, (game, seed) in enumerate(tasks):
            tid = f'{game}-s{seed}'
            ep_dir = args.out_dir / tid
            img_dir = ep_dir / 'images'
            img_dir.mkdir(parents=True, exist_ok=True)

            t_ep = time.perf_counter()
            img0 = img_dir / '000.png'
            r0 = bridge.call({'cmd': 'reset', 'game': game, 'seed': seed, 'out_img': str(img0)})
            goal = r0['goal']
            allowed_actions = r0['actions']
            instructions = r0['instructions'] + '\n\n' + OUTPUT_INSTRUCTION
            obs_text = r0['text']
            sig_hist = [r0['sig']]
            img_hist = [hashlib.md5(img0.read_bytes()).hexdigest()]
            sig_counts = Counter(sig_hist)
            img_counts = Counter(img_hist)

            messages = [{'role': 'system', 'content': instructions}]
            feedback = ''
            requests_log = []
            events_log = []
            won = False
            termination = 'turn_limit'
            invalid_cnt = 0
            unique_sigs = {r0['sig']}

            for turn in range(args.max_turns):
                img_path = img_dir / f'{turn:03d}.png'
                txt_now = obs_text
                if feedback:
                    txt_now += '\nPrevious response format error: ' + feedback + '. No action was executed. ' + OUTPUT_INSTRUCTION
                messages.append(make_observation(
                    goal=goal,
                    text=txt_now,
                    image_path=str(img_path.absolute()),
                    allowed_actions=allowed_actions,
                ))
                req = {
                    'request_id': f'{tid}/turn-{turn:03d}',
                    'benchmark': 'balrog-stage2',
                    'task_id': tid,
                    'game': game,
                    'turn_id': turn,
                    'messages': deepcopy(messages),
                    'generation': {'max_new_tokens': args.max_new_tokens, 'temperature': 0.0, 'repetition_penalty': 1.0},
                }
                requests_log.append(req)

                snap = prefill_snapshot(ref_b, req)
                res = run_batched_decode(ref_b, 'dflash_c3', [snap], temperature=0.0)
                out_ids = res['tokens'][0]
                out_text = tok.decode(out_ids, skip_special_tokens=True)
                act = parse_gemma_balrog_action(out_text, allowed_actions)
                messages.append({'role': 'assistant', 'content': out_text})

                next_img = img_dir / f'{turn + 1:03d}.png'
                ev = {
                    'turn': turn,
                    'prompt_len': snap['prompt_len'],
                    'output_tokens': len(out_ids),
                    'output_text': out_text,
                    'action': act,
                    'decode_seconds': res['decode_seconds'],
                }

                if act is not None and act in allowed_actions:
                    feedback = ''
                    sr = bridge.call({'cmd': 'step', 'action': act, 'out_img': str(next_img)})
                    obs_text = sr['text']
                    sig_hist.append(sr['sig'])
                    sig_counts[sr['sig']] += 1
                    im_md5 = hashlib.md5(next_img.read_bytes()).hexdigest()
                    img_hist.append(im_md5)
                    img_counts[im_md5] += 1
                    unique_sigs.add(sr['sig'])
                    ev.update(
                        reward=sr['reward'],
                        done=sr['done'],
                        truncated=sr['truncated'],
                        success=sr['success'],
                        sig=sr['sig'],
                    )
                    events_log.append(ev)
                    if sr['done'] or sr['truncated']:
                        won = bool(sr['success'])
                        termination = 'environment_success' if won else ('environment_limit' if sr['truncated'] else 'environment_failure')
                        (img_dir / 'terminal.png').write_bytes(next_img.read_bytes())
                        full_nxt = img_dir / f'full_{next_img.name}'
                        if full_nxt.exists():
                            (img_dir / 'full_terminal.png').write_bytes(full_nxt.read_bytes())
                        break
                    # General cycle abort: catches 1/2/3/4-cycles cleanly
                    if args.track.startswith('baba'):
                        if img_counts[im_md5] >= 4:
                            termination = 'stuck_cycle'
                            break
                    else:
                        if sig_counts[sr['sig']] >= 5:
                            termination = 'stuck_cycle'
                            break
                        if len(img_hist) >= 12 and len(set(img_hist[-12:])) <= 2 and turn >= 18:
                            termination = 'stuck_img_cycle'
                            break
                else:
                    invalid_cnt += 1
                    next_img.write_bytes(img_path.read_bytes())
                    feedback = f'Invalid action. Must end with <|FINAL|>one of {allowed_actions}<|END|>.'
                    ev.update(reward=0.0, done=False, truncated=False, success=False)
                    events_log.append(ev)
                    if invalid_cnt >= 4:
                        termination = 'too_many_invalid'
                        break

                del snap
                gc.collect()
                torch.cuda.empty_cache()

            summary = {
                'task_id': tid,
                'game': game,
                'seed': seed,
                'goal': goal,
                'success': won,
                'termination': termination,
                'turns': len(events_log),
                'unique_states': len(unique_sigs),
                'invalid_outputs': invalid_cnt,
                'final_prompt_len': events_log[-1]['prompt_len'] if events_log else 0,
                'total_output_tokens': sum(e['output_tokens'] for e in events_log),
                'wall_seconds': round(time.perf_counter() - t_ep, 1),
            }
            (ep_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
            with (ep_dir / 'requests.jsonl').open('w') as f:
                for r in requests_log:
                    f.write(json.dumps(r) + '\n')
            with (ep_dir / 'events.jsonl').open('w') as f:
                for e in events_log:
                    f.write(json.dumps(e) + '\n')

            tag = 'SOLVED!!!' if won else termination
            print(
                f'[rollout {args.track:8s} | {idx+1:2d}/{len(tasks)}] {tid:44s} -> {tag:19s} '
                f'turns={summary["turns"]:2d} uniq={summary["unique_states"]:2d} '
                f'L_end={summary["final_prompt_len"]:5d} tok={summary["total_output_tokens"]:4d} ({summary["wall_seconds"]}s)',
                flush=True,
            )
    finally:
        bridge.close()


def run_record_shard(args):
    import torch
    ep_dir = args.episode_dir
    reqs = [json.loads(l) for l in (ep_dir / 'requests.jsonl').open() if l.strip()]
    evs = [json.loads(l) for l in (ep_dir / 'events.jsonl').open() if l.strip()]
    n_turns = len(reqs)
    indices = [i for i in range(n_turns) if i % args.num_shards == args.shard_idx]

    print(f'[record shard={args.shard_idx}] Loading Gemma 4 12B backends for {len(indices)}/{n_turns} turns...', flush=True)
    backends = build_gemma_backends()
    ref_b = backends['eagle3_c3']
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_wall = time.perf_counter()
    for step_k, tidx in enumerate(indices):
        out_f = args.out_dir / f'turn_{tidx:02d}.json'
        req = deepcopy(reqs[tidx])
        req['generation'] = {
            'max_new_tokens': min(int(req.get('generation', {}).get('max_new_tokens', args.max_new_tokens)), args.max_new_tokens),
            'temperature': 0.0,
            'repetition_penalty': 1.0,
        }
        t0 = time.perf_counter()
        snap = prefill_snapshot(ref_b, req)

        rot = tidx % len(METHODS)
        order = list(METHODS[rot:]) + list(METHODS[:rot])
        runs = {}
        for m in order:
            runs[m] = decode_single_with_events(backends[m], m, snap)

        ar_ids = runs['ar']['token_ids']
        for r in runs.values():
            r['exact_match_ar'] = (r['token_ids'] == ar_ids)

        record = {
            'turn_idx': tidx,
            'turn_num': tidx + 1,
            'action': evs[tidx]['action'],
            'image_name': f'{tidx:03d}.png',
            'runs': {m: runs[m] for m in METHODS},
        }
        out_f.write_text(json.dumps(record))
        ad = runs['ar']['decode_seconds']
        parts = []
        for m in ('eagle3', 'eagle3_c3', 'dflash', 'dflash_c3'):
            r = runs[m]
            acc = r['accepted_total'] / max(1, r['cycles'])
            sp = ad / max(1e-9, r['decode_seconds'])
            parts.append(f'{m}={acc:.1f}/{sp:.2f}x({"OK" if r["exact_match_ar"] else "DIFF"})')
        print(
            f'[record s{args.shard_idx} | {step_k+1:2d}/{len(indices)} | {(time.perf_counter()-t_wall)/60:.1f}m] '
            f'T{tidx+1:02d} L={snap["prompt_len"]:5d} KV={int(snap["keep_rows_cpu"].numel()):4d} out={len(ar_ids):3d} '
            f'AR={ad:.2f}s ({time.perf_counter()-t0:.1f}s) | ' + ' '.join(parts),
            flush=True,
        )
        del snap
        gc.collect()
        torch.cuda.empty_cache()


def run_merge(args):
    ep_dir = args.episode_dir
    ep_sum = json.loads((ep_dir / 'summary.json').read_text())
    turns = [json.loads(jf.read_text()) for jf in sorted(args.out_dir.glob('turn_*.json'))]
    turns.sort(key=lambda x: x['turn_idx'])
    n_turns = len(turns)
    totals = {}
    for m in METHODS:
        dec = sum(t['runs'][m]['decode_seconds'] for t in turns)
        out_tok = sum(t['runs'][m]['output_tokens'] for t in turns)
        cyc = sum(t['runs'][m]['cycles'] for t in turns)
        acc = sum(t['runs'][m]['accepted_total'] for t in turns)
        exact = sum(1 for t in turns if t['runs'][m]['exact_match_ar'])
        totals[m] = {
            'total_decode_seconds': round(dec, 3),
            'total_output_tokens': out_tok,
            'tok_per_sec': round(out_tok / max(1e-9, dec), 2),
            'mean_accepted': round(acc / max(1, cyc), 2),
            'exact_turns': exact,
        }
    ar_dec = totals['ar']['total_decode_seconds']
    for m in METHODS:
        totals[m]['speedup'] = round(ar_dec / totals[m]['total_decode_seconds'], 2)

    bundle = {
        'task_id': ep_sum['task_id'],
        'game': ep_sum['game'],
        'goal': ep_sum.get('goal') or ep_sum.get('public_goal', ''),
        'model': 'Gemma 4 12B',
        'benchmark': 'BALROG',
        'success': bool(ep_sum['success']),
        'num_turns': n_turns,
        'episode_summary': ep_sum,
        'totals': totals,
        'turns': turns,
    }
    out_path = args.out_dir / 'gemma4_balrog_demo_trace.json'
    out_path.write_text(json.dumps(bundle))
    print(f'[merge] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {n_turns} turns, success={bundle["success"]})')
    for m in METHODS:
        st = totals[m]
        print(f'  {m:12s}: decode={st["total_decode_seconds"]:6.2f}s  tok/s={st["tok_per_sec"]:5.2f}  '
              f'acc={st["mean_accepted"]:5.2f}  speedup={st["speedup"]:4.2f}x  exact={st["exact_turns"]}/{n_turns}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['rollout', 'record', 'merge'], required=True)
    p.add_argument('--track', choices=['babyai', 'baba', 'minihack', 'minihack_b', 'baba_long', 'baba_fast', 'minihack_nav', 'minihack_r3_maze', 'minihack_lava_room', 'minihack_mapped', 'minihack_long_a', 'minihack_long_b', 'maze9_gold_0', 'maze9_gold_1', 'maze9_gold_2', 'grandforest', 'exploremaze', 'hidenseek'], default='babyai')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--episode-dir', type=Path, default=None)
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=3)
    p.add_argument('--max-turns', type=int, default=45)
    p.add_argument('--max-new-tokens', type=int, default=256)
    args = p.parse_args()

    if args.mode == 'rollout':
        run_rollout(args)
    elif args.mode == 'record':
        assert args.episode_dir is not None
        run_record_shard(args)
    else:
        assert args.episode_dir is not None
        run_merge(args)


if __name__ == '__main__':
    main()
