#!/usr/bin/env python3
"""Live Gemma 4 12B Sokoban rollout & 5-way exact per-cycle GPU trace recorder for ReTurn demo video.

Modes:
  --mode rollout : Roll out official VAGEN Sokoban puzzles LIVE with Gemma 4 12B (dflash_c3, lossless)
                   to collect genuine multi-turn solved trajectories (success=True, ideally 15-40 turns).
  --mode record  : Record exact per-cycle GPU timestamps across all 5 methods (ar, eagle3, eagle3_c3,
                   dflash, dflash_c3) for every turn of a chosen solved episode using 1x prefill snapshot.
  --mode merge   : Merge per-turn trace JSON files into gemma4_sokoban_demo_trace.json.
"""
import argparse
from collections import deque
from copy import deepcopy
import gc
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
    _suppress_logits,
    build_gemma_backends,
    prefill_snapshot,
    restore_batched_rollback_cache,
    run_batched_decode,
)
from sdbench.sokoban_agent import ACTIONS, INSTRUCTION, observation_message, parse_action

SOKOBAN_PYTHON = ROOT / 'envs/sokoban/bin/python'
ENV_HELPER = ROOT / 'scripts/method/sokoban_env_helper.py'
SAMPLES_JSON = ROOT / 'outputs/data/sokoban/vagen-6x6-box1-min5-v1/samples.json'


def bfs_sokoban(st):
    fixed, state = st['room_fixed'], st['room_state']
    H, W = len(fixed), len(fixed[0])
    pr = pc = br = bc = tr = tc = None
    for r in range(H):
        for c in range(W):
            if fixed[r][c] == 2:
                tr, tc = r, c
            if state[r][c] == 5:
                pr, pc = r, c
            if state[r][c] in (3, 4):
                br, bc = r, c
    q = deque([(pr, pc, br, bc, 0)])
    seen = {(pr, pc, br, bc)}
    while q:
        pr, pc, br, bc, d = q.popleft()
        if (br, bc) == (tr, tc):
            return d
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = pr + dr, pc + dc
            if fixed[nr][nc] == 0:
                continue
            nbr, nbc = br, bc
            if (nr, nc) == (br, bc):
                nbr, nbc = br + dr, bc + dc
                if fixed[nbr][nbc] == 0:
                    continue
            key = (nr, nc, nbr, nbc)
            if key not in seen:
                seen.add(key)
                q.append((nr, nc, nbr, nbc, d + 1))
    return -1


def parse_gemma_action(text):
    """Parse Sokoban action cleanly after stripping Gemma special turn tokens."""
    clean = text.replace('<turn|>', '').replace('<eos>', '').strip()
    try:
        return parse_action(clean)
    except Exception:
        pass
    m = re.search(r'<\|FINAL\|>\s*(up|down|left|right)\s*<\|END\|>', clean, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    m2 = re.findall(r'\b(up|down|left|right)\b', clean[-80:], re.IGNORECASE)
    if m2:
        return m2[-1].lower()
    return None


def decode_pieces(tokenizer, token_ids):
    pieces = []
    prev = ''
    acc = []
    for tid in token_ids:
        acc.append(tid)
        cur = tokenizer.decode(acc, skip_special_tokens=True)
        pieces.append(cur[len(prev):])
        prev = cur
    return pieces


class SokobanBridge:
    def __init__(self):
        self.proc = subprocess.Popen(
            [str(SOKOBAN_PYTHON), '-u', str(ENV_HELPER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def call(self, payload):
        self.proc.stdin.write(json.dumps(payload) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('Sokoban helper exited unexpectedly')
        return json.loads(line)

    def close(self):
        try:
            self.call({'cmd': 'close'})
        except Exception:
            pass
        self.proc.wait(timeout=5)


def run_rollout_shard(args):
    import torch
    raw_samples = json.loads(SAMPLES_JSON.read_text())
    if isinstance(raw_samples, dict):
        raw_samples = raw_samples.get('samples', list(raw_samples.values()))

    # Sort hardest puzzles first (9-step, 8-step, 7-step, 6-step optimal BFS) so solved episodes have rich long horizons!
    scored = []
    for s in raw_samples:
        st = json.loads(Path(s['initial_state']).read_text())
        scored.append((bfs_sokoban(st), s))
    scored.sort(key=lambda x: (-x[0], x[1]['task_id']))
    # Select top 18 puzzles (includes all 9-step, all 8-step, and top 7-step puzzles)
    chosen = scored[:args.num_puzzles]
    my_puzzles = [chosen[i] for i in range(len(chosen)) if i % args.num_shards == args.shard_idx]

    print(f'[rollout shard={args.shard_idx}] Loading Gemma 4 12B + DFlash ReTurn for {len(my_puzzles)} puzzles...', flush=True)
    backends = build_gemma_backends()
    ref_b = backends['dflash_c3']
    tok = ref_b.processor.tokenizer
    bridge = SokobanBridge()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        for idx, (opt_steps, sample) in enumerate(my_puzzles):
            tid = sample['task_id']
            ep_dir = args.out_dir / tid
            img_dir = ep_dir / 'images'
            img_dir.mkdir(parents=True, exist_ok=True)

            t_ep = time.perf_counter()
            img0 = img_dir / '000.png'
            bridge.call({'cmd': 'reset', 'state_path': sample['initial_state'], 'out_img': str(img0)})

            messages = [{'role': 'system', 'content': INSTRUCTION}]
            feedback = ''
            requests_log = []
            events_log = []
            won = False
            termination = 'turn_limit'
            box_pushes = 0
            moved_steps = 0

            for turn in range(args.max_turns):
                img_path = img_dir / f'{turn:03d}.png'
                messages.append(observation_message(img_path, feedback, turn))
                req = {
                    'request_id': f'{tid}/turn-{turn:03d}/full_history',
                    'benchmark': 'vagen-sokoban-stage2',
                    'task_id': tid,
                    'turn_id': turn,
                    'messages': deepcopy(messages),
                    'generation': {'max_new_tokens': 384, 'temperature': 0.0, 'repetition_penalty': 1.0},
                }
                requests_log.append(req)

                snap = prefill_snapshot(ref_b, req)
                res = run_batched_decode(ref_b, 'dflash_c3', [snap], temperature=0.0)
                out_ids = res['tokens'][0]
                out_text = tok.decode(out_ids, skip_special_tokens=True)
                act = parse_gemma_action(out_text)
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
                if act in ACTIONS:
                    step_r = bridge.call({'cmd': 'step', 'action': act, 'out_img': str(next_img)})
                    feedback = step_r['feedback']
                    ev.update(
                        feedback=feedback,
                        moved_player=step_r['moved_player'],
                        moved_box=step_r['moved_box'],
                        won=step_r['won'],
                        done=step_r['done'],
                    )
                    if step_r['moved_player']:
                        moved_steps += 1
                    if step_r['moved_box']:
                        box_pushes += 1
                    events_log.append(ev)
                    if step_r['won']:
                        won = True
                        termination = 'environment_success'
                        # Save terminal.png copy too
                        (img_dir / 'terminal.png').write_bytes(next_img.read_bytes())
                        break
                    if step_r['done']:
                        termination = 'environment_done'
                        break
                else:
                    # Copy same frame if invalid action
                    next_img.write_bytes(img_path.read_bytes())
                    feedback = 'Invalid action format. Please end with <|FINAL|>up|down|left|right<|END|>.'
                    ev.update(feedback=feedback, moved_player=False, moved_box=False, won=False, done=False)
                    events_log.append(ev)

                del snap
                gc.collect()
                torch.cuda.empty_cache()

            summary = {
                'task_id': tid,
                'opt_bfs_steps': opt_steps,
                'success': won,
                'termination': termination,
                'turns': len(events_log),
                'moved_steps': moved_steps,
                'box_pushes': box_pushes,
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
                f'[rollout s{args.shard_idx} | {idx+1}/{len(my_puzzles)}] {tid} (opt={opt_steps}) '
                f'-> {tag:19s} turns={summary["turns"]:2d} moved={moved_steps:2d} pushes={box_pushes:2d} '
                f'L_end={summary["final_prompt_len"]:5d} ({summary["wall_seconds"]}s)',
                flush=True,
            )
    finally:
        bridge.close()


def decode_single_with_events(backend, method, snap):
    """Exact single-request greedy decode (B=1, T=0) with per-cycle CUDA-synchronized timestamps."""
    import torch
    from transformers import DynamicCache
    from deepspec.modeling.eagle3.common import extract_eagle3_context_feature
    from deepspec.modeling.dspark.common import extract_context_feature
    from sdbench.backends.gemma_return import dflash_backbone

    dev = backend.device
    tok = backend.processor.tokenizer
    prompt_len = int(snap['prompt_len'])
    eos = set(snap['generation']['eos_token_ids'])
    suppress = snap['generation']['suppress_tokens']
    budget = int(snap['generation']['max_new_tokens'])

    logits0 = _suppress_logits(snap['root_logits_cpu'].to(dev), suppress)
    root = int(logits0.argmax(dim=-1).item())

    target_cache, _Lmax = restore_batched_rollback_cache([snap])
    target_mask = torch.ones((1, prompt_len), dtype=torch.long, device=dev)
    target_pos = torch.tensor([prompt_len], dtype=torch.long, device=dev)

    is_eagle = method.startswith('eagle3')
    is_dflash = method.startswith('dflash')
    use_c3 = method.endswith('_c3')
    proposer = backend.proposer
    draft_model = proposer.draft_model if proposer is not None else None
    signals = snap['signal_cpu'].to(dev).unsqueeze(1) if use_c3 else None  # [1, 1, 16]

    draft_cache = None
    draft_pos_cur = None
    draft_hidden = None
    dflash_ctx = None
    dflash_ctx_pos = None
    draft_kv_len = 0
    eagle_init_payload = None

    if is_eagle or is_dflash:
        rows_cpu = snap['keep_rows_cpu'] if use_c3 else None
        hs_tuple = [None] * snap['n_hidden_slots']
        for idx, tensor_cpu in snap['hidden_by_idx_cpu'].items():
            hs_tuple[idx] = (tensor_cpu[:, rows_cpu].to(dev) if use_c3 else tensor_cpu.to(dev))
        raw_h = (extract_eagle3_context_feature(tuple(hs_tuple), draft_model.target_layer_ids)
                 if is_eagle else extract_context_feature(tuple(hs_tuple), draft_model.target_layer_ids))
        del hs_tuple
        if is_eagle:
            proj_h = draft_model.project_hidden_states(raw_h)
            ids_b = snap['input_ids_cpu'].to(dev)
            shifted = torch.cat([ids_b[:, 1:], torch.tensor([[root]], dtype=torch.long, device=dev)], dim=1)
            if use_c3:
                shifted = shifted[:, rows_cpu.to(dev)]
            draft_kv_len = int(proj_h.shape[1])
            d_pos_init = torch.arange(draft_kv_len, dtype=torch.long, device=dev).unsqueeze(0)
            eagle_init_payload = (proj_h, shifted, d_pos_init)
        else:
            proj_h = draft_model.hidden_norm(draft_model.fc(raw_h))
            draft_kv_len = int(proj_h.shape[1])
            dflash_ctx = proj_h
            dflash_ctx_pos = torch.arange(draft_kv_len, dtype=torch.long, device=dev).unsqueeze(0)
        draft_cache = DynamicCache()
        draft_pos_cur = torch.tensor([draft_kv_len], dtype=torch.long, device=dev)

    tokens_out = []
    events = []
    accepted_total = 0
    cycles = 0
    stop_reason = None

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    if root in eos or budget == 1:
        tokens_out.append(root)
        events.append({'t': 0.0, 'tokens': [root], 'accepted': 0, 'is_root': True})
        stop_reason = 'eos' if root in eos else 'length'
    else:
        with torch.inference_mode(), backend._attention_context():
            if is_eagle:
                proj_h, shifted, d_pos_init = eagle_init_payload
                out_init = draft_model(
                    hidden_states=proj_h, input_ids=shifted, position_ids=d_pos_init,
                    attention_mask=None, past_key_values=draft_cache, use_cache=True,
                )
                draft_hidden = out_init[:, -1:, :]
                del out_init, eagle_init_payload, proj_h, shifted, d_pos_init

            while stop_reason is None:
                if method == 'ar':
                    tokens_out.append(root)
                    if not events:
                        events.append({'t': 0.0, 'tokens': [root], 'accepted': 0, 'is_root': True})
                    step_in = torch.tensor([[root]], dtype=torch.long, device=dev)
                    target_mask = torch.cat([target_mask, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)
                    out = backend._decode_target(
                        input_ids=step_in, attention_mask=target_mask, position_ids=target_pos.unsqueeze(1),
                        past_key_values=target_cache, use_cache=True, logits_to_keep=1,
                    )
                    logits = _suppress_logits(out.logits[:, -1:], suppress)
                    r_next = int(logits[:, 0].argmax(dim=-1).item())
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t_start
                    target_pos += 1
                    root = r_next
                    cycles += 1
                    rem = budget - len(tokens_out)
                    if r_next in eos or rem <= 1:
                        tokens_out.append(r_next)
                        events.append({'t': round(dt, 5), 'tokens': [r_next], 'accepted': 0})
                        stop_reason = 'eos' if r_next in eos else 'length'
                    else:
                        events.append({'t': round(dt, 5), 'tokens': [r_next], 'accepted': 0})
                    continue

                # Speculative cycle
                root_t = torch.tensor([root], dtype=torch.long, device=dev)
                if is_eagle:
                    K = int(proposer.max_proposal_tokens)
                    cache_len_before = int(draft_cache.get_seq_length())
                    cand_list = [root_t.unsqueeze(1)]
                    prop_h = draft_hidden
                    step_pos = draft_pos_cur.clone()
                    for j in range(K):
                        d_logits = _suppress_logits(draft_model.compute_logits(prop_h), suppress)
                        nxt_tok = d_logits.argmax(dim=-1)
                        cand_list.append(nxt_tok)
                        if int(nxt_tok[0, 0].item()) in eos:
                            break
                        if j + 1 < K:
                            prop_h = draft_model(
                                hidden_states=prop_h, input_ids=nxt_tok, position_ids=step_pos.unsqueeze(1),
                                attention_mask=None, past_key_values=draft_cache, use_cache=True,
                            )
                            step_pos = step_pos + 1
                    candidates = torch.cat(cand_list, dim=1)
                else:
                    block = int(proposer.max_proposal_tokens)
                    draft_in = torch.full((1, block), int(draft_model.mask_token_id), dtype=torch.long, device=dev)
                    draft_in[:, 0] = root_t
                    past_d = int(draft_cache.get_seq_length())
                    ctx_len = int(dflash_ctx.shape[1])
                    block_pos = draft_pos_cur.unsqueeze(1) + torch.arange(block, dtype=torch.long, device=dev).unsqueeze(0)
                    pos_all = torch.cat([dflash_ctx_pos, block_pos], dim=1)
                    block_hidden = dflash_backbone(
                        draft_model,
                        noise_embedding=draft_model.embed_tokens(draft_in),
                        context=dflash_ctx,
                        position_ids=pos_all,
                        attention_mask=None,
                        past_key_values=draft_cache,
                        use_cache=True,
                        is_causal=False,
                    )
                    draft_cache.crop(past_d + ctx_len)
                    d_logits = _suppress_logits(draft_model.compute_logits(block_hidden), suppress)
                    candidates = torch.cat([root_t.unsqueeze(1), d_logits.argmax(dim=-1)], dim=1)

                cand_len = int(candidates.shape[1])
                verify_pos = target_pos.unsqueeze(1) + torch.arange(cand_len, dtype=torch.long, device=dev).unsqueeze(0)
                verify_mask = torch.cat([target_mask, torch.ones((1, cand_len), dtype=torch.long, device=dev)], dim=1)
                prev_tcache_len = int(target_cache.get_seq_length())
                t_out = backend._decode_target(
                    input_ids=candidates, attention_mask=verify_mask, position_ids=verify_pos,
                    past_key_values=target_cache, use_cache=True, output_hidden_states=True,
                )
                t_logits = _suppress_logits(t_out.logits, suppress)
                preds = t_logits.argmax(dim=-1)
                acc = int((candidates[:, 1:] == preds[:, :-1]).long().cumprod(dim=1).sum().item())
                r_next = int(preds[0, acc].item())

                seq_commit = [root] + candidates[0, 1:acc + 1].tolist()
                rem = budget - len(tokens_out)
                committed = []
                stopped = None
                for tok_id in seq_commit:
                    committed.append(tok_id)
                    if tok_id in eos:
                        stopped = 'eos'
                        break
                    if len(committed) >= rem:
                        stopped = 'length'
                        break
                acc_in_cycle = max(0, len(committed) - 1)
                accepted_total += acc_in_cycle
                tokens_out.extend(committed)
                cycles += 1

                if stopped is not None:
                    stop_reason = stopped
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t_start
                    events.append({'t': round(dt, 5), 'tokens': committed, 'accepted': acc_in_cycle})
                    break

                count = acc + 1
                root = r_next
                target_pos += count
                rem2 = budget - len(tokens_out)
                if r_next in eos or rem2 <= 1:
                    tokens_out.append(r_next)
                    stop_reason = 'eos' if r_next in eos else 'length'
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t_start
                    events.append({'t': round(dt, 5), 'tokens': committed + [r_next], 'accepted': acc_in_cycle})
                    break

                target_cache.crop(prev_tcache_len + count)
                target_mask = torch.cat([target_mask, torch.ones((1, count), dtype=torch.long, device=dev)], dim=1)

                if is_eagle:
                    draft_cache.crop(cache_len_before)
                    raw_h = extract_eagle3_context_feature(t_out.hidden_states, draft_model.target_layer_ids)[:, :count, :]
                    proj_h = draft_model.project_hidden_states(raw_h)
                    if use_c3:
                        proj_h = (proj_h.float() - proposer.rectifier(proj_h.float(), signals)).to(proj_h.dtype)
                    committed_ids = torch.zeros((1, count), dtype=torch.long, device=dev)
                    if count > 1:
                        committed_ids[0, :count - 1] = candidates[0, 1:count]
                    committed_ids[0, count - 1] = root
                    upd_pos = draft_pos_cur.unsqueeze(1) + torch.arange(count, dtype=torch.long, device=dev).unsqueeze(0)
                    out_upd = draft_model(
                        hidden_states=proj_h, input_ids=committed_ids, position_ids=upd_pos,
                        attention_mask=None, past_key_values=draft_cache, use_cache=True,
                    )
                    draft_hidden = out_upd[:, -1:, :]
                    draft_pos_cur += count
                else:
                    raw_h = extract_context_feature(t_out.hidden_states, draft_model.target_layer_ids)[:, :count, :]
                    proj_h = draft_model.hidden_norm(draft_model.fc(raw_h))
                    if use_c3:
                        proj_h = (proj_h.float() - proposer.rectifier(proj_h.float(), signals)).to(proj_h.dtype)
                    dflash_ctx = proj_h
                    dflash_ctx_pos = draft_pos_cur.unsqueeze(1) + torch.arange(count, dtype=torch.long, device=dev).unsqueeze(0)
                    draft_pos_cur += count

                torch.cuda.synchronize()
                dt = time.perf_counter() - t_start
                events.append({'t': round(dt, 5), 'tokens': committed, 'accepted': acc_in_cycle})

    torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - t_start

    # Attach exact decoded text per event
    assert sum(len(e['tokens']) for e in events) == len(tokens_out), (
        f'event token mismatch: {sum(len(e["tokens"]) for e in events)} vs {len(tokens_out)}'
    )
    all_pieces = decode_pieces(tok, tokens_out)
    ptr = 0
    for ev in events:
        k = len(ev['tokens'])
        ev['text'] = ''.join(all_pieces[ptr:ptr + k])
        ptr += k

    for lyr in target_cache.layers:
        lyr.reset()
    del target_cache
    if draft_cache is not None:
        del draft_cache
    torch.cuda.empty_cache()

    return {
        'method': method,
        'prompt_len': prompt_len,
        'draft_kv_len': draft_kv_len,
        'decode_seconds': decode_seconds,
        'output_tokens': len(tokens_out),
        'token_ids': tokens_out,
        'output_text': tok.decode(tokens_out, skip_special_tokens=True),
        'stop_reason': stop_reason,
        'cycles': cycles,
        'accepted_total': accepted_total,
        'events': events,
    }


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
        req = reqs[tidx]
        t0 = time.perf_counter()
        snap = prefill_snapshot(ref_b, req)

        # Rotate method order across turns for thermal fairness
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
            'feedback': evs[tidx].get('feedback', ''),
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
            f'[record s{args.shard_idx} | {step_k+1}/{len(indices)} | {(time.perf_counter()-t_wall)/60:.1f}m] '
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
        'model': 'Gemma 4 12B',
        'benchmark': 'VAGEN Sokoban',
        'success': bool(ep_sum['success']),
        'num_turns': n_turns,
        'episode_summary': ep_sum,
        'totals': totals,
        'turns': turns,
    }
    out_path = args.out_dir / 'gemma4_sokoban_demo_trace.json'
    out_path.write_text(json.dumps(bundle))
    print(f'[merge] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {n_turns} turns, success={bundle["success"]})')
    for m in METHODS:
        st = totals[m]
        print(f'  {m:12s}: decode={st["total_decode_seconds"]:6.2f}s  tok/s={st["tok_per_sec"]:5.2f}  '
              f'acc={st["mean_accepted"]:5.2f}  speedup={st["speedup"]:4.2f}x  exact={st["exact_turns"]}/{n_turns}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['rollout', 'record', 'merge'], required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--episode-dir', type=Path, default=None)
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=3)
    p.add_argument('--num-puzzles', type=int, default=18)
    p.add_argument('--max-turns', type=int, default=45)
    args = p.parse_args()

    if args.mode == 'rollout':
        run_rollout_shard(args)
    elif args.mode == 'record':
        assert args.episode_dir is not None
        run_record_shard(args)
    else:
        assert args.episode_dir is not None
        run_merge(args)


if __name__ == '__main__':
    main()
