#!/usr/bin/env python3
"""Record exact real per-cycle GPU decode traces for the solved 40-turn MiniHack trajectory on Qwen3.5-9B.

Trajectory: balrog-fresh-minihack-corridorbattle-dark-s1465686071 (40 turns, environment_success=True,
invalid_outputs=0, 40 live dungeon screenshots 000.png..039.png).

For each turn t in 0..39, records paired runs on the same GPU pair of:
  - ar              : Greedy autoregressive decoding on Qwen3.5-9B (1.00x baseline & exactness oracle)
  - eagle3_native   : Native full-history EAGLE-3 chain speculative decoding
  - eagle3_return   : EAGLE-3 + ReTurn (K=2 compaction + visually gated rectification)
  - mmflash_native  : Native full-history MMFlash full-attention block drafter
  - mmflash_return  : MMFlash + ReTurn (K=2 compaction + visually gated rectification)
  - dflash_native   : Native full-history DFlash sliding-window block drafter
  - dflash_return   : DFlash + ReTurn (K=2 compaction + visually gated rectification)

Captures exact per-cycle CUDA-synchronized timestamps, emitted token IDs & decoded text fragments,
draft-accepted counts, full prompt length, actual draft KV length, and verifies 100% token-for-token
exact match against autoregressive output on every turn.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path('/home/weiyiliang/project/multimodal_agent_spec')
sys.path.insert(0, str(ROOT))

TASK_JSONL = (
    ROOT / 'outputs/data/balrog-qwen35/'
    '20261119-142022-qwen35-fp32-main-balrog-deeb4b/tasks/'
    'balrog-fresh-minihack-corridorbattle-dark-s1465686071.jsonl'
)
EVENTS_JSONL = (
    ROOT / 'outputs/experiments/formal/agent-sd-method/'
    '20261119-142022-qwen35-fp32-main-balrog-deeb4b/episodes/'
    'balrog-fresh-minihack-corridorbattle-dark-s1465686071/events.jsonl'
)
RUN_CONFIG = (
    ROOT / 'outputs/experiments/formal/agent-sd-method/'
    '20261121-181915-qwen35-return-balrog-200-047c18/run.json'
)

DEFAULT_VARIANTS = (
    'ar',
    'eagle3_native',
    'mmflash_native',
    'mmflash_return',
    'dflash_native',
    'dflash_return',
)


def decode_pieces(tokenizer, token_ids):
    """Decode each token cleanly for streaming display (incremental diff avoids broken BPE spaces)."""
    pieces = []
    prev = ''
    acc = []
    for tid in token_ids:
        acc.append(tid)
        cur = tokenizer.decode(acc, skip_special_tokens=True)
        pieces.append(cur[len(prev):])
        prev = cur
    return pieces


def clone_target_cache(cache, num_layers, linear_layers):
    """Exact snapshot of Qwen3.5 hybrid DynamicCache (matching qwen35_history.py)."""
    from copy import copy, deepcopy
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer
    layers = []
    for layer in cache.layers:
        if type(layer) is DynamicLayer:
            layers.append(copy(layer))
        elif type(layer) is LinearAttentionLayer:
            layers.append(deepcopy(layer))
        else:
            raise TypeError(f'Unsupported Qwen3.5 cache layer: {type(layer)}')
    return layers


def restore_target_cache(config, snap, linear_layers):
    """Restore an exact fresh DynamicCache copy from snapshot."""
    from copy import copy, deepcopy
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer
    cache = DynamicCache(config=config)
    cache.layers = [
        copy(l) if type(l) is DynamicLayer else deepcopy(l)
        for l in snap
    ]
    return cache


def prefill_all_once(engine, request, bench, history=None):
    """Run target prefill ONCE per turn (with exact RolloutHistory prefix reuse across turns)."""
    import torch
    from transformers import DynamicCache
    from scripts.method.qwen35_baselines import sync

    if history is not None:
        history.begin(request, bench, 'shared')
    inputs = engine.encode(request, bench, history)
    ids = inputs.input_ids
    start = int(ids.shape[1])
    limit = int(request['generation']['max_new_tokens'])

    # Capture union of all active drafter target_layer_ids in a single target prefill!
    all_layers = sorted({i for d in engine.drafts.values() for i in d.target_layer_ids})
    layer_dim = engine.lm.config.hidden_size
    engine.active = tuple(all_layers)

    keep, groups = engine.layout(ids[0])
    rows = keep.nonzero().flatten()

    cache = DynamicCache(config=engine.target.config)
    sync()
    t0 = time.perf_counter()
    if engine.correctors:
        with engine.measure_mass(groups):
            root, ctx_all, delta = engine.prefill(inputs, cache, history)
            sig = engine.signal(ids.device)
    else:
        root, ctx_all, delta = engine.prefill(inputs, cache, history)
        sig = None
    sync()
    t1 = time.perf_counter()

    # Split ctx_all back into per-layer dict so each drafter gets its exact target_layer_ids
    per_layer = {}
    if ctx_all is not None:
        per_layer = {lid: ctx_all[:, :, k * layer_dim:(k + 1) * layer_dim] for k, lid in enumerate(all_layers)}
    linear_set = set(engine.linear)
    cache_snap = clone_target_cache(cache, len(engine.lm.layers), linear_set)
    del cache, ctx_all

    return {
        'ids': ids,
        'start': start,
        'limit': limit,
        'root': root,
        'delta': delta,
        'rows': rows,
        'sig': sig,
        'per_layer': per_layer,
        'cache_snap': cache_snap,
        'linear_set': linear_set,
        'prefill_seconds': t1 - t0,
    }


def record_ar_from_snap(engine, snap):
    import torch
    from scripts.method.qwen35_baselines import sync

    tok = engine.processor.tokenizer
    ids = snap['ids']
    start = snap['start']
    limit = snap['limit']
    delta = snap['delta']
    root = snap['root']
    engine.active = ()
    cache = restore_target_cache(engine.target.config, snap['cache_snap'], snap['linear_set'])

    out = [root]
    events = [{'t': 0.0, 'tokens': [root], 'accepted': 0, 'is_root': True}]
    cur = root
    pos_idx = start

    sync()
    t_mid = time.perf_counter()
    while len(out) < limit and cur not in engine.stop:
        block = ids.new_tensor([[cur]])
        pos = torch.arange(pos_idx + delta, pos_idx + delta + 1, device=ids.device)[None, None].expand(3, 1, -1)
        h, _ = engine.forward(cache, engine.embed(block), pos)
        cur = int(engine.head(h.to(ids.device)).argmax(-1)[0, 0])
        sync()
        dt = time.perf_counter() - t_mid
        out.append(cur)
        events.append({'t': round(dt, 5), 'tokens': [cur], 'accepted': 0})
        pos_idx += 1
        if cur in engine.stop or len(out) == limit:
            break
    sync()
    t_end = time.perf_counter()

    all_pieces = decode_pieces(tok, out)
    ptr = 0
    for ev in events:
        k = len(ev['tokens'])
        ev['text'] = ''.join(all_pieces[ptr:ptr + k])
        ptr += k

    del cache
    return {
        'method': 'ar',
        'prompt_len': start,
        'draft_kv_len': 0,
        'prefill_seconds': snap['prefill_seconds'],
        'decode_seconds': t_end - t_mid,
        'output_tokens': len(out),
        'token_ids': out,
        'output_text': tok.decode(out, skip_special_tokens=True),
        'cycles': max(1, len(events) - 1),
        'accepted_total': 0,
        'events': events,
    }


def record_sd_from_snap(engine, snap, draft_name, use_return=False):
    import torch
    from scripts.method.qwen35_baselines import DynamicCacheFor, Runner, sync

    tok = engine.processor.tokenizer
    draft = engine.drafts[draft_name]
    net = engine.correctors[draft_name] if use_return else None
    ids = snap['ids']
    start = snap['start']
    limit = snap['limit']
    delta = snap['delta']
    root = snap['root']
    rows = snap['rows']
    s = snap['sig']

    engine.active = tuple(draft.target_layer_ids)
    cache = restore_target_cache(engine.target.config, snap['cache_snap'], snap['linear_set'])
    cache.activate_past_recording()

    ctx = torch.cat([snap['per_layer'][lid] for lid in draft.target_layer_ids], dim=-1)
    if use_return:
        dropped = start - int(rows.numel())
        draft_kv_len = int(rows.numel())
        ctx = ctx.index_select(1, rows)
    else:
        dropped = 0
        draft_kv_len = start

    if draft_name == 'eagle3':
        shifted_full = torch.cat([ids[:, 1:], ids.new_tensor([[root]])], dim=1)
        shifted = shifted_full.index_select(1, rows) if use_return else shifted_full
        attn = draft.midlayer.self_attn
        dcache = engine.embed.weight.new_empty((2, 1, attn.kv_heads, draft_kv_len + limit + 8, attn.head_dim))
    else:
        shifted = None
        dcache = DynamicCacheFor(draft.config)

    out = [root]
    events = [{'t': 0.0, 'tokens': [root], 'accepted': 0, 'is_root': True}]
    accepted_total = 0
    cycles = 0

    def rectify(module, args, h):
        if cycles:
            return h - net(h, s)
        return h

    projection = draft.fc if draft_name == 'eagle3' else draft.hidden_norm
    hook = projection.register_forward_hook(rectify) if use_return else None
    sync()
    t_mid = time.perf_counter()
    try:
        cur_start = start
        cur_root = root
        while len(out) < limit and cur_root not in engine.stop:
            compact = cur_start - dropped
            block = ids.new_tensor([[cur_root]])
            if draft_name == 'eagle3':
                extra = draft.propose(ctx, shifted, engine.embed, dcache, compact, engine.matrix['eagle3_draft_tokens'])
                block = torch.cat([block, extra], 1)
            else:
                block = block.expand(1, draft.block_size).clone()
                block[:, 1:] = draft.mask_token_id
                pos = torch.arange(compact - ctx.shape[1], compact + draft.block_size, device=ids.device)[None]
                hidden = draft(
                    target_hidden=ctx,
                    noise_embedding=engine.embed(block),
                    position_ids=pos,
                    past_key_values=dcache,
                    use_cache=True,
                )
                Runner.crop_to(dcache, compact)
                block[:, 1:] = draft.compute_logits(hidden[:, 1:], engine.head).argmax(-1)

            tpos = torch.arange(cur_start + delta, cur_start + delta + block.shape[1], device=ids.device)[None, None].expand(3, 1, -1)
            snapshot = [cache.layers[i].recurrent_states[0].clone() for i in engine.linear]
            h, ctx = engine.forward(cache, engine.embed(block), tpos)
            post = engine.head(h.to(ids.device)).argmax(-1)
            accepted = int((post[:, :-1] == block[:, 1:]).cumprod(1).sum())
            committed = accepted + 1
            cur_root = int(post[0, accepted])
            new_tokens = block[0, 1:committed].tolist() + [cur_root]
            emitted = []
            acc_in_cycle = 0
            for idx_tok, token in enumerate(new_tokens):
                out.append(token)
                emitted.append(token)
                if idx_tok < accepted:
                    accepted_total += 1
                    acc_in_cycle += 1
                if token in engine.stop or len(out) == limit:
                    break
            cycles += 1
            if not (out[-1] in engine.stop or len(out) == limit):
                if committed < block.shape[1]:
                    Runner.crop_to(cache, cur_start)
                    for i, state in zip(engine.linear, snapshot):
                        cache.layers[i].recurrent_states[0].copy_(state)
                    _, ctx = engine.forward(cache, engine.embed(block[:, :committed]), tpos[..., :committed])
                Runner.crop_to(cache, cur_start + committed)
                ctx = ctx[:, :committed]
                if draft_name == 'eagle3':
                    shifted = ids.new_tensor([new_tokens])
                cur_start += committed
            sync()
            dt = time.perf_counter() - t_mid
            events.append({'t': round(dt, 5), 'tokens': emitted, 'accepted': acc_in_cycle})
            if out[-1] in engine.stop or len(out) == limit:
                break
    finally:
        if hook is not None:
            hook.remove()
    sync()
    t_end = time.perf_counter()

    all_pieces = decode_pieces(tok, out)
    ptr = 0
    for ev in events:
        k = len(ev['tokens'])
        ev['text'] = ''.join(all_pieces[ptr:ptr + k])
        ev['accepted_text'] = ''.join(all_pieces[ptr:ptr + ev['accepted']])
        ev['bonus_text'] = ''.join(all_pieces[ptr + ev['accepted']:ptr + k])
        ptr += k

    del cache, dcache
    return {
        'method': f'{draft_name}_return' if use_return else f'{draft_name}_native',
        'prompt_len': start,
        'draft_kv_len': draft_kv_len,
        'prefill_seconds': snap['prefill_seconds'],
        'decode_seconds': t_end - t_mid,
        'output_tokens': len(out),
        'token_ids': out,
        'output_text': tok.decode(out, skip_special_tokens=True),
        'cycles': cycles,
        'accepted_total': accepted_total,
        'events': events,
    }


def main():
    import torch
    from scripts.method.qwen35_history import RolloutHistory
    from scripts.method.qwen35_return import ReTurn

    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['run', 'merge'], required=True)
    p.add_argument('--methods', type=str, default='ar,eagle3_native,eagle3_return,mmflash_native,mmflash_return,dflash_native,dflash_return')
    p.add_argument('--max-turns', type=int, default=40)
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()

    recs = [json.loads(l) for l in open(TASK_JSONL) if l.strip()]
    evs = [json.loads(l) for l in open(EVENTS_JSONL) if l.strip()]
    assert len(recs) == 40 and len(evs) == 40

    if args.mode == 'merge':
        # Load per-method turn files: method_<name>.json
        by_method = {}
        for jf in sorted(args.out_dir.glob('method_*.json')):
            m = jf.stem[len('method_'):]
            by_method[m] = json.loads(jf.read_text())
        assert 'ar' in by_method, f'Missing ar in {list(by_method.keys())}'
        n_turns = len(by_method['ar'])
        turns = []
        for tidx in range(n_turns):
            runs = {m: by_method[m][tidx] for m in by_method}
            ar_ids = runs['ar']['token_ids']
            for r in runs.values():
                r['exact_match_ar'] = (r['token_ids'] == ar_ids)
            turns.append({
                'turn_idx': tidx,
                'turn_num': tidx + 1,
                'action': evs[tidx]['action'],
                'image_name': f'{tidx:03d}.png',
                'runs': runs,
            })
        totals = {}
        for m in sorted(by_method.keys()):
            dec = sum(t['runs'][m]['decode_seconds'] for t in turns)
            out_tok = sum(t['runs'][m]['output_tokens'] for t in turns)
            cyc = sum(t['runs'][m]['cycles'] for t in turns)
            acc = sum(t['runs'][m]['accepted_total'] for t in turns)
            exact = sum(1 for t in turns if t['runs'][m]['exact_match_ar'])
            totals[m] = {
                'total_decode_seconds': round(dec, 3),
                'total_output_tokens': out_tok,
                'tok_per_sec': round(out_tok / dec, 2),
                'mean_accepted': round(acc / max(1, cyc), 2),
                'exact_turns': exact,
            }
        ar_dec = totals['ar']['total_decode_seconds']
        for m in totals:
            totals[m]['speedup'] = round(ar_dec / totals[m]['total_decode_seconds'], 2)
        bundle = {
            'task_id': 'balrog-fresh-minihack-corridorbattle-dark-s1465686071',
            'model': 'Qwen3.5-9B',
            'benchmark': 'BALROG (MiniHack CorridorBattle Dark)',
            'success': True,
            'num_turns': n_turns,
            'totals': totals,
            'turns': turns,
        }
        out_path = args.out_dir / 'minihack40_demo_trace.json'
        out_path.write_text(json.dumps(bundle))
        print(f'[merge] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {n_turns} turns)')
        for m, st in totals.items():
            print(f'  {m:16s}: decode={st["total_decode_seconds"]:6.2f}s  tok/s={st["tok_per_sec"]:5.2f}  '
                  f'acc={st["mean_accepted"]:5.2f}  speedup={st["speedup"]:4.2f}x  exact={st["exact_turns"]}/{n_turns}')
        return

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    needed_drafts = sorted({m.split('_')[0] for m in methods if m != 'ar'})
    run_cfg = json.loads(RUN_CONFIG.read_text())
    matrix = run_cfg['matrix']
    ckpts = {k: run_cfg['checkpoints'][k]['path'] for k in needed_drafts if f'{k}_return' in methods}
    engine = ReTurn(matrix, ['ar'] + needed_drafts, checkpoints=ckpts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = RolloutHistory()

    results_by_m = {m: [] for m in methods}
    print(f'[run] methods={methods} max_turns={args.max_turns}', flush=True)
    t_wall = time.perf_counter()

    with torch.inference_mode():
        for tidx in range(args.max_turns):
            req = recs[tidx]['conditions']['full_history']
            t0 = time.perf_counter()
            snap = prefill_all_once(engine, req, 'balrog', history=history)
            parts = []
            for m in methods:
                if m == 'ar':
                    r = record_ar_from_snap(engine, snap)
                else:
                    dname, mode_tag = m.split('_')
                    r = record_sd_from_snap(engine, snap, dname, use_return=(mode_tag == 'return'))
                results_by_m[m].append(r)
                acc = r['accepted_total'] / max(1, r['cycles']) if m != 'ar' else 0.0
                parts.append(f'{m}={r["decode_seconds"]:.2f}s(acc={acc:.1f})')
            print(
                f'[T{tidx+1:02d}/{args.max_turns} | {(time.perf_counter()-t_wall)/60:.1f}m] '
                f'L={snap["start"]:5d} KV={int(snap["rows"].numel()):4d} pre={snap["prefill_seconds"]:.1f}s '
                f'reused={history.reused} | ' + ' '.join(parts),
                flush=True,
            )
            del snap
            gc.collect()
            torch.cuda.empty_cache()

    for m, lst in results_by_m.items():
        (args.out_dir / f'method_{m}.json').write_text(json.dumps(lst))
    print(f'[run] SAVED {methods} ({args.max_turns} turns) in {(time.perf_counter()-t_wall)/60:.1f}m', flush=True)


if __name__ == '__main__':
    main()
