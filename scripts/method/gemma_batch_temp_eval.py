#!/usr/bin/env python3
"""Formal supplementary evaluation for ReTurn under non-greedy sampling (T != 0)
and batched speculative decoding (B != 1) on Gemma 4 12B (BF16) with EAGLE-3 & DFlash.

Modes:
  unit   : Fast synthetic verification of exact Leviathan-Chen rejection sampling
           and left-padded RollbackCache batching alignment.
  smoke  : 4 held-out BALROG requests on 1 GPU pair (0,1), verifying B in {1,2,4}
           and T in {0.0, 0.6, 1.0} across all 5 methods (ar, eagle3, eagle3_c3, dflash, dflash_c3).
  formal : 32 held-out requests per benchmark (8 tasks x 4 strata {1,3,5,7}) across
           BALROG, VAGEN Sokoban, and Crafter (96 requests total) in parallel across
           3 GPU pairs: (0,1), (2,3), (4,5).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PYTHON = ROOT / 'envs/gemma/bin/python'
METHODS = ('ar', 'eagle3', 'eagle3_c3', 'dflash', 'dflash_c3')
TEMPERATURES = (0.0, 0.6, 1.0)
BATCH_SIZES = (1, 2, 4)
STRATA = (1, 3, 5, 7)

BENCH_SOURCES = {
    'balrog': 'outputs/experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533',
    'sokoban': 'outputs/experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058',
    'crafter': 'outputs/experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4',
}

RECTIFIERS = {
    'eagle3': 'outputs/experiments/debug/agent-sd-method/20261114-223419-gemma-rectifier-eagle3-f09079/results/visual-rectifier.pt',
    'dflash': 'outputs/experiments/debug/agent-sd-method/20261114-230721-gemma-rectifier-dflash-b5352c/results/visual-rectifier.pt',
}


def verify_stochastic_single(target_logits_1kv, draft_tokens_1k, draft_probs_1kv, temperature, generator):
    """Exact Leviathan-Chen (2023) lossless stochastic speculative verification.

    Args:
      target_logits_1kv: [1, K+1, V] float/bf16 logits (already suppressed if needed)
      draft_tokens_1k:   [1, K] long drafted token IDs
      draft_probs_1kv:   [1, K, V] float32 draft proposal probabilities q_j
      temperature:       float > 0
      generator:         torch.Generator on target_logits device

    Returns:
      (accepted: int in 0..K, next_token: int)
    """
    import torch
    p = torch.softmax(target_logits_1kv[0].float() / float(temperature), dim=-1)  # [K+1, V]
    q = draft_probs_1kv[0].float()  # [K, V]
    K = int(draft_tokens_1k.shape[1])
    for j in range(K):
        tok = int(draft_tokens_1k[0, j].item())
        pj = float(p[j, tok].item())
        qj = float(q[j, tok].item())
        accept_prob = 1.0 if qj <= 0.0 else min(1.0, pj / qj)
        u = float(torch.rand((), generator=generator, device=p.device).item())
        if u <= accept_prob:
            continue
        diff = torch.clamp(p[j] - q[j], min=0.0)
        mass = float(diff.sum().item())
        dist = (diff / mass) if mass > 1e-12 else p[j]
        nxt = int(torch.multinomial(dist, 1, generator=generator).item())
        return j, nxt
    nxt = int(torch.multinomial(p[K], 1, generator=generator).item())
    return K, nxt


def run_unit_tests():
    """Verify exact Leviathan-Chen marginal distribution preservation and left-pad cache math."""
    import torch
    gen = torch.Generator().manual_seed(12345)
    V = 8
    target_logits = torch.tensor([[[1.4, -0.3, 0.7, -1.1, 0.2, 1.9, -0.8, 0.5],
                                   [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]]])
    draft_logits = torch.tensor([[[0.9, 0.4, 1.1, -0.5, 0.6, 1.0, -0.2, 0.1]]])
    temp = 0.8
    p_true = torch.softmax(target_logits[0, 0] / temp, dim=-1)
    q = torch.softmax(draft_logits / temp, dim=-1)

    n_draws = 120000
    counts = torch.zeros(V, dtype=torch.float64)
    # Vectorized exact check of the exact same accept/residual logic
    draft_draws = torch.multinomial(q[0, 0], n_draws, replacement=True, generator=gen)
    us = torch.rand(n_draws, generator=gen)
    ratio = torch.clamp(p_true[draft_draws] / q[0, 0, draft_draws], max=1.0)
    accepted_mask = us <= ratio
    for tok in draft_draws[accepted_mask].tolist():
        counts[tok] += 1
    n_rej = int((~accepted_mask).sum().item())
    diff = torch.clamp(p_true - q[0, 0], min=0.0)
    res_draws = torch.multinomial(diff / diff.sum(), n_rej, replacement=True, generator=gen)
    for tok in res_draws.tolist():
        counts[tok] += 1
    p_emp = (counts / n_draws).float()
    tv = 0.5 * float((p_emp - p_true).abs().sum().item())
    assert tv < 0.005, f'TV distance too large: {tv}'

    # Also test verify_stochastic_single directly on 2000 draws
    counts2 = torch.zeros(V, dtype=torch.float64)
    for _ in range(2000):
        dt = torch.multinomial(q[0, 0], 1, generator=gen).view(1, 1)
        acc, nxt = verify_stochastic_single(target_logits, dt, q, temp, gen)
        tok0 = int(dt[0, 0].item()) if acc == 1 else nxt
        counts2[tok0] += 1
    tv2 = 0.5 * float(((counts2 / 2000.0).float() - p_true).abs().sum().item())
    assert tv2 < 0.03, f'Direct verify_stochastic_single TV too large: {tv2}'
    print(f'UNIT_TEST_OK tv_vec={tv:.5f} tv_direct={tv2:.5f}')


def select_requests(bench: str, n_tasks: int, strata=STRATA):
    """Select n_tasks x len(strata) held-out requests from formal Gemma 4 50-task run."""
    run_dir = ROOT / BENCH_SOURCES[bench]
    all_reqs = json.loads((run_dir / 'results/requests.json').read_text())
    task_order = []
    seen = set()
    for q in all_reqs:
        if q['task_id'] not in seen:
            seen.add(q['task_id'])
            task_order.append(q['task_id'])
    chosen_tasks = set(task_order[:n_tasks])
    selected = [q for q in all_reqs if q['task_id'] in chosen_tasks and int(q['stratum']) in set(strata)]
    selected.sort(key=lambda q: (int(q['stratum']), task_order.index(q['task_id'])))
    expected = n_tasks * len(strata)
    if len(selected) != expected:
        raise RuntimeError(f'{bench}: expected {expected} requests, got {len(selected)}')
    return selected


def load_frozen_request(q, frozen_cache, max_new_tokens):
    tf = q['task_file']
    if tf not in frozen_cache:
        frozen_cache[tf] = [json.loads(l) for l in Path(tf).read_text().splitlines()]
    r = frozen_cache[tf][q['turn']]['conditions']['full_history']
    assert r['task_id'] == q['task_id'] and r['turn_id'] == q['turn']
    return dict(r, generation=dict(max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.0))


def _suppress_logits(logits, suppress):
    if suppress:
        logits = logits.clone()
        logits[..., suppress] = -float('inf')
    return logits


def prepare_gemma_inputs(backend, req):
    """Encode one multimodal agent request exactly as GemmaBackend.generate does."""
    from sdbench.runtime import prepare_messages, resolve_generation
    from sdbench.backends.gemma import render_tool_observations
    messages, _ = prepare_messages(req['messages'])
    messages, _ = render_tool_observations(messages, native_tool_protocol=backend.native_tool_protocol)
    inputs = backend.processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors='pt',
        add_generation_prompt=True, enable_thinking=backend.enable_thinking,
        processor_kwargs={'padding': False, 'truncation': False, 'return_mm_token_type_ids': True},
    )
    inputs = inputs.to(backend.device)
    generation = resolve_generation(req['generation'], backend.target.generation_config)
    return inputs, generation


def prefill_snapshot(ref_backend, req):
    """Run single-request multimodal prefill ONCE on target and snapshot exact state to CPU.

    Because target weights and prefill inputs are 100% identical across all 5 methods,
    all temperatures, and all batch sizes, snapshotting the exact target KV cache,
    root logits, selected hidden states, keep_rows, and C3 signal eliminates 24/25
    redundant prefills while preserving bit-for-bit identical decode inputs and timing.
    """
    import torch
    from sdbench.backends.gemma_memory import RollbackSlidingLayer
    from sdbench.backends.gemma_return import (
        GemmaHiddenAttentionMass,
        gemma_turn_keep,
        signal_groups,
        signal_vector,
    )
    inputs, generation = prepare_gemma_inputs(ref_backend, req)
    input_ids = inputs['input_ids']
    L = int(input_ids.shape[1])
    positions = torch.arange(L, device=input_ids.device).unsqueeze(0)
    cache = ref_backend._new_cache()

    keep = gemma_turn_keep(input_ids[0].tolist(), observations=2, replies=2)
    keep_rows = torch.tensor([i for i, k in enumerate(keep) if k], device=input_ids.device, dtype=torch.long)
    mass_hook = GemmaHiddenAttentionMass(torch).install()
    mass_hook.arm(L, signal_groups(torch, input_ids[0], keep))
    try:
        with torch.inference_mode():
            out = ref_backend._decode_target(
                **inputs, position_ids=positions, past_key_values=cache,
                use_cache=True, output_hidden_states=True, logits_to_keep=1,
            )
        signals, layers = mass_hook.collect()
        if layers != ref_backend.proposer.signal_layers:
            raise RuntimeError(f'Signal layers mismatch: {layers} vs {ref_backend.proposer.signal_layers}')
        signal_cpu = signal_vector(torch, signals)[None].cpu()  # [1, 16]
    finally:
        mass_hook.disarm()
        mass_hook.uninstall()

    cache_cpu = []
    for lyr in cache.layers:
        is_sl = isinstance(lyr, RollbackSlidingLayer)
        cache_cpu.append(dict(
            is_sliding=is_sl,
            sliding_window=lyr.sliding_window if is_sl else None,
            rollback_tokens=lyr.rollback_tokens if is_sl else None,
            cumulative_length=lyr.cumulative_length if is_sl else None,
            device=str(lyr.keys.device),
            keys=lyr.keys.detach().cpu(),
            values=lyr.values.detach().cpu(),
        ))
        lyr.reset()

    n_hs = len(out.hidden_states)
    hidden_by_idx = {
        idx: h.detach().cpu()
        for idx, h in enumerate(out.hidden_states)
        if h is not None
    }
    root_logits_cpu = out.logits[:, -1:].detach().cpu()
    input_ids_cpu = input_ids.detach().cpu()
    keep_rows_cpu = keep_rows.detach().cpu()

    del out, inputs, cache, keep_rows
    torch.cuda.empty_cache()

    return dict(
        input_ids_cpu=input_ids_cpu,
        prompt_len=L,
        cache_cpu=cache_cpu,
        n_hidden_slots=n_hs,
        hidden_by_idx_cpu=hidden_by_idx,
        root_logits_cpu=root_logits_cpu,
        keep_rows_cpu=keep_rows_cpu,
        signal_cpu=signal_cpu,
        generation=generation,
    )


def restore_batched_rollback_cache(snaps):
    """Build a left-padded GPU RollbackCache directly from B CPU prefill snapshots."""
    import torch
    from sdbench.backends.gemma_memory import RollbackCache, RollbackSlidingLayer, ResettableFullLayer

    B = len(snaps)
    prompt_lens = [s['prompt_len'] for s in snaps]
    L_max = max(prompt_lens)
    n_layers = len(snaps[0]['cache_cpu'])
    new_layers = []
    for li in range(n_layers):
        meta0 = snaps[0]['cache_cpu'][li]
        dev = torch.device(meta0['device'])
        dtype = meta0['keys'].dtype
        H, D = meta0['keys'].shape[1], meta0['keys'].shape[3]
        if meta0['is_sliding']:
            layer = RollbackSlidingLayer(meta0['sliding_window'], meta0['rollback_tokens'])
            s_lens = [s['cache_cpu'][li]['keys'].shape[-2] for s in snaps]
            s_max = max(s_lens)
            if B == 1:
                ks = meta0['keys'].to(dev, non_blocking=False).clone()
                vs = meta0['values'].to(dev, non_blocking=False).clone()
            else:
                ks = torch.zeros((B, H, s_max, D), dtype=dtype, device=dev)
                vs = torch.zeros((B, H, s_max, D), dtype=dtype, device=dev)
                for b, s in enumerate(snaps):
                    sl = s_lens[b]
                    ks[b, :, s_max - sl:, :] = s['cache_cpu'][li]['keys'][0].to(dev)
                    vs[b, :, s_max - sl:, :] = s['cache_cpu'][li]['values'][0].to(dev)
            layer.keys, layer.values = ks, vs
            layer.is_initialized = True
            layer.cumulative_length = L_max
            new_layers.append(layer)
        else:
            layer = ResettableFullLayer()
            if B == 1:
                ks = meta0['keys'].to(dev, non_blocking=False).clone()
                vs = meta0['values'].to(dev, non_blocking=False).clone()
            else:
                ks = torch.zeros((B, H, L_max, D), dtype=dtype, device=dev)
                vs = torch.zeros((B, H, L_max, D), dtype=dtype, device=dev)
                for b, s in enumerate(snaps):
                    Lb = prompt_lens[b]
                    ks[b, :, L_max - Lb:, :] = s['cache_cpu'][li]['keys'][0].to(dev)
                    vs[b, :, L_max - Lb:, :] = s['cache_cpu'][li]['values'][0].to(dev)
            layer.keys, layer.values = ks, vs
            layer.is_initialized = True
            new_layers.append(layer)
    return RollbackCache(layers=new_layers), L_max


def _make_eagle_4d_mask(mask_2d, q_len: int, past_seen: int, dtype, device):
    """Build NaN-safe 4D additive causal+padding mask [B, 1, q_len, past_seen + q_len].

    Padding query rows attend to themselves so softmax never sees an all-masked row,
    while valid queries never attend to any masked key.
    """
    import torch
    B = int(mask_2d.shape[0])
    kv_len = int(past_seen) + int(q_len)
    q_pos = torch.arange(past_seen, kv_len, device=device).view(1, 1, q_len, 1)
    k_pos = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
    causal = k_pos <= q_pos
    key_ok = mask_2d[:, None, None, :kv_len].bool()
    allow = causal & key_ok
    # Let any masked query row (e.g. left-padding in any chunk or inactive slot) attend to itself
    # so softmax never sees an all-masked row, while valid queries never attend to masked keys.
    q_pad = ~mask_2d[:, None, past_seen:kv_len, None].bool()
    allow = allow | (q_pad & (k_pos == q_pos))
    neg_inf = torch.finfo(dtype).min
    return torch.where(allow, torch.zeros((), dtype=dtype, device=device), torch.full((), neg_inf, dtype=dtype, device=device))


def run_batched_decode(backend, method, snaps, *, temperature=0.0, seed=42):
    """Run exact batched (B >= 1) and/or stochastic (T >= 0) decoding from prefill snapshots.

    Supports all 5 methods: ar, eagle3, eagle3_c3, dflash, dflash_c3.
    - When temperature > 0 (requires B == 1): exact Leviathan-Chen rejection sampling.
    - When B >= 1 and temperature == 0: exact per-sequence masked batched verification.
    """
    import torch
    with torch.inference_mode():
        return _run_batched_decode_impl(backend, method, snaps, temperature=temperature, seed=seed)


def _run_batched_decode_impl(backend, method, snaps, *, temperature=0.0, seed=42):
    import torch
    from transformers import DynamicCache
    from deepspec.modeling.eagle3.common import extract_eagle3_context_feature
    from deepspec.modeling.dspark.common import extract_context_feature
    from sdbench.backends.gemma_return import dflash_backbone

    B = len(snaps)
    if temperature > 0.0 and B != 1:
        raise ValueError('Stochastic evaluation runs at B=1')
    dev = backend.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    # 1. Restore exact target RollbackCache + roots from prefill snapshots (outside decode timer)
    prompt_lens = [s['prompt_len'] for s in snaps]
    eos = set(snaps[0]['generation']['eos_token_ids'])
    suppress = snaps[0]['generation']['suppress_tokens']
    budget = int(snaps[0]['generation']['max_new_tokens'])

    root_ids = []
    for s in snaps:
        logits = _suppress_logits(s['root_logits_cpu'].to(dev), suppress)
        if temperature > 0.0:
            probs = torch.softmax(logits[0, 0].float() / float(temperature), dim=-1)
            root_ids.append(int(torch.multinomial(probs, 1, generator=gen).item()))
        else:
            root_ids.append(int(logits.argmax(dim=-1).item()))

    target_cache, L_max = restore_batched_rollback_cache(snaps)
    target_mask = torch.zeros((B, L_max), dtype=torch.long, device=dev)
    for b, Lb in enumerate(prompt_lens):
        target_mask[b, L_max - Lb:] = 1
    target_pos = torch.tensor(prompt_lens, dtype=torch.long, device=dev)  # position of current root
    roots = torch.tensor(root_ids, dtype=torch.long, device=dev)

    # Extract draft context tensors from CPU snapshots
    is_eagle = method.startswith('eagle3')
    is_dflash = method.startswith('dflash')
    use_c3 = method.endswith('_c3')
    proposer = backend.proposer
    draft_model = proposer.draft_model if proposer is not None else None
    signals = torch.cat([s['signal_cpu'].to(dev) for s in snaps], dim=0).unsqueeze(1) if use_c3 else None  # [B, 1, 16]

    draft_cache = None
    draft_mask = None
    draft_pos_cur = None
    draft_hidden = None
    dflash_ctx = None
    dflash_ctx_mask = None
    dflash_ctx_pos = None
    draft_prompt_lens = None

    if is_eagle or is_dflash:
        kept_h_list = []
        kept_shifted_list = []
        draft_prompt_lens = []
        for b, s in enumerate(snaps):
            rows_cpu = s['keep_rows_cpu'] if use_c3 else None
            hs_tuple = [None] * s['n_hidden_slots']
            for idx, tensor_cpu in s['hidden_by_idx_cpu'].items():
                hs_tuple[idx] = (tensor_cpu[:, rows_cpu].to(dev) if use_c3 else tensor_cpu.to(dev))
            raw_h = (extract_eagle3_context_feature(tuple(hs_tuple), draft_model.target_layer_ids)
                     if is_eagle else extract_context_feature(tuple(hs_tuple), draft_model.target_layer_ids))
            del hs_tuple
            if is_eagle:
                # Project per-sequence before padding (5x smaller h_pad tensor for B>1 long prompts)
                raw_h = draft_model.project_hidden_states(raw_h)
                ids_b = s['input_ids_cpu'].to(dev)
                shifted_b = torch.cat([ids_b[:, 1:], torch.tensor([[root_ids[b]]], dtype=torch.long, device=dev)], dim=1)
                if use_c3:
                    shifted_b = shifted_b[:, rows_cpu.to(dev)]
                kept_shifted_list.append(shifted_b[0])
            else:
                # DFlash: project prompt context (never rectified; only generated rows are rectified)
                raw_h = draft_model.hidden_norm(draft_model.fc(raw_h))
            kept_h_list.append(raw_h[0])
            draft_prompt_lens.append(int(raw_h.shape[1]))

        Ld_max = max(draft_prompt_lens)
        H_dim = kept_h_list[0].shape[-1]
        H_dtype = kept_h_list[0].dtype
        h_pad = torch.zeros((B, Ld_max, H_dim), dtype=H_dtype, device=dev)
        d_mask_init = torch.zeros((B, Ld_max), dtype=torch.long, device=dev)
        d_pos_init = torch.zeros((B, Ld_max), dtype=torch.long, device=dev)
        shifted_pad = torch.zeros((B, Ld_max), dtype=torch.long, device=dev) if is_eagle else None
        for b, Ldb in enumerate(draft_prompt_lens):
            off = Ld_max - Ldb
            h_pad[b, off:] = kept_h_list[b]
            d_mask_init[b, off:] = 1
            d_pos_init[b, off:] = torch.arange(Ldb, dtype=torch.long, device=dev)
            if is_eagle:
                shifted_pad[b, off:] = kept_shifted_list[b]

        draft_cache = DynamicCache()
        draft_pos_cur = torch.tensor(draft_prompt_lens, dtype=torch.long, device=dev)
        if is_eagle:
            draft_mask = d_mask_init
            # Initial draft prefill will be timed inside decode (matches gemma_decode.py where _init_context is in decode!)
            eagle_init_payload = (h_pad, shifted_pad, d_pos_init)
        else:
            draft_mask = torch.zeros((B, 0), dtype=torch.long, device=dev)
            dflash_ctx = h_pad
            dflash_ctx_mask = d_mask_init
            dflash_ctx_pos = d_pos_init
        del kept_h_list, kept_shifted_list

    # Bookkeeping per sequence
    tokens_out = [[] for _ in range(B)]
    stop_reasons = [None] * B
    accepted_counts = [0] * B
    cycle_counts = [0] * B
    active = [True] * B

    # Check if root itself stops immediately for any sequence
    for b in range(B):
        r0 = int(roots[b].item())
        if r0 in eos or budget == 1:
            tokens_out[b].append(r0)
            stop_reasons[b] = 'eos' if r0 in eos else 'length'
            active[b] = False

    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()

    with backend._attention_context():
        if is_eagle and any(active):
            h_pad, shifted_pad, d_pos_init = eagle_init_payload
            Ld_init = int(h_pad.shape[1])
            if B == 1 and bool(draft_mask.all()):
                out_init = draft_model(
                    hidden_states=h_pad, input_ids=shifted_pad, position_ids=d_pos_init,
                    attention_mask=None, past_key_values=draft_cache, use_cache=True,
                )
                draft_hidden = out_init[:, -1:, :]
                del out_init
            else:
                # Chunked batched draft prefill caps 4D mask memory to ~0.4 GiB even at B=4, L=49k
                chunk = 1024
                out_c = None
                for c0 in range(0, Ld_init, chunk):
                    c1 = min(Ld_init, c0 + chunk)
                    c_mask = _make_eagle_4d_mask(draft_mask[:, :c1], c1 - c0, c0, h_pad.dtype, dev)
                    out_c = draft_model(
                        hidden_states=h_pad[:, c0:c1], input_ids=shifted_pad[:, c0:c1],
                        position_ids=d_pos_init[:, c0:c1], attention_mask=c_mask,
                        past_key_values=draft_cache, use_cache=True,
                    )
                    del c_mask
                draft_hidden = out_c[:, -1:, :]
                del out_c
            del eagle_init_payload, h_pad, shifted_pad, d_pos_init

        while any(active):
            if method == 'ar':
                # Commit current roots for active sequences, then generate next root
                for b in range(B):
                    if active[b]:
                        tokens_out[b].append(int(roots[b].item()))
                step_in = roots.unsqueeze(1)  # [B, 1]
                step_mask = torch.cat([target_mask, torch.tensor([[1 if a else 0] for a in active], dtype=torch.long, device=dev)], dim=1)
                step_pos = target_pos.unsqueeze(1)
                out = backend._decode_target(
                    input_ids=step_in, attention_mask=step_mask, position_ids=step_pos,
                    past_key_values=target_cache, use_cache=True, logits_to_keep=1,
                )
                target_mask = step_mask
                logits = _suppress_logits(out.logits[:, -1:], suppress)
                if temperature > 0.0:
                    probs = torch.softmax(logits[:, 0].float() / float(temperature), dim=-1)
                    nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
                else:
                    nxt = logits[:, 0].argmax(dim=-1)
                for b in range(B):
                    if active[b]:
                        target_pos[b] += 1
                        r_next = int(nxt[b].item())
                        roots[b] = r_next
                        rem = budget - len(tokens_out[b])
                        if r_next in eos or rem <= 1:
                            tokens_out[b].append(r_next)
                            stop_reasons[b] = 'eos' if r_next in eos else 'length'
                            active[b] = False
                continue

            # Speculative cycle (EAGLE-3 or DFlash)
            if is_eagle:
                K = int(proposer.max_proposal_tokens)  # 7
                cache_len_before = int(draft_cache.get_seq_length())
                cand_list = [roots.unsqueeze(1)]
                draft_probs_list = [] if temperature > 0.0 else None
                prop_h = draft_hidden
                step_pos = draft_pos_cur.clone()
                cur_dmask = draft_mask
                for j in range(K):
                    d_logits = _suppress_logits(draft_model.compute_logits(prop_h), suppress)  # [B, 1, V]
                    if temperature > 0.0:
                        q_j = torch.softmax(d_logits.float() / float(temperature), dim=-1)
                        draft_probs_list.append(q_j)
                        nxt_tok = torch.multinomial(q_j[:, 0], 1, generator=gen)  # [B, 1]
                    else:
                        nxt_tok = d_logits.argmax(dim=-1)  # [B, 1]
                    cand_list.append(nxt_tok)
                    if B == 1 and int(nxt_tok[0, 0].item()) in eos:
                        break
                    if j + 1 < K:
                        cur_dmask = torch.cat([cur_dmask, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
                        prop_mask = (
                            None if (B == 1 and bool(cur_dmask.all()))
                            else _make_eagle_4d_mask(cur_dmask, 1, int(draft_cache.get_seq_length()), prop_h.dtype, dev)
                        )
                        prop_h = draft_model(
                            hidden_states=prop_h, input_ids=nxt_tok, position_ids=step_pos.unsqueeze(1),
                            attention_mask=prop_mask, past_key_values=draft_cache, use_cache=True,
                        )
                        step_pos = step_pos + 1
                candidates = torch.cat(cand_list, dim=1)  # [B, K_eff + 1]
                draft_probs = torch.cat(draft_probs_list, dim=1) if temperature > 0.0 else None
            else:
                # DFlash parallel block (block_size = 7: [root, MASK x 6] predicts 7 next tokens!)
                block = int(proposer.max_proposal_tokens)  # 7
                K = block
                draft_in = torch.full((B, block), int(draft_model.mask_token_id), dtype=torch.long, device=dev)
                draft_in[:, 0] = roots
                past_d = int(draft_cache.get_seq_length())
                ctx_len = int(dflash_ctx.shape[1])
                block_pos = draft_pos_cur.unsqueeze(1) + torch.arange(block, dtype=torch.long, device=dev).unsqueeze(0)
                pos_all = torch.cat([dflash_ctx_pos, block_pos], dim=1)  # [B, ctx_len + block]
                # Build 4D float additive mask [B, 1, block, past_d + ctx_len + block]
                kv_valid = torch.cat([draft_mask, dflash_ctx_mask, torch.ones((B, block), dtype=torch.long, device=dev)], dim=1)
                if B == 1 and bool(kv_valid.all()):
                    attn_4d = None
                else:
                    neg_inf = torch.finfo(dflash_ctx.dtype).min
                    attn_4d = torch.where(
                        kv_valid[:, None, None, :] == 1,
                        torch.zeros((), dtype=dflash_ctx.dtype, device=dev),
                        torch.full((), neg_inf, dtype=dflash_ctx.dtype, device=dev),
                    ).expand(B, 1, block, -1).contiguous()
                block_hidden = dflash_backbone(
                    draft_model,
                    noise_embedding=draft_model.embed_tokens(draft_in),
                    context=dflash_ctx,
                    position_ids=pos_all,
                    attention_mask=attn_4d,
                    past_key_values=draft_cache,
                    use_cache=True,
                    is_causal=False,
                )
                draft_cache.crop(past_d + ctx_len)
                draft_mask = torch.cat([draft_mask, dflash_ctx_mask], dim=1)
                d_logits = _suppress_logits(draft_model.compute_logits(block_hidden), suppress)  # [B, K=7, V]
                if temperature > 0.0:
                    draft_probs = torch.softmax(d_logits.float() / float(temperature), dim=-1)
                    sampled = torch.multinomial(draft_probs.reshape(-1, draft_probs.shape[-1]), 1, generator=gen).view(B, K)
                    candidates = torch.cat([roots.unsqueeze(1), sampled], dim=1)
                else:
                    draft_probs = None
                    candidates = torch.cat([roots.unsqueeze(1), d_logits.argmax(dim=-1)], dim=1)

            # Target parallel verification
            cand_len = int(candidates.shape[1])
            K_eff = cand_len - 1
            verify_pos = target_pos.unsqueeze(1) + torch.arange(cand_len, dtype=torch.long, device=dev).unsqueeze(0)
            verify_mask = torch.cat([target_mask, torch.ones((B, cand_len), dtype=torch.long, device=dev)], dim=1)
            prev_tcache_len = int(target_cache.get_seq_length())
            t_out = backend._decode_target(
                input_ids=candidates, attention_mask=verify_mask, position_ids=verify_pos,
                past_key_values=target_cache, use_cache=True, output_hidden_states=True,
            )
            t_logits = _suppress_logits(t_out.logits, suppress)

            acc_b = [0] * B
            nxt_b = [0] * B
            if temperature > 0.0:
                a0, n0 = verify_stochastic_single(t_logits, candidates[:, 1:], draft_probs, temperature, gen)
                acc_b[0], nxt_b[0] = a0, n0
            else:
                preds = t_logits.argmax(dim=-1)  # [B, cand_len]
                matches = (candidates[:, 1:] == preds[:, :-1]).long().cumprod(dim=1).sum(dim=1)
                for b in range(B):
                    if active[b]:
                        ab = int(matches[b].item())
                        acc_b[b] = ab
                        nxt_b[b] = int(preds[b, ab].item())

            counts_b = [0] * B
            for b in range(B):
                if not active[b]:
                    continue
                cycle_counts[b] += 1
                seq_commit = [int(roots[b].item())] + candidates[b, 1:acc_b[b] + 1].tolist()
                rem = budget - len(tokens_out[b])
                # Commit up to EOS or budget
                committed = []
                stopped = None
                for idx_t, tok in enumerate(seq_commit):
                    committed.append(tok)
                    if tok in eos:
                        stopped = 'eos'
                        break
                    if len(committed) >= rem:
                        stopped = 'length'
                        break
                # accepted_committed excludes the root (idx 0)
                accepted_counts[b] += max(0, len(committed) - 1)
                tokens_out[b].extend(committed)
                if stopped is not None:
                    stop_reasons[b] = stopped
                    active[b] = False
                    counts_b[b] = len(committed)
                else:
                    counts_b[b] = acc_b[b] + 1
                    r_next = nxt_b[b]
                    roots[b] = r_next
                    target_pos[b] += counts_b[b]
                    rem2 = budget - len(tokens_out[b])
                    if r_next in eos or rem2 <= 1:
                        tokens_out[b].append(r_next)
                        stop_reasons[b] = 'eos' if r_next in eos else 'length'
                        active[b] = False

            if not any(active):
                break

            # Roll back target cache to prev_tcache_len + max_count and mask excess per-sequence slots
            max_count = max(counts_b[b] for b in range(B) if active[b])
            target_cache.crop(prev_tcache_len + max_count)
            step_valid = torch.zeros((B, max_count), dtype=torch.long, device=dev)
            for b in range(B):
                if active[b]:
                    step_valid[b, :counts_b[b]] = 1
            target_mask = torch.cat([target_mask, step_valid], dim=1)

            # Update drafter state
            if is_eagle:
                draft_cache.crop(cache_len_before)
                raw_h = extract_eagle3_context_feature(t_out.hidden_states, draft_model.target_layer_ids)[:, :max_count, :]
                proj_h = draft_model.project_hidden_states(raw_h)
                if use_c3:
                    proj_h = (proj_h.float() - proposer.rectifier(proj_h.float(), signals)).to(proj_h.dtype)
                committed_ids = torch.zeros((B, max_count), dtype=torch.long, device=dev)
                upd_pos = draft_pos_cur.unsqueeze(1) + torch.arange(max_count, dtype=torch.long, device=dev).unsqueeze(0)
                for b in range(B):
                    if active[b]:
                        cb = counts_b[b]
                        # EAGLE shifted alignment: [cand[1..acc], next_root]
                        if cb > 1:
                            committed_ids[b, :cb - 1] = candidates[b, 1:cb]
                        committed_ids[b, cb - 1] = roots[b]
                draft_mask = torch.cat([draft_mask, step_valid], dim=1)
                upd_mask = (
                    None if (B == 1 and bool(draft_mask.all()))
                    else _make_eagle_4d_mask(draft_mask, max_count, int(draft_cache.get_seq_length()), proj_h.dtype, dev)
                )
                out_upd = draft_model(
                    hidden_states=proj_h, input_ids=committed_ids, position_ids=upd_pos,
                    attention_mask=upd_mask, past_key_values=draft_cache, use_cache=True,
                )
                last_idx = torch.tensor([max(0, counts_b[b] - 1) if active[b] else 0 for b in range(B)], dtype=torch.long, device=dev)
                draft_hidden = out_upd[torch.arange(B, device=dev), last_idx].unsqueeze(1)
                for b in range(B):
                    if active[b]:
                        draft_pos_cur[b] += counts_b[b]
            else:
                raw_h = extract_context_feature(t_out.hidden_states, draft_model.target_layer_ids)[:, :max_count, :]
                proj_h = draft_model.hidden_norm(draft_model.fc(raw_h))
                if use_c3:
                    proj_h = (proj_h.float() - proposer.rectifier(proj_h.float(), signals)).to(proj_h.dtype)
                dflash_ctx = proj_h
                dflash_ctx_mask = step_valid
                dflash_ctx_pos = draft_pos_cur.unsqueeze(1) + torch.arange(max_count, dtype=torch.long, device=dev).unsqueeze(0)
                for b in range(B):
                    if active[b]:
                        draft_pos_cur[b] += counts_b[b]

    ev_end.record()
    torch.cuda.synchronize()
    decode_seconds = float(ev_start.elapsed_time(ev_end)) / 1000.0

    # Clean up caches
    for lyr in target_cache.layers:
        lyr.reset()
    del target_cache
    if draft_cache is not None:
        del draft_cache
    torch.cuda.empty_cache()

    return dict(
        batch_size=B,
        temperature=float(temperature),
        method=method,
        decode_seconds=decode_seconds,
        prompt_lens=prompt_lens,
        draft_prompt_lens=draft_prompt_lens,
        tokens=tokens_out,
        output_lens=[len(t) for t in tokens_out],
        stop_reasons=stop_reasons,
        accepted_counts=accepted_counts,
        cycle_counts=cycle_counts,
    )


def build_gemma_backends():
    from scripts.method.gemma_sd_check import config
    from sdbench.backends.gemma import GemmaBackend
    # Split at layer 20 so GPU 0 (vision + embeddings + drafters + layers 0..19) has extra VRAM headroom for B=4 at 49k
    cfgs = {m: dict(config(m, RECTIFIERS), target_split_layer=20) for m in METHODS}
    base = GemmaBackend(cfgs['eagle3'])
    return {m: (base if m == 'eagle3' else base.sibling(cfgs[m])) for m in METHODS}


def summarize_temp_records(records):
    out = {}
    for temp in TEMPERATURES:
        tkey = f'T={temp:.1f}'
        out[tkey] = {}
        ar_rows = [r for r in records if r['exp'] == 'temp' and abs(r['temperature'] - temp) < 1e-6 and r['method'] == 'ar']
        ar_tok = sum(r['output_lens'][0] for r in ar_rows)
        ar_sec = sum(r['decode_seconds'] for r in ar_rows)
        ar_tps = ar_tok / ar_sec
        for m in METHODS:
            rows = [r for r in records if r['exp'] == 'temp' and abs(r['temperature'] - temp) < 1e-6 and r['method'] == m]
            tok = sum(r['output_lens'][0] for r in rows)
            sec = sum(r['decode_seconds'] for r in rows)
            acc = sum(r['accepted_counts'][0] for r in rows)
            cyc = sum(r['cycle_counts'][0] for r in rows)
            tps = tok / sec
            entry = dict(
                requests=len(rows),
                output_tokens=tok,
                decode_seconds=round(sec, 4),
                decode_tok_s=round(tps, 3),
                decode_speedup=round(tps / ar_tps, 4),
                accepted_length=round(acc / cyc, 4) if cyc > 0 else None,
            )
            if temp == 0.0:
                ar_by_id = {(r['benchmark'], r['request_ids'][0]): r for r in ar_rows}
                eq = sum(
                    r['tokens'][0] == ar_by_id[(r['benchmark'], r['request_ids'][0])]['tokens'][0]
                    and r['stop_reasons'][0] == ar_by_id[(r['benchmark'], r['request_ids'][0])]['stop_reasons'][0]
                    for r in rows
                )
                entry['equal_to_ar'] = eq
            out[tkey][m] = entry
    return out


def summarize_batch_records(records):
    out = {}
    single_ar_by_id = {
        (r['benchmark'], r['request_ids'][0]): r
        for r in records
        if r['exp'] == 'temp' and abs(r['temperature']) < 1e-6 and r['method'] == 'ar'
    }
    for B in BATCH_SIZES:
        bkey = f'B={B}'
        out[bkey] = {}
        if B == 1:
            # Reuse the exact paired T=0.0, B=1 records from S1 so S1(T=0) and S2(B=1) match identically
            ar_rows = [r for r in records if r['exp'] == 'temp' and abs(r['temperature']) < 1e-6 and r['method'] == 'ar']
        else:
            ar_rows = [r for r in records if r['exp'] == 'batch' and r['batch_size'] == B and r['method'] == 'ar']
        ar_tok = sum(sum(r['output_lens']) for r in ar_rows)
        ar_sec = sum(r['decode_seconds'] for r in ar_rows)
        ar_tps = ar_tok / ar_sec
        ar_by_batch = {(r['benchmark'], tuple(r['request_ids'])): r for r in ar_rows}
        for m in METHODS:
            if B == 1:
                rows = [r for r in records if r['exp'] == 'temp' and abs(r['temperature']) < 1e-6 and r['method'] == m]
            else:
                rows = [r for r in records if r['exp'] == 'batch' and r['batch_size'] == B and r['method'] == m]
            tok = sum(sum(r['output_lens']) for r in rows)
            sec = sum(r['decode_seconds'] for r in rows)
            acc = sum(sum(r['accepted_counts']) for r in rows)
            cyc = sum(sum(r['cycle_counts']) for r in rows)
            tps = tok / sec
            eq_batched = 0
            eq_single = 0
            total_seqs = 0
            for r in rows:
                ar_r = ar_by_batch[(r['benchmark'], tuple(r['request_ids']))]
                for i in range(B):
                    total_seqs += 1
                    if r['tokens'][i] == ar_r['tokens'][i] and r['stop_reasons'][i] == ar_r['stop_reasons'][i]:
                        eq_batched += 1
                    sar = single_ar_by_id.get((r['benchmark'], r['request_ids'][i]))
                    if sar is not None and r['tokens'][i] == sar['tokens'][0] and r['stop_reasons'][i] == sar['stop_reasons'][0]:
                        eq_single += 1
            mean_dlen = (sum(sum(r['draft_prompt_lens']) for r in rows) / total_seqs) if rows[0]['draft_prompt_lens'] else None
            mean_plen = sum(sum(r['prompt_lens']) for r in rows) / total_seqs
            out[bkey][m] = dict(
                batches=len(rows),
                requests=total_seqs,
                output_tokens=tok,
                decode_seconds=round(sec, 4),
                agg_tok_s=round(tps, 3),
                decode_speedup=round(tps / ar_tps, 4),
                accepted_length=round(acc / cyc, 4) if cyc > 0 else None,
                equal_to_batched_ar=eq_batched,
                equal_to_single_ar=eq_single,
                mean_target_prompt_tokens=round(mean_plen, 1),
                mean_draft_prompt_tokens=round(mean_dlen, 1) if mean_dlen is not None else None,
            )
    return out


def run_benchmark_worker(args):
    """Run S1 (temperature) + S2 (batch) for one benchmark on one 2-GPU pair."""
    t_worker_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = out_dir / 'results'
    res_dir.mkdir(parents=True, exist_ok=True)
    bench = args.benchmark
    n_tasks = args.n_tasks
    strata = tuple(int(x) for x in args.strata.split(','))
    max_new = args.max_new_tokens

    selected = select_requests(bench, n_tasks, strata=strata)
    frozen_cache = {}
    full_reqs = [load_frozen_request(q, frozen_cache, max_new) for q in selected]
    req_ids = [f"{q['task_id']}:t{q['turn']}" for q in selected]

    backends = build_gemma_backends()
    ref_backend = backends['eagle3_c3']

    # Warmup all 5 methods once using a single prefill snapshot
    warm_req = dict(full_reqs[0], generation=dict(max_new_tokens=16, temperature=0.0, repetition_penalty=1.0))
    warm_snap = prefill_snapshot(ref_backend, warm_req)
    for m in METHODS:
        run_batched_decode(backends[m], m, [warm_snap], temperature=0.0, seed=1)
        backends[m].release_idle_resources()
    del warm_snap
    print(f'[{bench}] Warmup complete in {time.time() - t_worker_start:.1f}s for {len(selected)} requests (max_new={max_new})', flush=True)

    # Group by stratum, length-bucket within each stratum, and process in blocks of max(BATCH_SIZES)=4
    # so every request is prefilled EXACTLY ONCE and reused across all T and B evaluations.
    by_stratum = {}
    for idx_all, (q, req, rid) in enumerate(zip(selected, full_reqs, req_ids)):
        by_stratum.setdefault(int(q['stratum']), []).append((idx_all, q, req, rid))

    max_B = max(BATCH_SIZES)
    jsonl_path = res_dir / f'records_{bench}.jsonl'
    records = []
    block_idx = 0
    with jsonl_path.open('w') as stream:
        for s in sorted(by_stratum, reverse=True):
            items = sorted(by_stratum[s], key=lambda it: len(json.dumps(it[2]['messages'])))
            assert len(items) % max_B == 0, f'Stratum {s} size {len(items)} must be divisible by {max_B}'
            for start_i in range(0, len(items), max_B):
                t_blk = time.time()
                grp = items[start_i:start_i + max_B]
                snaps = [prefill_snapshot(ref_backend, it[2]) for it in grp]
                t_pf = time.time() - t_blk

                # S1: Temperature sweep (T in {0.0, 0.6, 1.0}, B = 1) on each request in the block
                for local_i, ((idx_all, q, req, rid), snap) in enumerate(zip(grp, snaps)):
                    for t_idx, temp in enumerate(TEMPERATURES):
                        off = (idx_all + t_idx) % len(METHODS)
                        order = METHODS[off:] + METHODS[:off]
                        seed = 10000 + t_idx * 1000 + idx_all
                        for m in order:
                            res = run_batched_decode(backends[m], m, [snap], temperature=temp, seed=seed)
                            rec = dict(exp='temp', benchmark=bench, stratum=s, request_ids=[rid], **res)
                            records.append(rec)
                            stream.write(json.dumps(rec) + '\n')
                            stream.flush()
                            backends[m].release_idle_resources()

                # S2: Batch size sweep (B in {2, 4}, T = 0.0; B=1 reuses S1 T=0.0 records)
                for B in [b for b in BATCH_SIZES if b > 1]:
                    for sub_start in range(0, max_B, B):
                        sub_grp = grp[sub_start:sub_start + B]
                        sub_snaps = snaps[sub_start:sub_start + B]
                        g_ids = [it[3] for it in sub_grp]
                        off = (block_idx + sub_start) % len(METHODS)
                        order = METHODS[off:] + METHODS[:off]
                        for m in order:
                            res = run_batched_decode(backends[m], m, sub_snaps, temperature=0.0, seed=42)
                            rec = dict(exp='batch', benchmark=bench, stratum=s, request_ids=g_ids, **res)
                            records.append(rec)
                            stream.write(json.dumps(rec) + '\n')
                            stream.flush()
                            backends[m].release_idle_resources()

                del snaps
                block_idx += 1
                print(
                    f'[{bench}] Block {block_idx} (stratum={s}, {max_B} reqs) done in '
                    f'{time.time() - t_blk:.1f}s (prefill={t_pf:.1f}s, total={time.time() - t_worker_start:.1f}s)',
                    flush=True,
                )

    summary = dict(
        benchmark=bench,
        n_tasks=n_tasks,
        strata=list(strata),
        requests=len(selected),
        elapsed_seconds=round(time.time() - t_worker_start, 2),
        temp=summarize_temp_records(records),
        batch=summarize_batch_records(records),
    )
    (res_dir / f'summary_{bench}.json').write_text(json.dumps(summary, indent=2))
    print(f'[{bench}] SUMMARY_DONE elapsed={summary["elapsed_seconds"]}s', flush=True)


def merge_formal_summaries(out_dir: str):
    """Merge per-benchmark JSONL records into pooled + per-benchmark + per-stratum summary.json."""
    res_dir = Path(out_dir) / 'results'
    all_records = []
    by_bench = {}
    for bench in ('balrog', 'sokoban', 'crafter'):
        p = res_dir / f'records_{bench}.jsonl'
        if not p.exists():
            raise FileNotFoundError(f'Missing {p}')
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        all_records.extend(rows)
        by_bench[bench] = dict(
            temp=summarize_temp_records(rows),
            batch=summarize_batch_records(rows),
        )
    by_stratum = {}
    for s in STRATA:
        srows = [r for r in all_records if int(r['stratum']) == s]
        if srows:
            by_stratum[f'S{s}'] = dict(
                temp=summarize_temp_records(srows),
                batch=summarize_batch_records(srows),
            )
    merged = dict(
        benchmarks=['balrog', 'sokoban', 'crafter'],
        total_requests=len({(r['benchmark'], r['request_ids'][0]) for r in all_records if r['exp'] == 'temp' and abs(r['temperature']) < 1e-6 and r['method'] == 'ar'}),
        pooled=dict(
            temp=summarize_temp_records(all_records),
            batch=summarize_batch_records(all_records),
        ),
        by_benchmark=by_bench,
        by_stratum=by_stratum,
    )
    (res_dir / 'summary.json').write_text(json.dumps(merged, indent=2))
    print('MERGED_SUMMARY_OK total_requests=' + str(merged['total_requests']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['unit', 'worker', 'merge'], required=True)
    p.add_argument('--benchmark', default='balrog')
    p.add_argument('--n-tasks', type=int, default=8)
    p.add_argument('--strata', default='1,3,5,7')
    p.add_argument('--max-new-tokens', type=int, default=1024)
    p.add_argument('--out-dir', default='')
    args = p.parse_args()
    if args.mode == 'unit':
        run_unit_tests()
    elif args.mode == 'merge':
        merge_formal_summaries(args.out_dir)
    else:
        run_benchmark_worker(args)


if __name__ == '__main__':
    main()
