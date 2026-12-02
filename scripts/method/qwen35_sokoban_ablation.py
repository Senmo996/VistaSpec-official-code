#!/usr/bin/env python3
"""Qwen3.5-9B Sokoban component breakdown (C1 / C1+C2 / C1+C2+C3 at K=2) and retention
horizon sweep (K in {4, 8, 16}) across EAGLE-3, DFlash, and MMFlash (Exp 4).

Subcommands:
  prepare   --run-type smoke|formal [--max-pairs 3]
  coordinate --run-dir DIR
  execute   --run-dir DIR

Leaves qwen35_baselines.py, qwen35_return.py, and qwen35_return_queue.py untouched.
Strictly restricts GPU selection to physical indices 0..5.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from copy import copy, deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method import qwen35_main as baseline, runs
from scripts.method.qwen35_baselines import DynamicCacheFor, Runner, sync
from scripts.method.qwen35_feasibility import message_text
from scripts.method.qwen35_return import ReTurn
from scripts.method.qwen35_return_data import METHODS, read
from scripts.method.qwen35_return_fit import request_at
from sdbench.backends.eagle3_draft import grouped_attention, rotate_half
from sdbench.backends.gemma_return import GemmaHiddenAttentionMass, SIGNAL_GROUPS, signal_vector

ALLOWED_GPUS = (0, 1, 2, 3, 4, 5)
CANDIDATE_PAIRS = ((0, 1), (2, 3), (4, 5))
PYTHON = baseline.PYTHON
SCRIPT = Path(__file__).resolve()

BASE_RUN = ROOT / 'outputs/experiments/formal/agent-sd-method/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528'
RETURN_QUEUE_RUN = ROOT / 'outputs/experiments/formal/agent-sd-method/20261120-205942-qwen35-return-queue-4dc136'
HORIZONS = (2, 4, 8, 16)


def build_variant_specs():
    """Return ordered list of 24 ablation variant dicts measured per Sokoban request."""
    specs = []
    # 1. Component breakdown at K = 2 (C1 original positions, C1+C2 compacted positions; C1+C2+C3 reused from 4dc136)
    for m in METHODS:
        specs.append({'name': f'{m}_c1_k2', 'method': m, 'keep_k': 2, 'compact_positions': False, 'use_c3': False})
        specs.append({'name': f'{m}_c12_k2', 'method': m, 'keep_k': 2, 'compact_positions': True, 'use_c3': False})
    # 2. Retention horizon sweep K in {4, 8, 16} without and with C3
    for k in (4, 8, 16):
        for m in METHODS:
            specs.append({'name': f'{m}_c12_k{k}', 'method': m, 'keep_k': k, 'compact_positions': True, 'use_c3': False})
        for m in METHODS:
            specs.append({'name': f'{m}_c123_k{k}', 'method': m, 'keep_k': k, 'compact_positions': True, 'use_c3': True})
    return specs


VARIANT_SPECS = build_variant_specs()


def keep_rows_k(ids, turn_start, roles, keep_k):
    """Keep system/prefix, current user turn, and the last `keep_k` user and assistant turns."""
    marker_rows = (ids[:-1] == turn_start).nonzero().flatten()
    starts = marker_rows.tolist()
    role_ids = ids.index_select(0, marker_rows + 1).tolist()
    segments = [
        (roles.get(role, 'other'), i, end)
        for role, i, end in zip(role_ids, starts, starts[1:] + [ids.numel()])
    ]
    user_segments = [idx for idx, (role, _, _) in enumerate(segments) if role == 'user']
    if not user_segments:
        raise ValueError('Qwen template has no user turn')
    current = user_segments[-1]
    keep = torch.ones_like(ids, dtype=torch.bool)
    for role in ('user', 'assistant'):
        past = [(i, end) for who, i, end in segments[:current] if who == role]
        drop = past if keep_k <= 0 else past[:-keep_k]
        for i, end in drop:
            keep[i:end] = False
    return keep


def eagle_step_pos(draft, embed, hidden, cache, slot_start, rope_pos):
    """Single EAGLE-3 decoder pass with explicit cache slot offset decoupled from 1D RoPE positions."""
    m, a = draft.midlayer, draft.midlayer.self_attn
    x = torch.cat([m.input_layernorm(embed), m.hidden_norm(hidden)], -1)
    n = x.shape[1]
    p = rope_pos.to(x.dtype)[:, None] * draft.freq
    phase = torch.cat([p, p], -1)

    def project(linear, heads):
        y = linear(x).reshape(1, n, heads, a.head_dim).transpose(1, 2)
        r, rest = y.split([draft.rot_dim, a.head_dim - draft.rot_dim], dim=-1)
        return torch.cat([r * phase.cos() + rotate_half(r) * phase.sin(), rest], -1)

    q, k = project(a.q_proj, a.heads), project(a.k_proj, a.kv_heads)
    v = a.v_proj(x).reshape(1, n, a.kv_heads, a.head_dim).transpose(1, 2)
    end = slot_start + n
    cache[0, :, :, slot_start:end] = k
    cache[1, :, :, slot_start:end] = v
    bias = x.new_zeros((n, end))
    if n > 1:
        bias[:, slot_start:] = x.new_full((n, n), torch.finfo(x.dtype).min).triu(1)
    y = grouped_attention(q, cache[0, :, :, :end], cache[1, :, :, :end], bias, a.head_dim ** -0.5)
    h = hidden + a.o_proj(y.transpose(1, 2).reshape(1, n, -1))
    return h + m.mlp(m.post_attention_layernorm(h))


def eagle_propose_orig_pos(draft, features, shifted_tokens, embed, cache, compact_end, orig_positions, orig_gen_start, count):
    """EAGLE-3 greedy chain proposal using cropped cache slots (`compact_end`) and original 1D RoPE positions."""
    slot = compact_end - features.shape[1]
    hidden = None
    for f, t, rpos in zip(features.split(256, dim=1), shifted_tokens.split(256, dim=1), orig_positions.split(256, dim=0)):
        hidden = eagle_step_pos(draft, embed(t), draft.fc(f), cache, slot, rpos)[:, -1:]
        slot += t.shape[1]
    tokens = []
    for i in range(count):
        ix = draft.lm_head(draft.norm(hidden)).argmax(-1)
        token = ix + draft.d2t[ix]
        tokens.append(token)
        if i + 1 < count:
            rpos_step = orig_positions.new_tensor([orig_gen_start + i])
            hidden = eagle_step_pos(draft, embed(token), hidden, cache, compact_end + i, rpos_step)
    return torch.cat(tokens, dim=1)


def clone_prompt_cache(base_cache, config):
    """Share immutable prompt DynamicLayer KV tensors and privately clone mutable LinearAttentionLayer states."""
    fresh = DynamicCache(config=config)
    layers = []
    for layer in base_cache.layers:
        if type(layer) is DynamicLayer:
            layers.append(copy(layer))
        elif type(layer) is LinearAttentionLayer:
            layers.append(deepcopy(layer))
        else:
            layers.append(deepcopy(layer))
    fresh.layers = layers
    return fresh


class MultiHorizonQueryMass(GemmaHiddenAttentionMass):
    """Measure last-prompt-row attention mass across multiple keep_k masks in one prefill."""

    def __init__(self):
        super().__init__(torch)

        def attend(module, query, key, value, attention_mask, **kwargs):
            if isinstance(module, Qwen3_5Attention) and self.length is not None and key.shape[-2] == self.length:
                self._measure(module, query, key)
            return self.original(module, query, key, value, attention_mask, **kwargs)

        self.attend = attend

    def collect_named(self, names, expected_layers):
        layers = sorted(next(iter(self.mass.values()))) if self.mass else []
        if layers != list(expected_layers):
            raise RuntimeError(f'Expected full-attention layers {expected_layers}, measured {layers}')
        return {name: [self.mass[name][i] for i in layers] for name in names}


class AblationReTurn(ReTurn):
    """Generalized Qwen3.5 ReTurn supporting arbitrary keep_k, original vs compacted positions, and optional C3."""

    def __init__(self, matrix, methods, checkpoints=None):
        super().__init__(matrix, methods, checkpoints)
        self.multi_mass = MultiHorizonQueryMass()
        self.union_layers = sorted({i for d in self.drafts.values() for i in d.target_layer_ids})
        self.layer_columns = {m: [self.union_layers.index(i) for i in d.target_layer_ids] for m, d in self.drafts.items()}

    def layout_k(self, ids_1d, keep_k):
        keep = keep_rows_k(ids_1d, self.turn_start, self.roles, keep_k)
        image = ids_1d == self.target.config.image_token_id
        return keep, dict(hidden_image=~keep & image, hidden_text=~keep & ~image)

    @contextmanager
    def measure_multi_mass(self, length, groups):
        self.multi_mass.arm(length, groups)
        self.multi_mass.install()
        try:
            yield
        finally:
            self.multi_mass.disarm()
            self.multi_mass.uninstall()

    def _decode_from_prefill(self, method, ids, root, ctx, delta, cache, rows, s_vec, limit, compact_positions, use_c3):
        draft = self.drafts[method]
        net = self.correctors.get(method) if use_c3 else None
        if use_c3 and net is None:
            raise ValueError(f'use_c3=True requested for {method} without loaded C3 checkpoint')
        self.active = tuple(draft.target_layer_ids)
        prompt_len = ids.shape[1]
        start = prompt_len
        dropped = prompt_len - int(rows.numel())

        cache.activate_past_recording()
        sync()
        middle = time.perf_counter()

        if method == 'eagle3':
            shifted = torch.cat([ids[:, 1:], ids.new_tensor([[root]])], dim=1).index_select(1, rows)
            attn = draft.midlayer.self_attn
            dcache = self.embed.weight.new_empty((2, 1, attn.kv_heads, rows.numel() + limit + 8, attn.head_dim))
        else:
            dcache = DynamicCacheFor(draft.config)

        out, accepted_total, cycles, rejects, corrected_rows = [root], 0, 0, 0, 0
        hook = None
        if use_c3:
            def rectify(module, args, h):
                nonlocal corrected_rows
                if cycles:
                    corrected_rows += h.shape[1]
                    return h - net(h, s_vec)
                return h

            projection = draft.fc if method == 'eagle3' else draft.hidden_norm
            hook = projection.register_forward_hook(rectify)

        try:
            while len(out) < limit and root not in self.stop:
                compact = start - dropped
                block = ids.new_tensor([[root]])
                if method == 'eagle3':
                    if compact_positions:
                        extra = draft.propose(ctx, shifted, self.embed, dcache, compact, self.matrix['eagle3_draft_tokens'])
                    else:
                        orig_pos = rows if cycles == 0 else torch.arange(start - ctx.shape[1], start, device=ids.device)
                        extra = eagle_propose_orig_pos(
                            draft, ctx, shifted, self.embed, dcache, compact, orig_pos, start, self.matrix['eagle3_draft_tokens']
                        )
                    block = torch.cat([block, extra], 1)
                else:
                    block = block.expand(1, draft.block_size).clone()
                    block[:, 1:] = draft.mask_token_id
                    if compact_positions:
                        dpos = torch.arange(compact - ctx.shape[1], compact + draft.block_size, device=ids.device)[None]
                    elif cycles == 0:
                        dpos = torch.cat([rows, torch.arange(start, start + draft.block_size, device=ids.device)])[None]
                    else:
                        dpos = torch.arange(start - ctx.shape[1], start + draft.block_size, device=ids.device)[None]
                    hidden = draft(
                        target_hidden=ctx, noise_embedding=self.embed(block), position_ids=dpos,
                        past_key_values=dcache, use_cache=True,
                    )
                    Runner.crop_to(dcache, compact)
                    block[:, 1:] = draft.compute_logits(hidden[:, 1:], self.head).argmax(-1)

                pos = torch.arange(start + delta, start + delta + block.shape[1], device=ids.device)[None, None].expand(3, 1, -1)
                snapshot = [cache.layers[i].recurrent_states[0].clone() for i in self.linear]
                h, ctx = self.forward(cache, self.embed(block), pos)
                post = self.head(h.to(ids.device)).argmax(-1)
                accepted = int((post[:, :-1] == block[:, 1:]).cumprod(1).sum())
                committed = accepted + 1
                root = int(post[0, accepted])
                new = block[0, 1:committed].tolist() + [root]
                for index, token in enumerate(new):
                    out.append(token)
                    accepted_total += int(index < accepted)
                    if token in self.stop or len(out) == limit:
                        break
                cycles += 1
                rejects += int(committed < block.shape[1])
                if out[-1] in self.stop or len(out) == limit:
                    break
                if committed < block.shape[1]:
                    Runner.crop_to(cache, start)
                    for i, state in zip(self.linear, snapshot):
                        cache.layers[i].recurrent_states[0].copy_(state)
                    _, ctx = self.forward(cache, self.embed(block[:, :committed]), pos[..., :committed])
                Runner.crop_to(cache, start + committed)
                ctx = ctx[:, :committed]
                if method == 'eagle3':
                    shifted = ids.new_tensor([new])
                start += committed
        finally:
            if hook is not None:
                hook.remove()
        sync()
        end = time.perf_counter()
        return dict(
            tokens=out,
            stop_reason='eos' if out[-1] in self.stop else 'length',
            decode_seconds=end - middle,
            accepted=accepted_total,
            verification_cycles=cycles,
            rejected_cycles=rejects,
            input_tokens=prompt_len,
            dropped_prompt_rows=dropped,
            corrected_generated_rows=corrected_rows,
        )

    def prefill_selected_cpu(self, inputs, cache, keep_mask):
        """Chunked target prefill identical to qwen35_baselines.prefill, streaming only kept rows to CPU."""
        ids, grid = inputs.input_ids, inputs.get('image_grid_thw')
        emb = self.embed(ids)
        if grid is not None:
            images = inputs.pixel_values.split(grid.prod(-1).tolist())
            feats = [self.model.get_image_features(px, shape[None], return_dict=True).pooler_output[0]
                     for px, shape in zip(images, grid)]
            feats = torch.cat(feats)
            mask, _ = self.model.get_placeholder_mask(ids, inputs_embeds=emb, image_features=feats)
            emb = emb.masked_scatter(mask, feats)
            pos, delta = self.model.get_rope_index(ids, mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=grid)
            delta = int(delta.item())
            del feats, mask
        else:
            pos = torch.arange(ids.shape[1], device=ids.device)[None, None].expand(3, 1, -1)
            delta = 0
        ctx_cpu = []
        hidden = None
        for offset in range(0, ids.shape[1], 512):
            end = min(offset + 512, ids.shape[1])
            hidden, features = self.forward(cache, emb[:, offset:end], pos[..., offset:end])
            if features is not None:
                chunk_keep = keep_mask[offset:end].to(features.device)
                if bool(chunk_keep.any()):
                    ctx_cpu.append(features[:, chunk_keep].cpu())
            del features
        last = int(self.head(hidden[:, -1:].to(self.head.weight.device)).argmax(-1))
        del emb, hidden
        return last, (torch.cat(ctx_cpu, 1) if ctx_cpu else None), delta

    @torch.inference_mode()
    def run_single_variant(self, method, request, bench, *, keep_k=2, compact_positions=True, use_c3=True):
        """Cold prefill + decode for a single ablation variant (reference path for equivalence checks)."""
        draft = self.drafts[method]
        inputs = self.encode(request, bench)
        ids = inputs.input_ids
        limit = request['generation']['max_new_tokens']
        if ids.shape[1] + limit > self.matrix['max_context_tokens'] or limit < 1:
            raise ValueError('Invalid prompt plus generation length')
        self.active = tuple(draft.target_layer_ids)
        cache = DynamicCache(config=self.target.config)
        sync()
        before = time.perf_counter()
        keep, groups = self.layout_k(ids[0], keep_k)
        rows = keep.nonzero().flatten()
        if use_c3:
            with self.measure_mass(groups):
                root, ctx_cpu, delta = self.prefill_selected_cpu(inputs, cache, keep)
                s_vec = self.signal(ids.device)
        else:
            root, ctx_cpu, delta = self.prefill_selected_cpu(inputs, cache, keep)
            s_vec = None
        ctx = ctx_cpu.to(ids.device)
        del ctx_cpu
        prefill_seconds = time.perf_counter() - before
        res = self._decode_from_prefill(
            method, ids, root, ctx, delta, cache, rows, s_vec, limit, compact_positions, use_c3
        )
        del cache, ctx
        decode_seconds = res.pop('decode_seconds')
        res['timings'] = dict(prefill_seconds=prefill_seconds, decode_seconds=decode_seconds)
        return res

    @torch.inference_mode()
    def run_shared_variants(self, specs, request, bench):
        """Prefill target once, then evaluate each variant in `specs` from a clean cloned target cache."""
        inputs = self.encode(request, bench)
        ids = inputs.input_ids
        limit = request['generation']['max_new_tokens']
        if ids.shape[1] + limit > self.matrix['max_context_tokens'] or limit < 1:
            raise ValueError('Invalid prompt plus generation length')
        ks = sorted({s['keep_k'] for s in specs})
        layouts = {}
        multi_groups = {}
        union_keep = torch.zeros_like(ids[0], dtype=torch.bool)
        for k in ks:
            keep, grp = self.layout_k(ids[0], k)
            union_keep |= keep
            layouts[k] = keep.nonzero().flatten()
            for gname, mask in grp.items():
                multi_groups[f'k{k}_{gname}'] = mask
        union_rows_cpu = union_keep.nonzero().flatten().cpu()

        self.active = tuple(self.union_layers)
        base_cache = DynamicCache(config=self.target.config)
        sync()
        before = time.perf_counter()
        with self.measure_multi_mass(ids.shape[1], multi_groups):
            root, ctx_union_cpu, delta = self.prefill_selected_cpu(inputs, base_cache, union_keep)
            raw_signals = self.multi_mass.collect_named(list(multi_groups), self.full_layers)
        sync()
        prefill_seconds = time.perf_counter() - before

        signals_by_k = {}
        for k in ks:
            sig = {g: raw_signals[f'k{k}_{g}'] for g in SIGNAL_GROUPS}
            signals_by_k[k] = signal_vector(torch, sig).to(ids.device)[None]

        hidden_size = self.lm.config.hidden_size
        outputs = {}
        for spec in specs:
            m = spec['method']
            k = spec['keep_k']
            rows = layouts[k]
            sub_idx = torch.searchsorted(union_rows_cpu, rows.cpu())
            pieces = ctx_union_cpu.index_select(1, sub_idx).split(hidden_size, dim=-1)
            cols = self.layer_columns[m]
            ctx_m = torch.cat([pieces[c] for c in cols], dim=-1).to(ids.device)
            v_cache = clone_prompt_cache(base_cache, self.target.config)
            res = self._decode_from_prefill(
                m,
                ids,
                root,
                ctx_m,
                delta,
                v_cache,
                rows,
                signals_by_k[k] if spec['use_c3'] else None,
                limit,
                spec['compact_positions'],
                spec['use_c3'],
            )
            decode_seconds = res.pop('decode_seconds')
            res['timings'] = dict(prefill_seconds=prefill_seconds, decode_seconds=decode_seconds)
            outputs[spec['name']] = res
            del v_cache, ctx_m
        del base_cache, ctx_union_cpu
        torch.cuda.empty_cache()
        return outputs


def repeat_distance_info(req, reply_text):
    """Return (min_distance_or_None, bucket_name) comparing `reply_text` against past assistant replies."""
    past_replies = [message_text(m).strip() for m in req['messages'] if m['role'] == 'assistant']
    norm = reply_text.strip()
    for d in range(1, len(past_replies) + 1):
        if past_replies[-d] == norm:
            if d <= 2:
                return d, 'within_2'
            if d <= 8:
                return d, 'dist_3_to_8'
            return d, 'dist_gt_8'
    return None, 'no_exact_match'


def verified_4dc136_checkpoints():
    stages = read(RETURN_QUEUE_RUN / 'results/stages.json')
    ck = {}
    for fit_dir in map(Path, stages['fit']):
        m = read(fit_dir / 'run.json')['method']
        s = read(fit_dir / 'summary.json')
        if digest(s['checkpoint']) != s['sha256']:
            raise ValueError(f'C3 checkpoint hash mismatch for {m}: {s["checkpoint"]}')
        ck[m] = {'path': s['checkpoint'], 'sha256': s['sha256']}
    if set(ck) != set(METHODS):
        raise ValueError(f'Expected checkpoints for {METHODS}, found {sorted(ck)}')
    return ck


def state_write(out, **values):
    write(out / 'results/state.json', dict(at=now(), **values))


def prepare(run_type, max_pairs=3, reuse_from=None):
    q_run = read(RETURN_QUEUE_RUN / 'run.json')
    split = read(q_run['split'])
    if digest(q_run['split']) != q_run['split_sha256']:
        raise ValueError('split.json hash mismatch')
    ck = verified_4dc136_checkpoints()
    sok_ref = split['frozen']['sokoban']
    if digest(sok_ref['path']) != sok_ref['sha256']:
        raise ValueError('Frozen Sokoban requests.json changed')

    matrix = dict(q_run['matrix'], allowed_gpu_indices=list(ALLOWED_GPUS))
    resources = q_run['resources']
    reuse_paths = [str(Path(p).resolve()) for p in (reuse_from or [])]

    out, run = runs.archive(run_type, 'qwen35-sokoban-ablation')
    directory(out / 'results', '# Qwen3.5 Sokoban Ablation\n\nComponent breakdown (C1/C2/C3) and K={2,4,8,16} sweep.')

    sources = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            SCRIPT,
            ROOT / 'scripts/method/qwen35_baselines.py',
            ROOT / 'scripts/method/qwen35_return.py',
            ROOT / 'scripts/method/qwen35_return_fit.py',
            ROOT / 'sdbench/backends/gemma_return.py',
            ROOT / 'envs/qwen35/lib/python3.12/site-packages/dflash/model.py',
        ]
    }
    if run_type == 'smoke':
        smoke_rows = [s for s in split['smoke'] if s['benchmark'] == 'sokoban']
        if len(smoke_rows) < 2:
            raise ValueError('Expected at least 2 Sokoban smoke requests in split.json')
        table = baseline.gpu_table()
        busy = baseline.active_project_gpus(table)
        free = [
            p for p in CANDIDATE_PAIRS
            if all(g in ALLOWED_GPUS and g not in busy and table[g]['memory'] < 500 for g in p)
        ]
        if not free:
            raise RuntimeError('No free GPU pair in 0..5 for Qwen3.5 Sokoban smoke')
        pair = free[0]
        run.update(
            purpose='GPU smoke check for Qwen3.5 Sokoban C1/C1+C2/C1+C2+C3 breakdown and K={4,8,16} sweep '
                    '(verifying AR equality and cold-vs-shared-prefill exact equivalence).',
            stage='smoke',
            matrix=matrix,
            resources=resources,
            checkpoints=ck,
            baseline=str(BASE_RUN),
            return_queue=str(RETURN_QUEUE_RUN),
            rows=smoke_rows[:2],
            gpu_indices=list(pair),
            gpu_uuids=[table[g]['uuid'] for g in pair],
            source_hashes=sources,
            budget=dict(gpu_count=2, max_new_tokens=48, requests=2, variants=len(VARIANT_SPECS), wall_clock_limit=None, retries=0),
            acceptance='100% AR token/stop match across all 24 variants and exact match between shared and cold prefill.',
        )
        write(out / 'placement.json', {'gpu_indices': run['gpu_indices'], 'gpu_uuids': run['gpu_uuids']}, exclusive=True)
        runs.seal(
            out,
            run,
            [
                'env',
                f'CUDA_VISIBLE_DEVICES={",".join(run["gpu_uuids"])}',
                'NVIDIA_TF32_OVERRIDE=0',
                'PYTORCH_ALLOC_CONF=expandable_segments:True',
                'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                str(PYTHON),
                '-B',
                '-u',
                str(SCRIPT),
                'execute',
                '--run-dir',
                str(out),
            ],
        )
        runs.launch(out, run)
        print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], pair=pair), indent=1))
        return 0

    # Formal sharded coordinator across free pairs in (0,1), (2,3), (4,5)
    run.update(
        purpose='Formal Qwen3.5-9B Sokoban 50-task (400-request) component breakdown (C1 / C1+C2 / C1+C2+C3 at K=2) '
                'and retention horizon sweep (K in {4, 8, 16}) across EAGLE-3, DFlash, and MMFlash.',
        stage='coordinate',
        matrix=matrix,
        resources=resources,
        checkpoints=ck,
        baseline=str(BASE_RUN),
        return_queue=str(RETURN_QUEUE_RUN),
        frozen_sokoban=sok_ref,
        max_pairs=max_pairs,
        allowed_gpus=list(ALLOWED_GPUS),
        variant_specs=VARIANT_SPECS,
        reuse_from=reuse_paths,
        source_hashes=sources,
        budget=dict(
            max_gpu_pairs=max_pairs,
            allowed_gpus=list(ALLOWED_GPUS),
            heldout_requests=400,
            new_variants=len(VARIANT_SPECS),
            new_measurements=400 * len(VARIANT_SPECS),
            reused_measurements=400 * 7,
            wall_clock_limit=None,
            retries=0,
        ),
        acceptance='All shards exit 0; 9,600/9,600 new measurements match AR tokens and stop_reason; '
                   'overall and repeat-distance stratified tables written.',
    )
    runs.seal(out, run, ['env', 'CUDA_VISIBLE_DEVICES=', str(PYTHON), '-B', '-u', str(SCRIPT), 'coordinate', '--run-dir', str(out)])
    state_write(out, stage='starting')
    runs.launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs']), indent=1))
    return 0


def spawn_shard(parent, r, offset, rows, pair, table):
    out, sr = runs.archive('formal', f'qwen35-sokoban-ablation-{offset:03d}', 'eval')
    directory(out / 'results', '# Sokoban ablation shard\n\nPer-request measurements for 24 variants.')
    sr.update(
        purpose=f'Qwen3.5 Sokoban ablation shard {offset:03d}..{offset + len(rows) - 1:03d} on pair {pair}.',
        parent=str(parent),
        stage='shard',
        offset=offset,
        rows=rows,
        matrix=r['matrix'],
        resources=r['resources'],
        checkpoints=r['checkpoints'],
        baseline=r['baseline'],
        source_hashes=r['source_hashes'],
        gpu_indices=list(pair),
        gpu_uuids=[table[g]['uuid'] for g in pair],
        budget=dict(gpu_count=2, max_new_tokens=r['matrix']['max_new_tokens'], requests=len(rows), variants=len(VARIANT_SPECS), wall_clock_limit=None, retries=0),
    )
    write(out / 'placement.json', {'gpu_indices': sr['gpu_indices'], 'gpu_uuids': sr['gpu_uuids']}, exclusive=True)
    runs.seal(
        out,
        sr,
        [
            'env',
            f'CUDA_VISIBLE_DEVICES={",".join(sr["gpu_uuids"])}',
            'NVIDIA_TF32_OVERRIDE=0',
            'PYTORCH_ALLOC_CONF=expandable_segments:True',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
            str(PYTHON),
            '-B',
            '-u',
            str(SCRIPT),
            'execute',
            '--run-dir',
            str(out),
        ],
    )
    runs.launch(out, sr)
    return out


def execute_worker(out, r):
    if any(g not in ALLOWED_GPUS for g in r['gpu_indices']) or len(r['gpu_indices']) != 2:
        raise ValueError(f'Invalid GPU pair: {r["gpu_indices"]}')
    baseline.setup_gpu(out, r)
    for name, sha in r['source_hashes'].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f'Changed source: {name}')
    ck_paths = {}
    for m in METHODS:
        rec = r['checkpoints'][m]
        if digest(rec['path']) != rec['sha256']:
            raise ValueError(f'Changed checkpoint for {m}')
        ck_paths[m] = rec['path']

    rows = r['rows']
    checked_files = {}
    for q in rows:
        tf = q['task_file']
        if tf not in checked_files:
            checked_files[tf] = digest(tf)
        if checked_files[tf] != q['task_file_sha256']:
            raise ValueError(f'Changed trajectory file: {tf}')

    backend = AblationReTurn(r['matrix'], METHODS, ck_paths)
    is_smoke = r['stage'] == 'smoke'
    cap = r['budget']['max_new_tokens']

    ar_ref = {}
    if not is_smoke:
        for line in (Path(r['baseline']) / 'results/sokoban/measurements.jsonl').open():
            rec = json.loads(line)
            if rec['method'] == 'ar':
                ar_ref[(rec['task_id'], rec['turn'])] = (rec['tokens'], rec['stop_reason'])

    cold_checks = 0
    dropped_counts, corrected_counts, rejected_counts = Counter(), Counter(), Counter()
    with (out / 'results/measurements.jsonl').open('x') as handle:
        for i, q in enumerate(rows):
            req = request_at(q, cap)
            bench = q['benchmark']
            if i == 0:
                warm = dict(req, generation=dict(req['generation'], max_new_tokens=4))
                backend.run_shared_variants(VARIANT_SPECS[:3], warm, bench)

            if is_smoke:
                ref = backend.generate('ar', req, bench)
                exp_tokens, exp_stop = ref['tokens'], ref['stop_reason']
            else:
                exp_tokens, exp_stop = ar_ref[(q['task_id'], q['turn'])]

            rot = (i + r.get('offset', 0)) % len(VARIANT_SPECS)
            rotated_specs = VARIANT_SPECS[rot:] + VARIANT_SPECS[:rot]
            shared_out = backend.run_shared_variants(rotated_specs, req, bench)

            if is_smoke:
                # Verify cold single-variant vs shared-prefill equivalence across all 3 drafters on real GPUs.
                for check_spec in (
                    {'name': 'eagle3_c1_k2', 'method': 'eagle3', 'keep_k': 2, 'compact_positions': False, 'use_c3': False},
                    {'name': 'dflash_c123_k4', 'method': 'dflash', 'keep_k': 4, 'compact_positions': True, 'use_c3': True},
                    {'name': 'mmflash_c12_k8', 'method': 'mmflash', 'keep_k': 8, 'compact_positions': True, 'use_c3': False},
                ):
                    cold = backend.run_single_variant(
                        check_spec['method'],
                        req,
                        bench,
                        keep_k=check_spec['keep_k'],
                        compact_positions=check_spec['compact_positions'],
                        use_c3=check_spec['use_c3'],
                    )
                    got_s = shared_out[check_spec['name']]
                    for key in ('tokens', 'stop_reason', 'accepted', 'verification_cycles', 'rejected_cycles', 'dropped_prompt_rows', 'corrected_generated_rows'):
                        if cold[key] != got_s[key]:
                            raise ValueError(f'Cold vs shared mismatch on {check_spec["name"]} field {key}: {cold[key]} != {got_s[key]}')
                    cold_checks += 1

            for order_idx, spec in enumerate(rotated_specs):
                vname = spec['name']
                got = shared_out[vname]
                if not all(math.isfinite(t) and t > 0 for t in got['timings'].values()):
                    raise ValueError(f'Invalid timings on {vname}, {q}')
                if got['tokens'] != exp_tokens or got['stop_reason'] != exp_stop:
                    raise ValueError(f'AR token/stop mismatch on {vname} at {q["task_id"]} turn {q["turn"]}')
                if not spec['use_c3'] and got['corrected_generated_rows'] != 0:
                    raise ValueError(f'Expected 0 corrected rows when use_c3=False on {vname}')
                dropped_counts[vname] += got['dropped_prompt_rows']
                corrected_counts[vname] += got['corrected_generated_rows']
                rejected_counts[vname] += got['rejected_cycles']
                handle.write(
                    json.dumps(
                        dict(
                            q,
                            method=vname,
                            order=order_idx,
                            source_run=out.name,
                            gpu_indices=r['gpu_indices'],
                            **got,
                        )
                    )
                    + '\n'
                )
            handle.flush()
            state_write(out, stage=r['stage'], completed=i + 1, total=len(rows))

    if is_smoke:
        if any(dropped_counts[s['name']] == 0 for s in VARIANT_SPECS if s['keep_k'] == 2):
            raise ValueError('Smoke must exercise prompt cropping on late Sokoban turn')
        if any(corrected_counts[s['name']] == 0 for s in VARIANT_SPECS if s['use_c3']):
            raise ValueError('Smoke must exercise C3 generated-row correction')
    return dict(
        actual_requests=len(rows),
        measurements=len(rows) * len(VARIANT_SPECS),
        lossless_matched=len(rows) * len(VARIANT_SPECS),
        cold_equivalence_checks=cold_checks,
        raw_results='results/measurements.jsonl',
    )


def load_verified_reused_rows(reuse_from, qs, ar_by_key):
    """Load complete, AR-lossless 24-variant request records from prior formal shards."""
    expected_vnames = {s['name'] for s in VARIANT_SPECS}
    q_by_key = {(q['task_id'], q['turn']): q for q in qs}
    grouped = defaultdict(dict)
    for raw_p in (reuse_from or []):
        p = Path(raw_p)
        mpath = p / 'results/measurements.jsonl' if p.is_dir() else p
        if not mpath.exists():
            raise FileNotFoundError(f'Reuse measurements file not found: {mpath}')
        with mpath.open() as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (rec['task_id'], rec['turn'])
                vm = rec.get('method')
                if key not in q_by_key or vm not in expected_vnames:
                    continue
                if rec.get('task_file_sha256') != q_by_key[key]['task_file_sha256']:
                    continue
                ar = ar_by_key[key]
                if rec.get('tokens') != ar['tokens'] or rec.get('stop_reason') != ar['stop_reason']:
                    continue
                timings = rec.get('timings', {})
                if not timings or not all(math.isfinite(t) and t > 0 for t in timings.values()):
                    continue
                grouped[key][vm] = rec
    reused_rows = []
    reused_keys = set()
    for q in qs:
        key = (q['task_id'], q['turn'])
        if set(grouped.get(key, {})) == expected_vnames:
            reused_keys.add(key)
            for s in VARIANT_SPECS:
                reused_rows.append(grouped[key][s['name']])
    return reused_keys, reused_rows


def coordinate(out, r):
    for name, sha in r['source_hashes'].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f'Changed source: {name}')
    sok_ref = r['frozen_sokoban']
    if digest(sok_ref['path']) != sok_ref['sha256']:
        raise ValueError('Frozen Sokoban requests.json changed')
    qs = read(sok_ref['path'])
    if len(qs) != 400:
        raise ValueError(f'Expected 400 frozen Sokoban requests, got {len(qs)}')

    base_dir = Path(r['baseline']) / 'results/sokoban'
    orig_rows = [json.loads(line) for line in (base_dir / 'measurements.jsonl').open()]
    ar_by_key = {(row['task_id'], row['turn']): row for row in orig_rows if row['method'] == 'ar'}

    reused_keys, reused_new_rows = load_verified_reused_rows(r.get('reuse_from', []), qs, ar_by_key)
    remaining_qs = [q for q in qs if (q['task_id'], q['turn']) not in reused_keys]

    if remaining_qs:
        # Balance shards into waves of r['max_pairs'] (target ~30-35 requests/shard)
        n_pairs = max(1, int(r.get('max_pairs', 3)))
        waves = max(1, math.ceil(len(remaining_qs) / (n_pairs * 35)))
        n_shards = min(len(remaining_qs), waves * n_pairs)
        base_sz, extra = divmod(len(remaining_qs), n_shards)
        chunks = []
        pos = 0
        for idx in range(n_shards):
            sz = base_sz + (1 if idx < extra else 0)
            chunks.append((pos, remaining_qs[pos:pos + sz]))
            pos += sz
        pending = deque(chunks)
    else:
        pending = deque()

    active, finished = {}, []
    while pending or active:
        for pair, shard_dir in list(active.items()):
            st = baseline.terminal(shard_dir)
            if st is True:
                finished.append(shard_dir)
                del active[pair]
            elif st is False:
                raise RuntimeError(f'Sokoban ablation shard failed: {shard_dir}')
        if pending:
            table = baseline.gpu_table()
            busy = baseline.active_project_gpus(table)
            if (ROOT / 'outputs/logs/profile/formal/gpu1_exp5.lock').exists():
                busy.add(1)
            launched_this_tick = 0
            for pair in CANDIDATE_PAIRS:
                if not pending or len(active) >= r['max_pairs']:
                    break
                if pair not in active and all(g in ALLOWED_GPUS and g not in busy and table[g]['memory'] < 500 for g in pair):
                    if launched_this_tick > 0:
                        time.sleep(3)
                    offset, chunk = pending.popleft()
                    active[pair] = spawn_shard(out, r, offset, chunk, pair, table)
                    launched_this_tick += 1
        state_write(
            out,
            stage='measuring',
            reused_requests=len(reused_keys),
            remaining_requests=len(remaining_qs),
            pending_shards=len(pending),
            active={str(k): str(v) for k, v in active.items()},
            completed_shards=[str(v) for v in finished],
        )
        if pending or active:
            time.sleep(20)

    # Merge with ba6528 (ar, eagle3, dflash, mmflash) and 4dc136 (K=2 C1+C2+C3)
    q_stages = read(Path(r['return_queue']) / 'results/stages.json')
    ret_k2_rows = []
    for mdir in map(Path, q_stages['measure']):
        mmeta = read(mdir / 'run.json')
        if mmeta['rows'][0]['benchmark'] == 'sokoban':
            for line in (mdir / 'results/measurements.jsonl').open():
                rec = json.loads(line)
                # Map eagle3_return -> eagle3_c123_k2 so naming is uniform across K=2,4,8,16
                base_m = rec['method'].removesuffix('_return')
                ret_k2_rows.append(dict(rec, method=f'{base_m}_c123_k2'))

    new_rows = list(reused_new_rows)
    for sdir in sorted(finished, key=lambda p: read(p / 'run.json')['offset']):
        smeta = read(sdir / 'run.json')
        off = smeta['offset']
        if smeta['rows'] != remaining_qs[off:off + len(smeta['rows'])]:
            raise ValueError(f'Shard rows mismatch at offset {off}: {sdir}')
        new_rows.extend(json.loads(line) for line in (sdir / 'results/measurements.jsonl').open())
    if len(new_rows) != 400 * len(VARIANT_SPECS):
        raise ValueError(f'Expected {400 * len(VARIANT_SPECS)} new measurements, got {len(new_rows)}')

    all_rows = orig_rows + ret_k2_rows + new_rows
    all_methods = (
        ['ar', *METHODS]
        + [f'{m}_c1_k2' for m in METHODS]
        + [f'{m}_c12_k2' for m in METHODS]
        + [f'{m}_c123_k2' for m in METHODS]
        + [f'{m}_c12_k{k}' for k in (4, 8, 16) for m in METHODS]
        + [f'{m}_c123_k{k}' for k in (4, 8, 16) for m in METHODS]
    )
    overall = baseline.summarize_records(qs, all_rows, all_methods)
    for vm in all_methods:
        if vm in ('ar', *METHODS):
            continue
        drafter = vm.split('_', 1)[0]
        for metric in ('decode_speedup', 'e2e_speedup', 'per_token_decode_speedup'):
            overall[vm][f'{metric}_vs_native'] = overall[vm][metric] / overall[drafter][metric]

    # Stratify by exact repeat distance against past assistant replies
    tok = baseline.AutoProcessor.from_pretrained(r['matrix']['target'], local_files_only=True).tokenizer if hasattr(baseline, 'AutoProcessor') else None
    if tok is None:
        from transformers import AutoProcessor
        tok = AutoProcessor.from_pretrained(r['matrix']['target'], local_files_only=True).tokenizer
    buckets = defaultdict(list)
    dist_hist = Counter()
    for q in qs:
        req = request_at(q, r['matrix']['max_new_tokens'])
        reply_txt = tok.decode(ar_by_key[(q['task_id'], q['turn'])]['tokens'], skip_special_tokens=True)
        d, bname = repeat_distance_info(req, reply_txt)
        buckets[bname].append(q)
        dist_hist[str(d)] += 1

    stratified = {}
    for bname, sub_qs in sorted(buckets.items()):
        sub_keys = {(q['task_id'], q['turn']) for q in sub_qs}
        sub_rows = [row for row in all_rows if (row['task_id'], row['turn']) in sub_keys]
        # summarize_records expects unique tasks/requests; compute weighted sums directly for arbitrary request subsets
        sub_summary = {}
        ar_w_dec = math.fsum(row['weight'] * row['timings']['decode_seconds'] for row in sub_rows if row['method'] == 'ar')
        ar_w_e2e = math.fsum(
            row['weight'] * (row['timings']['prefill_seconds'] + row['timings']['decode_seconds'])
            for row in sub_rows if row['method'] == 'ar'
        )
        for vm in all_methods:
            vrows = [row for row in sub_rows if row['method'] == vm]
            w_dec = math.fsum(row['weight'] * row['timings']['decode_seconds'] for row in vrows)
            w_e2e = math.fsum(row['weight'] * (row['timings']['prefill_seconds'] + row['timings']['decode_seconds']) for row in vrows)
            w_acc = math.fsum(row['weight'] * row['accepted'] for row in vrows)
            w_cyc = math.fsum(row['weight'] * row['verification_cycles'] for row in vrows)
            sub_summary[vm] = dict(
                requests=len(vrows),
                accepted_length=(w_acc / w_cyc) if (vm != 'ar' and w_cyc) else None,
                decode_speedup=ar_w_dec / w_dec if w_dec else None,
                e2e_speedup=ar_w_e2e / w_e2e if w_e2e else None,
            )
        stratified[bname] = {'requests': len(sub_qs), 'metrics': sub_summary}

    table_payload = dict(
        run_tag=out.name,
        run_type='formal',
        requests=len(qs),
        new_measurements=len(new_rows),
        reused_measurements=len(orig_rows) + len(ret_k2_rows),
        repeat_distance_histogram=dict(dist_hist),
        overall=overall,
        stratified_by_repeat_distance=stratified,
        shards=[str(s) for s in finished],
    )
    write(out / 'results/sokoban-ablation.json', table_payload, exclusive=True)
    lossless_ok = all(overall[vm]['equal_to_ar'] == 400 for vm in all_methods)
    if not lossless_ok:
        raise ValueError('Not all variants achieved 400/400 AR token/stop equality')
    return dict(
        actual_requests=400,
        new_measurements=len(new_rows),
        reused_measurements=len(orig_rows) + len(ret_k2_rows),
        repeat_distance_buckets={k: v['requests'] for k, v in stratified.items()},
        repeat_distance_histogram=dict(dist_hist),
        overall=overall,
        table='results/sokoban-ablation.json',
        shards=[str(s) for s in finished],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    p_prep.add_argument('--max-pairs', type=int, default=3)
    p_prep.add_argument('--reuse-from', nargs='*', default=[])

    for act in ('coordinate', 'execute'):
        p_act = sub.add_parser(act)
        p_act.add_argument('--run-dir', type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == 'prepare':
        raise SystemExit(prepare(args.run_type, args.max_pairs, args.reuse_from))

    out = args.run_dir.resolve()
    r = read(out / 'run.json')
    try:
        details = coordinate(out, r) if args.cmd == 'coordinate' else execute_worker(out, r)
    except BaseException as err:
        traceback.print_exc()
        state_write(out, stage='failed', error=repr(err))
        write(
            out / 'summary.json',
            dict(
                run_type=r['run_type'],
                run_tag=out.name,
                check_passed=False,
                exit_code=1,
                state='failed',
                error=repr(err),
                finished_at=now(),
                logs=r['logs'],
            ),
        )
        raise SystemExit(1)
    state_write(out, stage='completed')
    write(
        out / 'summary.json',
        dict(
            run_type=r['run_type'],
            run_tag=out.name,
            check_passed=True,
            exit_code=0,
            state='completed',
            finished_at=now(),
            logs=r['logs'],
            **details,
        ),
    )
    append_once(
        ROOT / 'outputs/README.md',
        f'- `{out.name}` {r["run_type"]} finished. [Summary]({(out / "summary.json").relative_to(ROOT / "outputs")}).',
    )


if __name__ == '__main__':
    main()
