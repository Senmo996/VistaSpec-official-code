"""Full ReTurn on the pinned Qwen3.5 single-chain and block drafters."""
from contextlib import contextmanager
import time

import torch
from transformers import DynamicCache
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

from scripts.method.qwen35_baselines import Baselines, DynamicCacheFor, Runner, sync
from sdbench.backends.gemma_return import GemmaHiddenAttentionMass, load_rectifier, signal_vector


class LastQueryMass(GemmaHiddenAttentionMass):
    def __init__(self):
        super().__init__(torch)

        def attend(module, query, key, value, attention_mask, **kwargs):
            if isinstance(module, Qwen3_5Attention) and key.shape[-2] == self.length:
                self._measure(module, query, key)
            return self.original(module, query, key, value, attention_mask, **kwargs)
        self.attend = attend


def keep_rows(ids, turn_start, roles):
    marker_rows = (ids[:-1] == turn_start).nonzero().flatten()
    starts = marker_rows.tolist()
    role_ids = ids.index_select(0, marker_rows + 1).tolist()
    segments = [(roles.get(role, 'other'), i, end)
                for role, i, end in zip(role_ids, starts, starts[1:] + [ids.numel()])]
    user_segments = [k for k, (role, _, _) in enumerate(segments) if role == 'user']
    if not user_segments:
        raise ValueError('Qwen template has no user turn')
    current = user_segments[-1]
    keep = torch.ones_like(ids, dtype=torch.bool)
    for role in ('user', 'assistant'):
        past = [(i, end) for who, i, end in segments[:current] if who == role]
        for i, end in past[:-2]:
            keep[i:end] = False
    return keep


class ReTurn(Baselines):
    def __init__(self, matrix, methods, checkpoints=None):
        super().__init__(matrix, methods)
        tok = self.processor.tokenizer
        self.turn_start = tok.convert_tokens_to_ids('<|im_start|>')
        self.roles = {}
        for role in ('user', 'assistant', 'system'):
            role_id, = tok.encode(role, add_special_tokens=False)
            self.roles[role_id] = role
        self.mass = LastQueryMass()
        self.full_layers = [i for i, kind in enumerate(self.lm.config.layer_types) if kind == 'full_attention']
        self.correctors = {}
        for method, path in (checkpoints or {}).items():
            net, info = load_rectifier(torch, path, self.embed.weight.device)
            if (info['method'] != method or info['target'] != matrix['target'] or
                    info['signal_layers'] != self.full_layers or
                    info['draft_layers'] != list(self.drafts[method].target_layer_ids)):
                raise ValueError(f'Incompatible C3 checkpoint for {method}: {path}')
            if (not all(torch.isfinite(v).all() for v in net.state_dict().values()) or
                    not (net.std > 0).all() or not (net.c.abs().max() + net.up.weight.abs().max() > 0)):
                raise ValueError(f'Invalid learned C3 parameters for {method}')
            self.correctors[method] = net

    def layout(self, ids):
        keep = keep_rows(ids, self.turn_start, self.roles)
        image = ids == self.target.config.image_token_id
        return keep, dict(hidden_image=~keep & image, hidden_text=~keep & ~image)

    @contextmanager
    def measure_mass(self, groups):
        self.mass.arm(groups['hidden_image'].numel(), groups)
        self.mass.install()
        try:
            yield
        finally:
            self.mass.disarm()
            self.mass.uninstall()

    def signal(self, device):
        signals, layers = self.mass.collect()
        if layers != self.full_layers:
            raise RuntimeError(f'Expected full-attention layers {self.full_layers}, measured {layers}')
        return signal_vector(torch, signals).to(device)[None]

    @torch.inference_mode()
    def run_variant(self, method, request, bench):
        draft = self.drafts[method]
        net = self.correctors[method]
        inputs = self.encode(request, bench)
        ids = inputs.input_ids
        start = ids.shape[1]
        limit = request['generation']['max_new_tokens']
        if start + limit > self.matrix['max_context_tokens'] or limit < 1:
            raise ValueError('Invalid prompt plus generation length')
        self.active = tuple(draft.target_layer_ids)
        cache = DynamicCache(config=self.target.config)
        sync()
        before = time.perf_counter()
        keep, groups = self.layout(ids[0])
        rows = keep.nonzero().flatten()
        dropped = start - rows.numel()
        with self.measure_mass(groups):
            root, ctx, delta = self.prefill(inputs, cache)
            s = self.signal(ids.device)
        ctx = ctx.index_select(1, rows)
        cache.activate_past_recording()
        sync()
        middle = time.perf_counter()
        if method == 'eagle3':
            shifted = torch.cat([ids[:, 1:], ids.new_tensor([[root]])], dim=1).index_select(1, rows)
            attn = draft.midlayer.self_attn
            dcache = self.embed.weight.new_empty((2, 1, attn.kv_heads, rows.numel()+limit+8, attn.head_dim))
        else:
            dcache = DynamicCacheFor(draft.config)
        out, accepted_total, cycles, rejects, corrected_rows = [root], 0, 0, 0, 0

        def rectify(module, args, h):
            nonlocal corrected_rows
            if cycles:
                corrected_rows += h.shape[1]
                return h - net(h, s)
            return h

        projection = draft.fc if method == 'eagle3' else draft.hidden_norm
        hook = projection.register_forward_hook(rectify)
        try:
            while len(out) < limit and root not in self.stop:
                compact = start - dropped
                block = ids.new_tensor([[root]])
                if method == 'eagle3':
                    extra = draft.propose(ctx, shifted, self.embed, dcache, compact, self.matrix['eagle3_draft_tokens'])
                    block = torch.cat([block, extra], 1)
                else:
                    block = block.expand(1, draft.block_size).clone()
                    block[:, 1:] = draft.mask_token_id
                    pos = torch.arange(compact-ctx.shape[1], compact+draft.block_size, device=ids.device)[None]
                    hidden = draft(target_hidden=ctx, noise_embedding=self.embed(block), position_ids=pos,
                                   past_key_values=dcache, use_cache=True)
                    Runner.crop_to(dcache, compact)
                    block[:, 1:] = draft.compute_logits(hidden[:, 1:], self.head).argmax(-1)
                pos = torch.arange(start+delta, start+delta+block.shape[1], device=ids.device)[None,None].expand(3,1,-1)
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
                Runner.crop_to(cache, start+committed)
                ctx = ctx[:, :committed]
                if method == 'eagle3':
                    shifted = ids.new_tensor([new])
                start += committed
        finally:
            hook.remove()
        sync()
        end = time.perf_counter()
        return dict(tokens=out, stop_reason='eos' if out[-1] in self.stop else 'length',
                    timings=dict(prefill_seconds=middle-before, decode_seconds=end-middle), accepted=accepted_total,
                    verification_cycles=cycles, rejected_cycles=rejects, input_tokens=ids.shape[1],
                    dropped_prompt_rows=dropped, corrected_generated_rows=corrected_rows)
