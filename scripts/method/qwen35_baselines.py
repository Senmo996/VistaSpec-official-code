"""FP32 AR, EAGLE-3 chain and block drafters on the same Qwen3.5-9B target.
GPU 0 holds vision, embeddings, output head and drafters. GPU 1 holds target decoder layers.
"""
import inspect
import json
import time
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from transformers import AutoProcessor, DynamicCache, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
from dflash import DFlashDraftModel

from scripts.method.qwen35_feasibility import DynamicCacheFor, OSWORLD_PIXELS, Runner
from sdbench.backends.eagle3_draft import Layer, RMSNorm, grouped_attention, rotate_half
from sdbench.runtime import prepare_messages


class EagleChain(nn.Module):
    """One-layer mini-specforge checkpoint, 1-D partial RoPE and a greedy draft chain."""
    def __init__(self, path):
        super().__init__()
        c = json.loads((path / 'config.json').read_text())
        h = c['hidden_size']
        self.fc = nn.Linear(h * 3, h, bias=False)
        self.midlayer = Layer(c)
        self.norm = RMSNorm(h, c['rms_norm_eps'])
        self.lm_head = nn.Linear(h, c['draft_vocab_size'], bias=False)
        self.register_buffer('d2t', torch.empty(c['draft_vocab_size'], dtype=torch.long))
        self.register_buffer('t2d', torch.empty(c['vocab_size'], dtype=torch.bool))
        self.target_layer_ids = c['eagle_config']['eagle_aux_hidden_state_layer_ids']
        rope = c['rope_parameters']
        self.rot_dim = int(c['head_dim'] * rope['partial_rotary_factor'])
        self.register_buffer('freq', rope['rope_theta'] ** (-torch.arange(0, self.rot_dim, 2) / self.rot_dim),
                             persistent=False)
        self.load_state_dict(load_file(str(path / 'model.safetensors')), strict=True)

    def step(self, embed, hidden, cache, start):
        m, a = self.midlayer, self.midlayer.self_attn
        x = torch.cat([m.input_layernorm(embed), m.hidden_norm(hidden)], -1)
        n = x.shape[1]
        p = torch.arange(start, start + n, device=x.device)[:, None] * self.freq
        phase = torch.cat([p, p], -1)
        def project(linear, heads):
            y = linear(x).reshape(1, n, heads, a.head_dim).transpose(1, 2)
            r, rest = y.split([self.rot_dim, a.head_dim - self.rot_dim], dim=-1)
            return torch.cat([r * phase.cos() + rotate_half(r) * phase.sin(), rest], -1)
        q, k = project(a.q_proj, a.heads), project(a.k_proj, a.kv_heads)
        v = a.v_proj(x).reshape(1, n, a.kv_heads, a.head_dim).transpose(1, 2)
        end = start + n
        cache[0, :, :, start:end] = k
        cache[1, :, :, start:end] = v
        bias = x.new_zeros((n, end))
        if n > 1:
            bias[:, start:] = x.new_full((n, n), torch.finfo(x.dtype).min).triu(1)
        y = grouped_attention(q, cache[0, :, :, :end], cache[1, :, :, :end], bias, a.head_dim ** -0.5)
        h = hidden + a.o_proj(y.transpose(1, 2).reshape(1, n, -1))
        return h + m.mlp(m.post_attention_layernorm(h))

    def propose(self, features, shifted_tokens, embed, cache, start, count):
        pos = start - features.shape[1]
        for f, t in zip(features.split(256, dim=1), shifted_tokens.split(256, dim=1)):
            hidden = self.step(embed(t), self.fc(f), cache, pos)[:, -1:]
            pos += t.shape[1]
        tokens = []
        for i in range(count):
            ix = self.lm_head(self.norm(hidden)).argmax(-1)
            token = ix + self.d2t[ix]
            tokens.append(token)
            if i + 1 < count:
                hidden = self.step(embed(token), hidden, cache, start + i)
        return torch.cat(tokens, dim=1)


def sync():
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


class Baselines:
    def __init__(self, matrix, methods):
        if torch.cuda.device_count() != 2:
            raise ValueError('Qwen3.5 FP32 expects an exclusive GPU pair')
        for key in ('dtype', 'vision_dtype', 'draft_dtype'):
            if matrix[key] != 'float32':
                raise ValueError('FP32 required for ' + key)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Optional FLA kernels may internally cast operands to BF16 or use TF32.
        # Bind the reference PyTorch functions shipped with the pinned transformers release.
        for name in ('torch_chunk_gated_delta_rule', 'torch_recurrent_gated_delta_rule',
                     'causal_conv1d_fn', 'causal_conv1d_update'):
            setattr(modeling, name, inspect.unwrap(getattr(modeling, name)))
        self.matrix = matrix
        self.processor = AutoProcessor.from_pretrained(matrix['target'], local_files_only=True)
        self.target = Qwen3_5ForConditionalGeneration.from_pretrained(
            matrix['target'], dtype=torch.float32, attn_implementation='sdpa', local_files_only=True).eval()
        self.model = self.target.model
        self.lm = self.model.language_model
        self.lm.to('cuda:1')
        self.embed = self.target.get_input_embeddings().to('cuda:0')
        self.model.visual.to('cuda:0')
        self.head = self.target.lm_head.to('cuda:0')
        self.drafts = {}
        for m in methods:
            if m == 'ar':
                continue
            path = Path(matrix['methods'][m])
            if m == 'eagle3':
                draft = EagleChain(path)
            else:
                draft, info = DFlashDraftModel.from_pretrained(path, dtype=torch.float32, attn_implementation='sdpa',
                                                               local_files_only=True, output_loading_info=True)
                if any(info.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')):
                    raise ValueError(f'{m} checkpoint mismatch: {info}')
            self.drafts[m] = draft.to(device='cuda:0', dtype=torch.float32).eval()
        self.stop = {self.processor.tokenizer.convert_tokens_to_ids(s) for s in ('<|im_end|>', '<|endoftext|>')}
        self.linear = [i for i, kind in enumerate(self.lm.config.layer_types) if kind == 'linear_attention']
        self.active, self.captured = (), {}
        for i in set(i for d in self.drafts.values() for i in d.target_layer_ids):
            self.lm.layers[i].register_forward_hook(self.hook(i))
        for module in [self.target, *self.drafts.values()]:
            if any(t.dtype != torch.float32 for t in list(module.parameters()) + list(module.buffers()) if t.is_floating_point()):
                raise ValueError('unexpected floating point precision after model placement')

    def hook(self, i):
        def record(layer, inputs, out):
            if i in self.active:
                self.captured[i] = out.to(self.head.weight.device)
        return record

    def encode(self, request, bench, history=None):
        messages, provenance = prepare_messages(request['messages'])
        if history is not None:
            history.image_keys = [(p['sha256'], p['width'], p['height']) for p in provenance]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=self.matrix['enable_thinking'])
        images = [b['image'] for m in messages for b in m['content'] if b['type'] == 'image']
        options = {'size': dict(shortest_edge=OSWORLD_PIXELS[0], longest_edge=OSWORLD_PIXELS[1])} if bench == 'osworld' else {}
        return self.processor(text=[prompt], images=images or None, return_tensors='pt', **options).to(self.embed.weight.device)

    def visible_answer(self, tokens):
        tokenizer = self.processor.tokenizer
        if self.matrix['enable_thinking']:
            # The prompt opens <think>. Only the suffix after its closing token is an environment action.
            closing = tokenizer.convert_tokens_to_ids('</think>')
            if closing not in tokens:
                return ''
            tokens = tokens[tokens.index(closing) + 1:]
        return tokenizer.decode(tokens, skip_special_tokens=True)

    def forward(self, cache, embeds, pos):
        self.captured = {}
        out = self.lm(inputs_embeds=embeds.to(self.lm.norm.weight.device), position_ids=pos.to(self.lm.norm.weight.device), past_key_values=cache, use_cache=True)
        features = torch.cat([self.captured[i] for i in self.active], -1) if self.active else None
        self.captured.clear()
        return out.last_hidden_state, features

    def prefill(self, inputs, cache, history=None):
        ids, grid = inputs.input_ids, inputs.get('image_grid_thw')
        emb = self.embed(ids)
        if grid is not None:
            images = inputs.pixel_values.split(grid.prod(-1).tolist())
            def encode_image(px, shape):
                return self.model.get_image_features(px, shape[None], return_dict=True).pooler_output[0]
            feats = (history.image_features(history.image_keys, images, grid, encode_image) if history is not None
                     else [encode_image(px, shape) for px, shape in zip(images, grid)])
            feats = torch.cat(feats)
            mask, _ = self.model.get_placeholder_mask(ids, inputs_embeds=emb, image_features=feats)
            emb = emb.masked_scatter(mask, feats)
            pos, delta = self.model.get_rope_index(ids, mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=grid)
            delta = int(delta.item())
        else:
            pos = torch.arange(ids.shape[1], device=ids.device)[None, None].expand(3, 1, -1)
            delta = 0
        saved = history.restore(cache, ids, pos) if history is not None else []
        start = history.reused if history is not None else 0
        # The next turn re-renders the visible reply. Leave the generation template
        # suffix out of the checkpoint and preserve the cold 512-position block boundaries.
        boundary = (ids.shape[1] - 8) // 512 * 512
        if history is not None and start > 0 and start == boundary:
            history.save(cache, ids[:, :start], pos[..., :start], saved)
        ctx = [f.to(ids.device) for f in saved]
        for offset in range(start, ids.shape[1], 512):
            end = min(offset + 512, ids.shape[1])
            hidden, features = self.forward(cache, emb[:, offset:end], pos[..., offset:end])
            if features is not None:
                ctx.append(features)
                if history is not None and end <= boundary:
                    saved.append(features.cpu())
            if history is not None and end == boundary:
                history.save(cache, ids[:, :end], pos[..., :end], saved)
        last = int(self.head(hidden[:, -1:].to(self.head.weight.device)).argmax(-1))
        return last, torch.cat(ctx, 1) if ctx else None, delta

    @torch.inference_mode()
    def generate(self, method, request, bench, *, history=None, record_cycles=False):
        if history is not None:
            history.begin(request, bench, method)
        inputs = self.encode(request, bench, history)
        ids = inputs.input_ids
        start = ids.shape[1]
        limit = request['generation']['max_new_tokens']
        if start + limit > self.matrix['max_context_tokens']:
            raise ValueError(f'exceeds max_context_tokens: {start} + {limit}')
        cache = DynamicCache(config=self.target.config)
        draft = self.drafts.get(method)
        self.active = tuple(draft.target_layer_ids) if draft else ()
        sync()
        before = time.perf_counter()
        root, ctx, delta = self.prefill(inputs, cache, history)
        if draft:
            cache.activate_past_recording()
        sync()
        middle = time.perf_counter()
        output, nacc, cycles, partial_rejections = [root], 0, 0, 0
        trace = []
        if record_cycles:
            trace.append(dict(cycle_index=0, proposed_token_ids=[], proposal_count=0,
                              accepted_token_ids=[], root_token_id=root, committed_token_ids=[root]))
        shifted = None
        if method == 'eagle3':
            a = draft.midlayer.self_attn
            dcache = self.embed.weight.new_empty((2, 1, a.kv_heads, start + limit + 8, a.head_dim))
            shifted = torch.cat([ids[:, 1:], ids.new_tensor([[root]])], dim=1)
        elif draft:
            dcache = DynamicCacheFor(draft.config)
        while len(output) < limit and root not in self.stop:
            block = ids.new_tensor([[root]])
            if method == 'eagle3':
                extra = draft.propose(ctx, shifted, self.embed, dcache, start, self.matrix['eagle3_draft_tokens'])
                block = torch.cat([block, extra], 1)
            elif draft:
                block = block.expand(1, draft.block_size).clone()
                block[:, 1:] = draft.mask_token_id
                pos = torch.arange(start - ctx.shape[1], start + draft.block_size, device=ids.device)[None]
                hidden = draft(target_hidden=ctx, noise_embedding=self.embed(block), position_ids=pos,
                               past_key_values=dcache, use_cache=True)
                Runner.crop_to(dcache, start)
                block[:, 1:] = draft.compute_logits(hidden[:, 1:], self.head).argmax(-1)
            positions = torch.arange(start + delta, start + delta + block.shape[1], device=ids.device)[None, None].expand(3, 1, -1)
            snapshot = [cache.layers[i].recurrent_states[0].clone() for i in self.linear] if draft else []
            h, ctx = self.forward(cache, self.embed(block), positions)
            post = self.head(h.to(ids.device)).argmax(-1)
            accepted = int((post[:, :-1] == block[:, 1:]).cumprod(1).sum()) if draft else 0
            keep = accepted + 1
            root = int(post[0, accepted])
            new_tokens = block[0, 1:keep].tolist() + [root]
            previous_length = len(output)
            for idx, token in enumerate(new_tokens):
                output.append(token)
                nacc += int(idx < accepted)
                if token in self.stop or len(output) == limit:
                    break
            if record_cycles:
                proposed = block[0, 1:].tolist()
                cycle = dict(cycle_index=len(trace), proposal_kind='block', proposed_token_ids=proposed,
                             proposal_count=len(proposed), accepted_token_ids=proposed[:accepted],
                             committed_token_ids=output[previous_length:])
                if not proposed:
                    cycle['root_token_id'] = root
                elif accepted == len(proposed):
                    cycle['bonus_token_id'] = root
                else:
                    cycle['correction_token_id'] = root
                trace.append(cycle)
            cycles += int(draft is not None)
            partial_rejections += int(keep < block.shape[1])
            if output[-1] in self.stop or len(output) == limit:
                break
            if draft:
                if keep < block.shape[1]:
                    Runner.crop_to(cache, start)
                    for i, state in zip(self.linear, snapshot):
                        cache.layers[i].recurrent_states[0].copy_(state)
                    _, ctx = self.forward(cache, self.embed(block[:, :keep]), positions[:, :, :keep])
                Runner.crop_to(cache, start + keep)
                ctx = ctx[:, :keep]
                if method == 'eagle3':
                    shifted = ids.new_tensor([new_tokens])
            start += keep
        sync()
        end = time.perf_counter()
        row = dict(tokens=output, stop_reason='eos' if output[-1] in self.stop else 'length',
                    timings=dict(prefill_seconds=middle-before, decode_seconds=end-middle),
                    accepted=nacc, verification_cycles=cycles, rejected_cycles=partial_rejections,
                    input_tokens=ids.shape[1])
        if record_cycles:
            row['cycles'] = trace
        if history is not None:
            row.update(reused_prompt_tokens=history.reused, cached_images=history.vision_hits,
                       input_images=len(history.images))
        return row
