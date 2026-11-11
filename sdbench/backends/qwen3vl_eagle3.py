"""Qwen3-VL-8B target with an EAGLE-3 drafter in the shared sdbench tree framework.

The decoding loop, tree protocol, acceptance rule, cycle traces and AR baseline are the ones used for
Qwen2.5-VL (QwenBackend): tree size 59, depth 5, top-k 10, greedy verification, FP32. Only the target
forward and the drafter are specific to this model:

- Target: Hugging Face Qwen3-VL weights run by a compact layer loop with a preallocated per-layer KV
  cache (same [2, 1, kv_heads, capacity, head_dim] layout as the other backends, so the shared cache
  compaction applies), additive causal/tree masks, FP32 grouped-query attention (plain matmul for one query, memory-efficient SDPA otherwise), interleaved
  mRoPE, and DeepStack visual injection after the first decoder layers. Images are encoded one at a time.
  The decoder is split over two GPUs at `target_split_layer`; vision, embeddings, final norm, LM head
  and the drafter stay on cuda:0.
- Drafter: EAGLE-3 (eagle3_draft.py) fed with the target's hidden states at `aux_layers` (indices of
  the Hugging Face hidden-state tuple, 0 = embeddings), concatenated per position.

Prompt prefill runs in causal chunks. AR and speculative decoding share this target code, so the
speculative output is checked token by token against AR exactly as for the other backends.
"""
from __future__ import annotations

import json
from pathlib import Path

from .eagle3_draft import attention_mask, grouped_attention
from .qwen import QwenBackend, continuation_positions, load_target_strict

DEFAULTS = dict(dtype='float32', attention='eager', max_context_tokens=65535, max_pixels=262144, min_pixels=3136,
                prefill_chunk_size=512, target_split_layer=14, aux_layers=[2, 18, 33], zero_image_features=False,
                total_token=59, depth=5, top_k=10, draft_turn_policy=None, draft_turn_crop=False, draft_feature_rectifier=None)


class Qwen3VLEagle3Backend(QwenBackend):
    def __init__(self, config):
        self.config = dict(config)
        if config['backend'] != 'qwen3vl-eagle3' or config['method'] not in {'ar', 'eagle3'}:
            raise ValueError('Unsupported Qwen3-VL backend/method')
        for key, value in DEFAULTS.items():
            self.config.setdefault(key, value)
        c = self.config
        # Measurements use FP32 like the Qwen2.5-VL experiments. BF16 is allowed only for AR trajectory
        # generation (closed-loop rollouts that produce the frozen histories), never for speed comparisons.
        if c['attention'] != 'eager' or not (c['dtype'] == 'float32' or (c['dtype'] == 'bfloat16' and c['method'] == 'ar')):
            raise ValueError('Use FP32 eager attention; BF16 only for AR rollouts')
        if not 1 <= c['max_context_tokens'] <= 65535:
            raise ValueError('Authorized total context is at most 65535')
        if type(c['prefill_chunk_size']) is not int or not 1 <= c['prefill_chunk_size'] <= 4096:
            raise ValueError('Invalid prefill chunk size')
        if not isinstance(c['aux_layers'], list) or len(c['aux_layers']) != 3 or c['aux_layers'] != sorted(set(c['aux_layers'])) \
                or type(c['zero_image_features']) is not bool:
            raise ValueError('aux_layers must list three hidden-state indices; zero_image_features is boolean')
        policy, spec = c['draft_turn_policy'], c['draft_feature_rectifier']
        if policy is not None and (not isinstance(policy, dict) or set(policy) != {'observations', 'replies'}
                                   or any(v is not None and (type(v) is not int or v < 0) for v in policy.values())):
            raise ValueError('draft_turn_policy must be null or {observations: int>=0|null, replies: int>=0|null}')
        if type(c['draft_turn_crop']) is not bool or (c['draft_turn_crop'] and policy is None):
            raise ValueError('draft_turn_crop is boolean and needs draft_turn_policy')
        if spec is not None and (set(spec) - {'path', 'scope', 'gain'} or spec.get('scope') not in ('generated', 'all')):
            raise ValueError('Invalid draft_feature_rectifier')
        if (policy is not None or spec is not None) and c['method'] == 'ar':
            raise ValueError('Drafter components need method eagle3')
        self.total_token, self.depth, self.top_k = c['total_token'], c['depth'], c['top_k']
        if any(type(x) is not int for x in (self.total_token, self.depth, self.top_k)) or self.total_token < 2 \
                or self.depth < 1 or self.top_k < 1 or self.total_token - 1 > self.top_k + self.depth * self.top_k ** 2:
            raise ValueError('Invalid tree configuration')
        import torch
        import transformers
        from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device, self.family = torch.device(c.get('device', 'cuda:0')), 'qwen3vl-eagle3'
        if self.device != torch.device('cuda:0'):
            raise ValueError('Qwen3-VL uses cuda:0 as primary device')
        target_path = str(Path(c['target_path']).resolve())
        self.processor = AutoProcessor.from_pretrained(target_path, local_files_only=True, use_fast=False,
                                                       min_pixels=c['min_pixels'], max_pixels=c['max_pixels'])
        self.generation_config = GenerationConfig.from_pretrained(target_path, local_files_only=True)
        ip = self.processor.image_processor
        for key in ('image_mean', 'image_std'):  # transformers 5 stores tuples; response metadata must be JSON
            if isinstance(getattr(ip, key, None), tuple):
                setattr(ip, key, [float(v) for v in getattr(ip, key)])
        split = c['target_split_layer']
        self.dtype = getattr(torch, c['dtype'])
        # Load on CPU (device_map would need accelerate, absent from envs/gemma), then place explicitly.
        self.target = load_target_strict(Qwen3VLForConditionalGeneration, target_path, dtype=self.dtype,
            attn_implementation='eager', local_files_only=True).eval()
        if split is None:
            self.target.to(self.device)
        self.language = self.target_decoder = self.target.model.language_model
        layers = self.language.layers
        if not all(0 <= i <= len(layers) for i in c['aux_layers']):
            raise ValueError('aux_layers out of range')
        self.layer_devices = [self.device] * len(layers)
        self.placement = None
        if split is not None:
            if type(split) is not int or not 0 < split < len(layers) or torch.cuda.device_count() != 2:
                raise ValueError('Two-GPU split needs an interior layer and exactly two visible GPUs')
            secondary = torch.device('cuda:1')
            self.language.layers = torch.nn.ModuleList()
            try:
                self.target.to(self.device)
            finally:
                self.language.layers = layers
            for i, layer in enumerate(layers):
                self.layer_devices[i] = self.device if i < split else secondary
                layer.to(self.layer_devices[i])
            self.placement = dict(kind='contiguous_two_cuda_devices', split_layer=split, decoder_layers=len(layers),
                                  primary='cuda:0', secondary='cuda:1', vision_head_draft_device='cuda:0',
                                  kv_cache='per_layer_device', secondary_device=secondary)
        self.head = self.target.lm_head
        self.draft = None
        if c['method'] != 'ar':
            from safetensors.torch import load_file
            from .eagle3_draft import Eagle3Draft
            path = Path(c['draft_path']).resolve()
            draft_config = json.loads((path / 'config.json').read_text())
            if draft_config.get('target_model_type') != 'qwen3_vl' or draft_config['vocab_size'] != self.head.out_features:
                raise ValueError('Draft checkpoint does not target Qwen3-VL')
            self.draft = Eagle3Draft(draft_config, self.language.embed_tokens, self.total_token, self.depth, self.top_k,
                                     chunk=c['prefill_chunk_size'])
            state = load_file(str(path / 'model.safetensors'), device='cpu')
            self.draft.load_state_dict(state, strict=True)
            del state
            self.draft.to(device=self.device, dtype=torch.float32)
            self.draft.d2t, self.draft.t2d = self.draft.d2t.long(), self.draft.t2d.bool()
        self._rectifier, self._rectify_context = None, None
        if spec is not None:
            saved = torch.load(spec['path'], map_location='cpu')
            state = {k: v.to(self.device, torch.float32) for k, v in saved['state'].items()}
            if state['up.weight'].shape[0] != self.draft.fc.out_features:
                raise ValueError('Rectifier was trained for a different drafter feature size')
            self._rectifier = dict(down=state['down.weight'], up=state['up.weight'], scale=state['scale'], bias=state['bias'],
                                   benchmarks=list(saved['benchmarks']), scope=spec['scope'], gain=float(spec.get('gain', 1.0)))
        self.model = self._call_target  # QwenBackend._run_ar calls self.model(ids, ...)
        self.versions = {'torch': torch.__version__, 'transformers': transformers.__version__}

    # ---- target ---------------------------------------------------------------------------------
    def _synchronize(self):
        super()._synchronize()
        if self.placement is not None:
            self.torch.cuda.synchronize(self.placement['secondary_device'])

    def release_idle_resources(self):
        for name in ('cache', 'cache_storage', 'cache_lengths'):
            if hasattr(self, name):
                delattr(self, name)
        if self.draft is not None:
            self.draft.release()

    def _allocate_cache(self, capacity):
        torch, cfg = self.torch, self.language.config
        self.cache_storage = [torch.empty((2, 1, cfg.num_key_value_heads, capacity, cfg.head_dim), dtype=self.dtype,
                                          device=self.layer_devices[i]) for i in range(len(self.language.layers))]
        self.cache_lengths = torch.zeros(1, dtype=torch.long)
        self.cache = self.cache_storage

    def _to(self, t, device):
        """Cross-GPU copy that completes before either side continues.

        Without this, a source tensor freed right after an asynchronous peer copy was reused while the
        copy was still in flight, and the next long request failed with an unspecified launch failure
        (reproduced only after earlier requests; never with CUDA_LAUNCH_BLOCKING=1)."""
        if t.device == device:
            return t
        out = t.to(device)
        self.torch.cuda.synchronize(t.device)
        self.torch.cuda.synchronize(device)
        return out

    def _attend(self, layer, h, cos, sin, bias, mask, index, start):
        torch = self.torch
        a, n = layer.self_attn, h.shape[1]
        x = layer.input_layernorm(h)
        hd = a.head_dim
        q = a.q_norm(a.q_proj(x).view(1, n, -1, hd)).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(1, n, -1, hd)).transpose(1, 2)
        v = a.v_proj(x).view(1, n, -1, hd).transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * cos + torch.cat((-q[..., hd // 2:], q[..., :hd // 2]), dim=-1) * sin
        k = k * cos + torch.cat((-k[..., hd // 2:], k[..., :hd // 2]), dim=-1) * sin
        block, end = self.cache_storage[index], start + n
        block[0, :, :, start:end] = k
        block[1, :, :, start:end] = v
        out = grouped_attention(q, block[0, :, :, :end], block[1, :, :, :end], bias, a.scaling, mask)
        out = out.transpose(1, 2).reshape(1, n, -1)
        h = h + a.o_proj(out)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def _forward(self, embeds, positions, start, tree_mask=None, visual=None, capture=False):
        """Run the decoder on n new rows at cache[start:start+n]; returns (normed hidden, aux features)."""
        torch = self.torch
        n, end = embeds.shape[1], start + embeds.shape[1]
        minimum = torch.finfo(torch.float32).min
        bias = torch.zeros((n, end), device=self.device)
        if tree_mask is not None:
            bias[:, start:] = torch.where(tree_mask[0, 0].to(self.device) > 0, 0.0, minimum)
        else:
            bias[:, start:] = torch.triu(torch.full((n, n), minimum, device=self.device), diagonal=1)
        cos, sin = self.language.rotary_emb(embeds, positions)
        cfg = self.language.config
        mask = attention_mask(bias, cfg.num_attention_heads // cfg.num_key_value_heads, self.dtype) if n > 1 else None
        local = {self.device: (cos, sin, bias, mask)}
        # Hugging Face hidden-state convention (the drafter was trained on it): index 0 is the input
        # embedding, index i the raw output of decoder layer i-1 before the DeepStack addition.
        aux, h = [], embeds
        wanted = self.config['aux_layers'] if capture else []
        if 0 in wanted:
            aux.append(h)
        for i, layer in enumerate(self.language.layers):
            d = self.layer_devices[i]
            h = self._to(h, d)
            if d not in local:
                local[d] = tuple(None if t is None else self._to(t, d) for t in local[self.device])
            h = self._attend(layer, h, *local[d], i, start)
            if i + 1 in wanted:
                aux.append(self._to(h, self.device))
            if visual is not None and i < len(visual['deepstack']):
                mask, rows = visual['mask'], visual['deepstack'][i]
                if rows.shape[0]:
                    h = h.clone()
                    h[0, self._to(mask, d)] += self._to(rows, d)
        h = self.language.norm(self._to(h, self.device))
        return h, (torch.cat(aux, dim=-1) if capture else None)

    def _call_target(self, ids, past_key_values=None, position_ids=None, output_orig=True):
        start = int(self.cache_lengths[0])
        h, _ = self._forward(self.language.embed_tokens(ids), position_ids, start)
        self.cache_lengths.fill_(start + ids.shape[1])
        return None, self.head(h), None

    def _encode_images(self, inputs):
        """One image per vision call; returns merged features and the DeepStack features per layer."""
        torch, visual = self.torch, self.target.model.visual
        pixels, grid = inputs['pixel_values'].to(self.dtype), inputs['image_grid_thw']
        main, deep, offset = [], None, 0
        for i, size in enumerate(grid.prod(dim=-1).tolist()):
            out = visual(pixels[offset:offset + size], grid_thw=grid[i:i + 1])
            offset += size
            main.append(out.pooler_output)
            deep = [[] for _ in out.deepstack_features] if deep is None else deep
            for j, f in enumerate(out.deepstack_features):
                deep[j].append(f)
        return torch.cat(main, dim=0), [torch.cat(d, dim=0) for d in deep]

    def _prefill_custom(self, inputs, generation):
        torch, ids = self.torch, inputs['input_ids']
        P = ids.shape[1]
        embeds = self.language.embed_tokens(ids)
        mask = ids == self.target.config.image_token_id
        deep = None
        if inputs.get('pixel_values') is not None:
            features, deep = self._encode_images(inputs)
            if int(mask.sum()) != features.shape[0]:
                raise ValueError('Expanded visual tokens and image features disagree')
            embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), features.to(embeds))
        positions, delta = self.target.model.get_rope_index(ids, mm_token_type_ids=inputs['mm_token_type_ids'],
            image_grid_thw=inputs.get('image_grid_thw'), attention_mask=inputs.get('attention_mask'))
        self._allocate_cache(P + generation['max_new_tokens'] + self.total_token)
        capture = self.draft is not None
        hidden = None
        if capture:
            hidden = torch.empty((1, P, 3 * self.language.config.hidden_size), dtype=torch.float32, device=self.device)
        counts = [0] + mask[0].long().cumsum(0).tolist()
        chunk = self.config['prefill_chunk_size']
        for begin in range(0, P, chunk):
            end = min(begin + chunk, P)
            visual = None
            if deep is not None:
                visual = dict(mask=mask[0, begin:end], deepstack=[d[counts[begin]:counts[end]] for d in deep])
            h, aux = self._forward(embeds[:, begin:end], positions[..., begin:end], begin, visual=visual, capture=capture)
            self.cache_lengths.fill_(end)
            if capture:
                hidden[:, begin:end].copy_(aux)
        if capture and self.config['zero_image_features']:
            hidden[mask] = 0.0
        root = self._suppress(self.head(h[:, -1:])[:, -1].clone(), generation).argmax(-1, keepdim=True)
        if capture:
            cap = P + generation['max_new_tokens'] + self.total_token + self.top_k * (self.depth + 1) + 8
            self.draft.begin(cap, positions[:, 0], int(delta.reshape(-1)[0]))
        return {'input_ids': ids.clone(), 'draft_input_ids': ids.clone(), 'root': root, 'hidden': hidden,
                'embeds': embeds, 'rope_delta': delta, 'positions': positions}

    # ---- speculative pieces used by QwenBackend._run_speculative --------------------------------
    def _rectify(self, h, first_row):
        """Visual-history rectifier on the drafter's fc-projected features (same formula as agent_rectifier.py)."""
        import math
        r, (index, images, prompt) = self._rectifier, self._rectify_context
        if r['scope'] == 'generated' and first_row < prompt:
            return h  # prompt rows keep their features; only rows of generated tokens are corrected
        torch = self.torch
        normed = torch.nn.functional.layer_norm(h.float(), (h.shape[-1],))
        delta = (normed @ r['down'].T) @ r['up'].T + math.log1p(images) * r['scale'][index] + r['bias'][index]
        return h - (r['gain'] * delta).to(h.dtype)

    def _draft_tree(self, state, first):
        if first:
            from .hivis import turn_keep_mask
            ids = state['input_ids'][0].tolist()
            rows = None
            if self.config['draft_turn_policy'] is not None:
                keep = turn_keep_mask(ids, **self.config['draft_turn_policy'])
                keep_t = self.torch.tensor(keep, dtype=self.torch.bool, device=self.device)
                if self.config['draft_turn_crop']:
                    rows = self.draft.crop(keep_t)  # hidden prompt rows never enter the drafter cache
                else:
                    self.draft.column_bias = self.torch.where(keep_t, 0.0, self.torch.finfo(self.torch.float32).min)
                state['draft_turn_visible'] = dict(prompt=len(keep), visible=sum(keep),
                                                   context='crop' if self.config['draft_turn_crop'] else 'mask')
            if self._rectifier is not None and self._rectify_context is not None:
                self._rectify_context = self._rectify_context[:2] + (len(ids) - self.draft.dropped,)  # prompt cache slots
                self.draft.feature_transform = self._rectify
            if rows is not None:
                tokens = self.torch.cat((state['input_ids'], state['root']), dim=1)[0, 1:]
                return self.draft.propose(state['hidden'][0][rows], tokens[rows])
        # committed target rows so far = cache slots + cropped prompt rows
        tokens = self.torch.cat((state['input_ids'], state['root']), dim=1)[0, self.draft.length + self.draft.dropped + 1:]
        features = state['hidden'][0]
        if features.shape[0] != tokens.shape[0]:
            raise ValueError('Draft rows and committed target features disagree')
        return self.draft.propose(features, tokens)

    def _verify_tree(self, state, tree, generation):
        from .eagle3_draft import evaluate_greedy
        torch = self.torch
        tokens, retrieve, mask, depth = tree
        L = state['input_ids'].shape[1]
        positions = continuation_positions(depth, L, state['rope_delta'])
        h, aux = self._forward(self.language.embed_tokens(tokens), positions, L, tree_mask=mask, capture=True)
        logits = self._suppress(self.head(h)[0, retrieve].clone(), generation)
        candidates = torch.cat((tokens, tokens.new_full((1, 1), -1)), dim=1)[0, retrieve]
        best, accepted, next_logits = evaluate_greedy(logits, candidates)
        return best, accepted, int(next_logits.argmax()), aux

    def _generate(self, request, start):
        devices = [self.device] + ([self.placement['secondary_device']] if self.placement else [])
        for d in devices:
            self.torch.cuda.reset_peak_memory_stats(d)
        self._rectify_context = None
        if self._rectifier is not None:
            from .agent_draft import benchmark_key, past_image_count
            images = past_image_count(request)
            if images:
                self._rectify_context = (self._rectifier['benchmarks'].index(benchmark_key(request)), images, None)
        response, cycles = QwenBackend._generate(self, request, start)
        execution = response['metadata']['execution']
        execution['draft_turn_policy'] = self.config['draft_turn_policy']
        execution['draft_turn_crop'] = self.config['draft_turn_crop']
        if self._rectifier is not None:
            from .agent_draft import past_image_count
            execution['draft_feature_rectifier'] = dict(self.config['draft_feature_rectifier'],
                past_images=past_image_count(request), applied=self._rectify_context is not None)
        execution.update(
            implementation='Hugging Face Qwen3-VL weights, project layer loop (preallocated KV, additive tree mask, '
                           'FP32 grouped-query attention (plain matmul for one query, memory-efficient SDPA otherwise), DeepStack) + SpecForge-format EAGLE-3 drafter',
            aux_layers=self.config['aux_layers'], zero_image_features=self.config['zero_image_features'],
            prefill_chunk_size=self.config['prefill_chunk_size'], max_context_tokens=self.config['max_context_tokens'],
            vision_prefill='one image per eager FP32 vision call',
            placement={k: v for k, v in self.placement.items() if k != 'secondary_device'} if self.placement
                      else {'kind': 'single_cuda_device'},
            device_memory={str(d): {'peak_allocated_bytes': self.torch.cuda.max_memory_allocated(d),
                                   'peak_reserved_bytes': self.torch.cuda.max_memory_reserved(d)} for d in devices},
            hivis_pruning=None, stopping='common EOS/token budget; no repetition heuristic')
        return response, cycles
