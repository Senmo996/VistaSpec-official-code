"""Official HiViS drafter + a verified Qwen target and the MMSpec ViSkip policy.

FP32 target and draft prefill are chunked without truncating attention history.
The target uses the already verified Transformers-4.51-compatible MMSpec decoder;
its weights, mRoPE and attention semantics are unchanged. Only the last prefill
position is projected through the vocabulary head. This is a project adaptation,
not an upstream-provided HiViS+ViSkip entrypoint.
"""
from contextlib import nullcontext
import importlib
from pathlib import Path
import sys

from .msd import MsdBackend
from .qwen import QwenBackend, load_target_strict


def encode_independent_images(visual, pixels, grid_thw):
    """Bound eager vision attention by one image, preserving every image in order.

    Qwen vision attention has no cross-image edges. The upstream eager path
    nevertheless materializes a square matrix over all concatenated patches.
    Single-image calls are unchanged, including the static ScienceQA control.
    """
    if len(grid_thw) == 1:
        return visual(pixels, grid_thw=grid_thw)
    import torch
    lengths = grid_thw.prod(dim=-1).tolist()
    if not lengths or sum(lengths) != pixels.shape[0]:
        raise ValueError('Image grid and flattened pixel patches disagree')
    features, offset = [], 0
    for index, length in enumerate(lengths):
        features.append(visual(pixels[offset:offset + length], grid_thw=grid_thw[index:index + 1]))
        offset += length
    return torch.cat(features, dim=0)


def chunk_draft_prefill(draft, chunk_size):
    """Split only causal draft prefill; retain full KV and original position IDs."""
    original = draft.forward

    def forward(hidden_states, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None,
                forward_num=0, output_attentions=None, output_hidden_states=None,
                return_dict=None):
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                      past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
                      forward_num=forward_num, output_attentions=output_attentions,
                      output_hidden_states=output_hidden_states, return_dict=return_dict)
        if hidden_states.shape[1] <= chunk_size:
            return original(hidden_states, **kwargs)
        if not use_cache or forward_num != 0 or getattr(draft, 'tree_mask', None) is not None:
            raise ValueError('Chunked HiViS calls must be causal prefill with caching')
        if output_attentions or output_hidden_states:
            raise ValueError('Detailed draft prefill exports are unsupported')
        cache, pieces = past_key_values, []
        prefix = 0 if cache is None else cache[0][0].shape[2]
        # Generate once, before chunking, to preserve upstream offset semantics.
        if position_ids is None:
            import torch
            position_ids = (torch.arange(prefix, prefix + hidden_states.shape[1],
                                         device=hidden_states.device) + draft.add)[None]
        for begin in range(0, hidden_states.shape[1], chunk_size):
            end = min(begin + chunk_size, hidden_states.shape[1])
            out, cache = original(hidden_states[:, begin:end],
                input_ids=None if input_ids is None else input_ids[:, begin:end],
                inputs_embeds=None if inputs_embeds is None else inputs_embeds[:, begin:end],
                position_ids=position_ids[:, begin:end], past_key_values=cache, use_cache=True,
                attention_mask=None if attention_mask is None else attention_mask[:, :prefix + end],
                forward_num=0)
            pieces.append(out)
        import torch
        return torch.cat(pieces, dim=1), cache

    draft.forward = forward


def window_draft_attention(draft, sink, recent):
    """Let the drafter attend only to its first `sink` and last `recent` cached positions.

    Masking (not cropping) keeps position ids and cache bookkeeping unchanged. The
    HiViS drafter has a single decoder layer, so its cached keys/values depend only
    on its inputs and are unaffected; only the drafter's view of the context
    shrinks. The target model is untouched, so verified outputs stay lossless.
    """
    if len(draft.layers) != 1:
        raise ValueError('Draft attention window assumes a single-layer drafter')
    original = draft._prepare_decoder_attention_mask

    def windowed(attention_mask, input_shape, inputs_embeds, past_key_values_length):
        mask = original(attention_mask, input_shape, inputs_embeds, past_key_values_length)
        hi = mask.shape[-1] - recent
        if hi > sink:
            mask = mask.clone()
            mask[..., sink:hi] = draft_min_value(mask)
        return mask

    draft._prepare_decoder_attention_mask = windowed
    draft.attention_window = dict(sink=sink, recent=recent)


IM_START, ROLE_TOKENS = 151644, {8948: 'system', 872: 'user', 77091: 'assistant'}


def turn_segments(ids):
    """Split Qwen chat-template ids into (role, start, end) segments, each starting at <|im_start|>."""
    starts = [i for i, t in enumerate(ids) if t == IM_START]
    segments = [('prefix', 0, starts[0])] if starts and starts[0] > 0 else []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(ids)
        segments.append((ROLE_TOKENS.get(ids[s + 1], 'other') if s + 1 < len(ids) else 'other', s, end))
    return segments


def turn_keep_mask(ids, observations=None, replies=None):
    """Which drafter prompt positions stay visible under a turn-aware context policy.

    Always visible: system/other segments, the current user turn and everything after it (the
    generation prompt). Past user turns (observations) and past assistant turns (replies) keep only
    their most recent `observations` / `replies` instances; None keeps all, 0 keeps none.
    """
    segments = turn_segments(ids)
    users = [i for i, (role, _, _) in enumerate(segments) if role == 'user']
    if not users:
        raise ValueError('Turn-aware draft context needs a user turn')
    current = users[-1]
    past = {'user': users[:-1], 'assistant': [i for i, (r, _, _) in enumerate(segments) if r == 'assistant' and i < current]}
    keep_index = {i for i, (r, _, _) in enumerate(segments) if r not in ('user', 'assistant')}
    keep_index |= set(range(current, len(segments)))
    for role, limit in (('user', observations), ('assistant', replies)):
        if limit is None:
            keep_index |= set(past[role])
        elif limit > 0:
            keep_index |= set(past[role][-limit:])
    keep = [False] * len(ids)
    for i in keep_index:
        _, s, e = segments[i]
        keep[s:e] = [True] * (e - s)
    return keep


def turn_draft_attention(draft):
    """Mask drafter prompt positions that the per-request turn policy drops (see turn_keep_mask).

    As with the positional window, cached keys/values are unchanged and only the single-layer
    drafter's view shrinks; the target model is untouched, so verified outputs stay lossless.
    """
    if len(draft.layers) != 1:
        raise ValueError('Turn-aware draft context assumes a single-layer drafter')
    original = draft._prepare_decoder_attention_mask

    def masked(attention_mask, input_shape, inputs_embeds, past_key_values_length):
        mask = original(attention_mask, input_shape, inputs_embeds, past_key_values_length)
        keep = getattr(draft, 'turn_keep', None)
        if keep is not None:
            # Additive bias built once per request: no host-device sync in the drafting loop.
            bias = getattr(draft, 'turn_bias', None)
            if bias is None or bias.dtype != mask.dtype or bias.device != mask.device:
                bias = (~keep).to(mask.dtype) * draft_min_value(mask)
                draft.turn_bias = bias
            n = min(bias.numel(), mask.shape[-1])
            mask = mask.clone()
            mask[..., :n] = (mask[..., :n] + bias[:n]).clamp_min(draft_min_value(mask))
        return mask

    draft._prepare_decoder_attention_mask = masked
    draft.turn_keep = None
    draft.turn_bias = None


def draft_min_value(mask):
    import torch
    return torch.finfo(mask.dtype).min


class HivisBackend(MsdBackend):
    def __init__(self, config):
        self.config = dict(config)
        if config['backend'] != 'qwen-hivis-long' or config['method'] not in {'ar', 'hivis', 'hivis_vskip'}:
            raise ValueError('Unsupported HiViS backend/method')
        for key, value in dict(dtype='float32', attention='eager', max_context_tokens=65535,
                max_pixels=262144, min_pixels=3136, visual_attn_threshold=0.35,
                visual_probe_interval=1, prefill_chunk_size=512, target_split_layer=8,
                cross_turn_cache=False, draft_attention_window=None, draft_turn_policy=None).items():
            self.config.setdefault(key, value)
        if type(self.config['cross_turn_cache']) is not bool:
            raise ValueError('cross_turn_cache must be boolean')
        window = self.config['draft_attention_window']
        if window is not None and (not isinstance(window, dict) or set(window) != {'sink', 'recent'}
                                   or any(type(window[k]) is not int for k in window)
                                   or window['sink'] < 0 or window['recent'] < 1):
            raise ValueError('draft_attention_window must be null or {sink: int>=0, recent: int>=1}')
        policy = self.config['draft_turn_policy']
        if policy is not None:
            if (not isinstance(policy, dict) or set(policy) != {'observations', 'replies'}
                    or any(v is not None and (type(v) is not int or v < 0) for v in policy.values())):
                raise ValueError('draft_turn_policy must be null or {observations: int>=0|null, replies: int>=0|null}')
            if window is not None or self.config['cross_turn_cache']:
                raise ValueError('draft_turn_policy excludes draft_attention_window and cross_turn_cache')
        if self.config['dtype'] != 'float32' or self.config['attention'] != 'eager':
            raise ValueError('HiViS experiment requires FP32 eager target attention')
        if not 1 <= self.config['max_context_tokens'] <= 65535:
            raise ValueError('Authorized HiViS total context is at most 65535')
        if type(self.config['prefill_chunk_size']) is not int or not 1 <= self.config['prefill_chunk_size'] <= 4096:
            raise ValueError('Invalid causal prefill chunk size')
        if not 0 <= self.config['visual_attn_threshold'] <= 1 or type(self.config['visual_probe_interval']) is not int or self.config['visual_probe_interval'] < 1:
            raise ValueError('Invalid ViSkip gate')
        self.total_token, self.depth, self.top_k = (config.get(k, v) for k, v in
                                                   [('total_token', 59), ('depth', 5), ('top_k', 10)])
        if any(type(x) is not int for x in (self.total_token, self.depth, self.top_k)) or self.total_token < 2 or self.depth < 0 or self.top_k < 1 or self.total_token - 1 > self.top_k + self.depth * self.top_k ** 2:
            raise ValueError('Invalid HiViS tree configuration')
        import torch
        import transformers
        from transformers import AutoProcessor, GenerationConfig
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device, self.family = torch.device(config.get('device', 'cuda:0')), 'hivis'
        if self.device != torch.device('cuda:0'):
            raise ValueError('HiViS uses explicit cuda:0 primary')
        target_path = str(Path(config['target_path']).resolve())
        self.processor = AutoProcessor.from_pretrained(target_path, local_files_only=True, use_fast=False,
            min_pixels=self.config['min_pixels'], max_pixels=self.config['max_pixels'])
        self.generation_config = GenerationConfig.from_pretrained(target_path, local_files_only=True)
        root = Path(__file__).resolve().parents[2]
        sys.path[:0] = [str(root / 'third_party/MMSpec'), str(root / 'third_party/HiViS')]
        from method.eagle.modeling_qwen2_5_vl_kv import Qwen2_5_VLForConditionalGeneration as Target
        from method.msd_vskip.ea_model import EaModel as Wrapper
        self.target = load_target_strict(Target, target_path, torch_dtype=torch.float32,
            device_map={'': 'cpu' if self.config['target_split_layer'] is not None else str(self.device)},
            attn_implementation='eager', local_files_only=True).eval()
        self.placement = None
        self._place_target()
        self.target_decoder, self.rope_owner, self.head = self.target.model, self.target, self.target.lm_head
        self.utils = importlib.import_module('hivis.model.utils_hivis')
        self.KVCache = importlib.import_module('method.msd.kv_cache').KVCache
        self.draft = None
        if config['method'] != 'ar':
            from hivis.model.cnets_hivis import Model as Draft
            from hivis.model.configs import EConfig
            from safetensors.torch import load_file
            path = Path(config['draft_path']).resolve()
            draft_config = EConfig.from_pretrained(str(path), local_files_only=True)
            if draft_config.max_position_embeddings < self.config['max_context_tokens']:
                raise ValueError('Requested context exceeds declared draft positions')
            state = load_file(str(path / 'model.safetensors'), device='cpu')
            self.draft = Draft(draft_config, bias=True, total_tokens=self.total_token,
                               depth=self.depth, top_k=self.top_k,
                               residual_count=state['residual'].shape[0]).eval()
            self.draft.load_state_dict(state, strict=True)
            del state
            self.draft.to(device=self.device, dtype=torch.float32)
            self.draft.init_tree()
            chunk_draft_prefill(self.draft, self.config['prefill_chunk_size'])
            if self.config['draft_attention_window'] is not None:
                window_draft_attention(self.draft, **self.config['draft_attention_window'])
            if self.config['draft_turn_policy'] is not None:
                turn_draft_attention(self.draft)
            # Initial prompt rows use target embeddings; incremental rows use
            # draft embeddings. Only identical embeddings permit crossing that
            # boundary when a generated suffix becomes next turn's prompt.
            self._draft_embeddings_match = torch.equal(
                self.draft.embed_tokens.weight, self.target.model.embed_tokens.weight)
        self.model = Wrapper.__new__(Wrapper)
        torch.nn.Module.__init__(self.model)
        self.model.base_model, self.model.ea_layer = self.target, self.draft
        self.model.config, self.model._lm_head = self.target.config, self.head
        self.model._is_qwen2vl, self.model._is_hf_llava = True, False
        self.model.eval()
        if self.placement is not None:
            self.placement.bind_forward(self.model)
        self._install_last_attention_probe()
        self.versions = {'torch': torch.__version__, 'transformers': transformers.__version__}

    def _install_last_attention_probe(self):
        # ViSkip uses only the last layer. Avoid retaining 28 full tree-attention
        # tensors at long context; this does not change the eager computation.
        self._probe_last, self._last_attention = False, None
        def before(module, args, kwargs):
            if self._probe_last:
                kwargs['output_attentions'] = True
            return args, kwargs
        def after(module, args, result):
            if self._probe_last:
                self._last_attention = result[1]
        layer = self.target_decoder.layers[-1].self_attn
        self._probe_handles = [layer.register_forward_pre_hook(before, with_kwargs=True),
                               layer.register_forward_hook(after)]

    def _prefill_custom(self, inputs, generation):
        torch, ids = self.torch, inputs['input_ids']
        self.target_decoder.tree_mask = None
        self.target_decoder.tree_mode = None
        if self.draft is not None:
            self.draft.reset_kv()
            self.draft.reset()
        self.target.rope_deltas = None
        enabled = self.config.get('cross_turn_cache', False)
        session = self.round_cache.current if enabled else None
        old = session.get('target') if enabled else None
        embeds = self.target.model.embed_tokens(ids)
        if inputs.get('pixel_values') is not None:
            pixels = inputs['pixel_values'].to(self.target.visual.dtype)
            grid = inputs['image_grid_thw']
            if enabled:
                pieces, offset = [], 0
                for i, size in enumerate(grid.prod(dim=-1).tolist()):
                    part = pixels[offset:offset+size]
                    pieces.append(self.round_cache.image(self._round_image_keys[i],
                        lambda part=part, i=i: self.target.visual(part, grid_thw=grid[i:i+1])))
                    offset += size
                features = torch.cat(pieces, dim=0)
            else:
                features = encode_independent_images(self.target.visual, pixels, grid)
            mask = ids == self.target.config.image_token_id
            if int(mask.sum()) != features.shape[0]:
                raise ValueError('Expanded visual tokens and image features disagree')
            embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), features.to(embeds))
        positions, delta = self.target.get_rope_index(ids, image_grid_thw=inputs.get('image_grid_thw'),
                                                     attention_mask=inputs.get('attention_mask'))
        self.target.rope_deltas = delta
        reuse = 0
        if enabled:
            from .round_cache import image_spans, safe_prefix
            identity = dict(ids=ids[0].tolist(), positions=positions[:, 0].T.tolist(),
                spans=image_spans(ids[0].tolist(), self.target.config.image_token_id, self._round_image_keys))
            reuse = safe_prefix(old, **identity)
            if old is not None:
                self.cache, self.cache_storage, self.cache_lengths = old['cache'], old['storage'], old['lengths']
                self.cache_lengths.fill_(reuse)
            else:
                # A fixed authorized capacity avoids overlapping old/new full KV
                # buffers as a trajectory grows. At most two conditions live.
                self._allocate_cache(self.config['max_context_tokens'] + self.total_token)
            self.round_cache.stats.update(target_reused_tokens=reuse, target_prefill_tokens=ids.shape[1]-reuse,
                target_reused_generated_tokens=max(0, reuse-old['prompt_length']) if old else 0)
            self._round_hidden_pieces = []
        else:
            self._allocate_cache(ids.shape[1] + generation['max_new_tokens'] + self.total_token)
        hidden = torch.empty_like(embeds) if self.config['method'] != 'ar' else None
        if hidden is not None and reuse:
            hidden[:, :reuse].copy_(old['hidden'][:, :reuse])
        chunk = self.config['prefill_chunk_size']
        for begin in range(reuse, ids.shape[1], chunk):
            end = min(begin + chunk, ids.shape[1])
            scope = self.placement.forward_scope() if self.placement is not None else nullcontext()
            with scope:
                result = self.target_decoder(inputs_embeds=embeds[:, begin:end], past_key_values=self.cache,
                    position_ids=positions[..., begin:end],
                    attention_mask=inputs['attention_mask'][:, :end],
                    output_attentions=False, output_hidden_states=False, return_dict=True)
            last_hidden = result.last_hidden_state
            if hidden is not None:
                hidden[:, begin:end].copy_(last_hidden)
        logits = self.head(last_hidden[:, -1:])
        root = self._suppress(logits[:, -1].clone(), generation).argmax(-1, keepdim=True)
        if enabled:
            session['target'] = dict(**identity, cache=self.cache, storage=self.cache_storage,
                                     lengths=self.cache_lengths, hidden=hidden, prompt_length=ids.shape[1])
        return {'input_ids': ids.clone(), 'draft_input_ids': ids.clone(), 'root': root,
                'hidden': hidden, 'embeds': embeds, 'rope_delta': delta}

    def _draft_tree(self, state, first):
        # HiViS maintains a pruned draft prefix independently from target KV.
        if first and self.draft is not None and self.config['draft_turn_policy'] is not None:
            ids = state['input_ids']
            draft_ids = self.utils.prune_image_tokens(ids, state['embeds'], state['hidden'],
                text_position_ids=self.torch.arange(ids.shape[1], device=ids.device)[None], image_token_id=151655)[0]
            keep = turn_keep_mask(draft_ids[0].tolist(), **self.config['draft_turn_policy'])
            self.draft.turn_keep = self.torch.tensor(keep, dtype=self.torch.bool, device=self.device)
            self.draft.turn_bias = None
            state['draft_turn_visible'] = dict(prompt=len(keep), visible=sum(keep))
        if not first:
            target_length = state['input_ids'].shape[1]
            newly_committed = target_length - state['draft_synced_target_length']
            if newly_committed:
                state['draft_input_ids'] = self.torch.cat((state['draft_input_ids'],
                    state['input_ids'][:, -newly_committed:]), dim=1)
        if first and self.config.get('cross_turn_cache', False):
            tree = self._cached_first_draft(state)
        else:
            tree = QwenBackend._draft_tree(self, state, first)
        state['draft_synced_target_length'] = state['input_ids'].shape[1]
        if self.config.get('cross_turn_cache', False):
            prompt_length = self.round_cache.current['target']['prompt_length']
            positions = state['draft_prefix_positions'] + list(range(prompt_length, state['input_ids'].shape[1]))
            shifted = self.torch.cat((state['draft_input_ids'][:, 1:], state['root']), dim=1)[0].tolist()
            prefix_rows = len(state['draft_prefix_positions']) - 1
            sources = ['shared' if getattr(self, '_draft_embeddings_match', False) else
                       ('target' if i < prefix_rows else 'draft') for i in range(len(shifted))]
            keys = list(zip(positions, shifted, sources))
            if len(keys) != self.draft.stable_kv[0][0].shape[2]:
                raise ValueError('Draft cache identity length differs from committed KV')
            self.round_cache.current['draft'] = dict(keys=keys, kv=self.draft.stable_kv)
            self.round_cache.stats['draft_cached_tokens'] = len(keys)
        return tree

    def _cached_first_draft(self, state):
        """Reuse only exact pruned-prefix rows, including their RoPE positions."""
        from .round_cache import common_prefix
        torch, session = self.torch, self.round_cache.current
        ids = state['input_ids']
        draft_ids, embeds, hidden, positions = self.utils.prune_image_tokens(
            ids, state['embeds'], state['hidden'],
            text_position_ids=torch.arange(ids.shape[1], device=ids.device)[None], image_token_id=151655)
        state['draft_input_ids'] = draft_ids
        state['draft_prefix_positions'] = positions[0].tolist()
        shifted = torch.cat((draft_ids[:, 1:], state['root']), dim=1)[0].tolist()
        sources = ['shared' if getattr(self, '_draft_embeddings_match', False) else
                   ('target' if i < len(shifted)-1 else 'draft') for i in range(len(shifted))]
        keys = list(zip(state['draft_prefix_positions'], shifted, sources))
        old = session.get('draft')
        reuse = common_prefix(old['keys'], keys) if old else 0
        target_reuse = self.round_cache.stats['target_reused_tokens']
        reuse = min(reuse, sum(p < target_reuse for p in positions[0].tolist()), len(keys)-1)
        self.round_cache.stats.update(draft_reused_tokens=reuse,
            draft_input_tokens=len(keys), draft_prefill_tokens=len(keys)-reuse)
        original = self.draft.forward
        done = False
        def forward(states, *args, **kwargs):
            nonlocal done
            if done:
                return original(states, *args, **kwargs)
            done = True
            if reuse:
                states = states[:, reuse:]
                for key in ('input_ids', 'inputs_embeds', 'position_ids'):
                    if kwargs.get(key) is not None:
                        kwargs[key] = kwargs[key][:, reuse:]
                kwargs['past_key_values'] = tuple(tuple(t[:, :, :reuse] for t in layer) for layer in old['kv'])
            result = original(states, *args, **kwargs)
            session['draft'] = {'keys': keys, 'kv': result[1]}
            return result
        self.draft.forward = forward
        try:
            return self.draft.topK_genrate(hidden, torch.cat((draft_ids, state['root']), dim=1), self.head, None,
                input_embeds=torch.cat((embeds, self.draft.embed_tokens(state['root'])), dim=1),
                position_ids=positions)
        finally:
            self.draft.forward = original

    def _retain_committed_hidden(self, hidden):
        if self.config.get('cross_turn_cache', False):
            self._round_hidden_pieces.append(hidden)

    def _finish_round_cache(self, output, state):
        """Snapshot only processed committed tokens; exclude speculative branches."""
        if not self.config.get('cross_turn_cache', False):
            return
        target = self.round_cache.current['target']
        processed = int(self.cache_lengths[0]) - target['prompt_length']
        if not 0 <= processed <= len(output):
            raise ValueError('Committed target cache length is inconsistent')
        start = target['prompt_length']
        delta = int(state['rope_delta'].reshape(-1)[0])
        target['ids'].extend(output[:processed])
        target['positions'].extend([[i+delta]*3 for i in range(start, start+processed)])
        if target['hidden'] is not None and processed:
            suffix = self.torch.cat(self._round_hidden_pieces, dim=1)
            if suffix.shape[1] != processed:
                raise ValueError('Committed hidden rows differ from retained target KV')
            target['hidden'] = self.torch.cat((target['hidden'], suffix), dim=1)
        self._round_hidden_pieces = []
        self.round_cache.stats['target_cached_tokens'] = len(target['ids'])

    def _verify_msd(self, state, tree, generation, probe):
        self._probe_last, self._last_attention = probe, None
        try:
            best, accepted, token, hidden, result = super()._verify_msd(state, tree, generation, False)
            result.attentions = (self._last_attention,) if probe else None
            return best, accepted, token, hidden, result
        finally:
            self._probe_last = False
            self._last_attention = None

    def _run_speculative(self, inputs, generation):
        # Reuse the audited MMSpec switching/order/cache-commit loop. The draft
        # implementation and the independent pruned prefix above are HiViS.
        method = self.config['method']
        self.config['method'] = 'msd_vskip' if method == 'hivis_vskip' else 'msd'
        try:
            return super()._run_speculative(inputs, generation)
        finally:
            self.config['method'] = method

    def _generate(self, request, start):
        devices = [self.device] + ([self.placement.secondary] if self.placement is not None else [])
        for d in devices:
            self.torch.cuda.reset_peak_memory_stats(d)
        response, cycles = QwenBackend._generate(self, request, start)
        response['metadata']['execution'].update(
            implementation='official HiViS draft + verified MMSpec Qwen target + project chunked prefill and ViSkip adapter',
            prefill_chunk_size=self.config['prefill_chunk_size'], max_context_tokens=self.config['max_context_tokens'],
            prefill_logits='last position only; full target features retained for draft',
            target_attention='FP32 eager', draft_attention='upstream FP32 PyTorch SDPA',
            vision_prefill='one image per eager FP32 encoder call; all images retained in original order; single-image path unchanged',
            placement=self.placement.metadata if self.placement else {'kind': 'single_cuda_device'},
            device_memory={str(d): {'peak_allocated_bytes': self.torch.cuda.max_memory_allocated(d),
                                   'peak_reserved_bytes': self.torch.cuda.max_memory_reserved(d)} for d in devices},
            viskip={'enabled': self.config['method'] == 'hivis_vskip',
                    'visual_attn_threshold': self.config['visual_attn_threshold'],
                    'visual_probe_interval': self.config['visual_probe_interval'],
                    'attention_capture': 'last target layer only, all query heads and visual keys',
                    'schedule': 'MMSpec prefetch, optional AR step, replacement draft'},
            stopping='common EOS/token budget; no repetition heuristic')
        return response, cycles
