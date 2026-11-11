"""MSD on long agent histories, plus the method's drafter components (turn-aware context, rectifier).

The pinned MSD adapter (msd.py) prefills the target and encodes all images in one call, and drafts its
first tree over the whole prompt in one eager pass; at 15k-20k tokens with dozens of images both exceed
GPU memory. This backend keeps MSD's drafter, tree, verification and ViSkip-free decoding loop unchanged and
only bounds memory, as the HiViS backend does:
- target prefill in causal chunks with one vision call per image (same code path as hivis.py);
- drafter prefill in causal chunks whose boundaries never fall inside an image span, because MSD treats a
  chunk's image rows specially only when the chunk contains the span's <|vision_start|> token.
Drafter positions are row indices derived from the cached length, so chunking keeps them unchanged.

Method components (same semantics as for HiViS):
draft_turn_policy        = {"observations": K, "replies": K}   drafter attends only to recent turns
draft_feature_rectifier  = {"path", "scope", "gain"}          rectifier on the target last-layer features
The rectifier depends only on the target (Qwen2.5-VL), so the one trained for HiViS is reused.
"""
from contextlib import nullcontext
import math

from .agent_draft import benchmark_key, past_image_count
from .hivis import encode_independent_images, turn_draft_attention, turn_keep_mask
from .msd import MsdBackend

VISION_START, IMAGE_PAD, VISION_END = 151652, 151655, 151653


def chunk_bounds(ids, chunk):
    """Causal chunk boundaries of at most about `chunk` rows that never split an image span."""
    spans, start = [], None
    for i, t in enumerate(ids):
        if t == VISION_START:
            start = i
        elif t == VISION_END and start is not None:
            spans.append((start, i))
            start = None
    bounds, begin = [], 0
    while begin < len(ids):
        end = min(begin + chunk, len(ids))
        for s, e in spans:
            if s < end <= e:  # boundary inside [s, e]: end before the span, or after it if the chunk would be empty
                end = s if s > begin else e + 1
                break
        bounds.append((begin, end))
        begin = end
    return bounds


def chunk_msd_prefill(draft, chunk):
    original = draft.forward

    def forward(hidden_states, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                return_dict=None, image_tokens_num=None, std=None):
        kwargs = dict(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                      inputs_embeds=inputs_embeds, use_cache=use_cache, output_attentions=output_attentions,
                      output_hidden_states=output_hidden_states, return_dict=return_dict, image_tokens_num=image_tokens_num)
        if hidden_states.shape[1] <= chunk:
            return original(hidden_states, input_ids, **kwargs)
        if not use_cache or past_key_values is not None or position_ids is not None or attention_mask is not None \
                or getattr(draft, 'tree_mask', None) is not None or output_attentions or output_hidden_states:
            raise ValueError('Chunked MSD calls must be the causal first prefill with caching')
        import torch
        cache, pieces = None, []
        for begin, end in chunk_bounds(input_ids[0].tolist(), chunk):
            out, cache = original(hidden_states[:, begin:end], input_ids[:, begin:end], past_key_values=cache, use_cache=True,
                                  inputs_embeds=None if inputs_embeds is None else inputs_embeds[:, begin:end],
                                  image_tokens_num=image_tokens_num)
            pieces.append(out)
        return torch.cat(pieces, dim=1), cache

    draft.forward = forward


class AgentMsdBackend(MsdBackend):
    def __init__(self, config):
        policy, spec = config.get('draft_turn_policy'), config.get('draft_feature_rectifier')
        base = {k: v for k, v in config.items() if k not in ('draft_turn_policy', 'draft_feature_rectifier', 'prefill_chunk_size')}
        base['backend'] = 'qwen-msd'
        # Agent histories (Crafter about 31k-35k tokens) exceed the drafter's declared 32768 positions. Its mRoPE has
        # no length cap, so the agent experiments allow up to 65535 (as for HiViS); the pinned MSD runs keep 32768.
        context = base.get('max_context_tokens', 4096)
        if not 1 <= context <= 65535:
            raise ValueError('Agent MSD context must be within [1, 65535]')
        base['max_context_tokens'] = min(context, 32768)
        super().__init__(base)
        self.config.update(backend=config['backend'], draft_turn_policy=policy, draft_feature_rectifier=spec,
                           prefill_chunk_size=config.get('prefill_chunk_size', 512), max_context_tokens=context)
        if self.config['method'] == 'msd_vskip':
            raise ValueError('The method experiments use MSD without ViSkip')
        if policy is not None and (not isinstance(policy, dict) or set(policy) != {'observations', 'replies'}
                                   or any(v is not None and (type(v) is not int or v < 0) for v in policy.values())):
            raise ValueError('draft_turn_policy must be null or {observations: int>=0|null, replies: int>=0|null}')
        if (policy is not None or spec is not None) and self.draft is None:
            raise ValueError('Drafter components need method msd')
        self._rectifier, self._context = None, None
        if self.draft is not None:
            chunk_msd_prefill(self.draft, self.config['prefill_chunk_size'])
            if policy is not None:
                turn_draft_attention(self.draft)
            if spec is not None:
                if set(spec) - {'path', 'scope', 'gain'} or spec.get('scope') not in ('generated', 'all'):
                    raise ValueError('Invalid draft_feature_rectifier')
                torch = self.torch
                saved = torch.load(spec['path'], map_location='cpu')
                state = {k: v.to(self.device, torch.float32) for k, v in saved['state'].items()}
                self._rectifier = dict(down=state['down.weight'], up=state['up.weight'], scale=state['scale'], bias=state['bias'],
                                       benchmarks=list(saved['benchmarks']), scope=spec['scope'], gain=float(spec.get('gain', 1.0)))
                self._wrap_rectifier()

    def _wrap_rectifier(self):
        draft, original = self.draft, self.draft.topK_genrate

        def rectified(hidden_states, input_ids, *args, **kwargs):
            first = getattr(draft, 'stable_kv', None) is None
            if self._context is not None and (self._rectifier['scope'] == 'all' or not first):
                r, (index, images) = self._rectifier, self._context
                h = hidden_states.float()
                normed = self.torch.nn.functional.layer_norm(h, (h.shape[-1],))
                delta = (normed @ r['down'].T) @ r['up'].T + math.log1p(images) * r['scale'][index] + r['bias'][index]
                hidden_states = hidden_states - (r['gain'] * delta).to(hidden_states.dtype)
            return original(hidden_states, input_ids, *args, **kwargs)

        draft.topK_genrate = rectified

    def _prefill_custom(self, inputs, generation):
        """Chunked causal target prefill with one vision call per image (as in HivisBackend, without round caching)."""
        torch, ids = self.torch, inputs['input_ids']
        self.target_decoder.tree_mask = None
        self.target_decoder.tree_mode = None
        if self.draft is not None:
            self.draft.reset_kv()
            self.draft.reset()
        self.target.rope_deltas = None
        embeds = self.target.model.embed_tokens(ids)
        if inputs.get('pixel_values') is not None:
            features = encode_independent_images(self.target.visual, inputs['pixel_values'].to(self.target.visual.dtype),
                                                 inputs['image_grid_thw'])
            mask = ids == self.target.config.image_token_id
            if int(mask.sum()) != features.shape[0]:
                raise ValueError('Expanded visual tokens and image features disagree')
            embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), features.to(embeds))
        positions, delta = self.target.get_rope_index(ids, image_grid_thw=inputs.get('image_grid_thw'),
                                                     attention_mask=inputs.get('attention_mask'))
        self.target.rope_deltas = delta
        self._allocate_cache(ids.shape[1] + generation['max_new_tokens'] + self.total_token)
        hidden = torch.empty_like(embeds)
        chunk = self.config['prefill_chunk_size']
        for begin in range(0, ids.shape[1], chunk):
            end = min(begin + chunk, ids.shape[1])
            scope = self.placement.forward_scope() if self.placement is not None else nullcontext()
            with scope:
                result = self.target_decoder(inputs_embeds=embeds[:, begin:end], past_key_values=self.cache,
                    position_ids=positions[..., begin:end], attention_mask=inputs['attention_mask'][:, :end],
                    output_attentions=False, output_hidden_states=False, return_dict=True)
            hidden[:, begin:end].copy_(result.last_hidden_state)
        root = self._suppress(self.head(hidden[:, -1:])[:, -1].clone(), generation).argmax(-1, keepdim=True)
        return {'input_ids': ids.clone(), 'root': root, 'hidden': hidden, 'embeds': embeds, 'rope_delta': delta}

    def _draft_tree(self, state, first):
        if first and self.config['draft_turn_policy'] is not None:
            keep = turn_keep_mask(state['input_ids'][0].tolist(), **self.config['draft_turn_policy'])
            self.draft.turn_keep = self.torch.tensor(keep, dtype=self.torch.bool, device=self.device)
            self.draft.turn_bias = None
        return super()._draft_tree(state, first)

    def _generate(self, request, start):
        self._context = None
        if self._rectifier is not None:
            images = past_image_count(request)
            if images:
                self._context = (self._rectifier['benchmarks'].index(benchmark_key(request)), images)
        response, cycles = super()._generate(request, start)
        execution = response['metadata']['execution']
        execution.update(draft_turn_policy=self.config['draft_turn_policy'], prefill_chunk_size=self.config['prefill_chunk_size'],
                         long_context='chunked target prefill, one vision call per image, image-span-aligned chunked draft prefill')
        if self._rectifier is not None:
            execution['draft_feature_rectifier'] = dict(self.config['draft_feature_rectifier'], past_images=past_image_count(request),
                                                        applied=self._context is not None)
        return response, cycles
