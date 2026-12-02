"""Opt-in collection backend: reuse a verified complete prompt prefix across turns.

The existing Gemma backend/decoder and formal cold-request timing path are unchanged.
Keep a checkpoint at the *prompt* boundary, before drafting. After the reply, restore
that boundary (including sliding-layer tails); next turn recomputes the prior reply
and the new observation. This avoids relying on re-tokenized generated text or on
uncommitted speculative KV. Only plain DFlash/AR collection is supported.
"""
from copy import deepcopy
import time

from sdbench.backends.gemma import GemmaBackend


class PromptCheckpoint:
    def __init__(self, cache, inputs, hidden, trim=0):
        self.cache = cache
        self.length = int(inputs['input_ids'].shape[1]) - trim
        self.inputs = {}
        for k in ('input_ids', 'position_ids', 'mm_token_type_ids', 'pixel_values', 'image_position_ids'):
            if k in inputs:
                v = inputs[k]
                self.inputs[k] = (v[:, :self.length] if k in
                    ('input_ids', 'position_ids', 'mm_token_type_ids') else v).detach()
        self.hidden = tuple(None if h is None else h[:, :self.length] for h in hidden) if hidden else None
        self.sliding = {}
        for i, layer in enumerate(cache.layers):
            if getattr(layer, 'is_sliding', False):
                if trim > layer.rollback_tokens:
                    raise ValueError('generation suffix exceeds sliding rollback allowance')
                keys = layer.keys[..., :-trim, :] if trim else layer.keys
                values = layer.values[..., :-trim, :] if trim else layer.values
                self.sliding[i] = (keys.clone(), values.clone(), layer.cumulative_length - trim)

    def restore(self):
        # Cache.crop cannot rewind a sliding layer beyond its short SD rollback
        # allowance. Restore its saved tail, and crop full layers individually.
        for i, layer in enumerate(self.cache.layers):
            if i in self.sliding:
                layer.keys, layer.values, layer.cumulative_length = self.sliding[i]
                layer.is_initialized = True
            else:
                layer.crop(self.length)
        if any(layer.get_seq_length() != self.length for layer in self.cache.layers):
            raise ValueError('prompt checkpoint restored inconsistent layer lengths')

    def prefix_matches(self, inputs, torch):
        n = self.length
        if inputs['input_ids'].shape[1] <= n:
            return False
        for k in ('input_ids', 'position_ids', 'mm_token_type_ids'):
            previous, current = self.inputs.get(k), inputs.get(k)
            if (previous is None) != (current is None):
                return False
            if previous is not None and not torch.equal(previous, current[:, :n]):
                return False
        mm = inputs.get('mm_token_type_ids')
        # Never split a bidirectional vision block at the reuse boundary.
        if mm is not None and int(mm[0, n - 1]) in (1, 2) and int(mm[0, n]) in (1, 2):
            return False
        for k in ('pixel_values', 'image_position_ids'):
            previous, current = self.inputs.get(k), inputs.get(k)
            if previous is not None:
                if current is None or current.shape[0] < previous.shape[0] or \
                        current.shape[1:] != previous.shape[1:] or \
                        not torch.equal(previous, current[:previous.shape[0]]):
                    return False
        return True


class GemmaCachedBackend(GemmaBackend):
    """A separate backend instance; target and proposer weights may be shared for checks."""
    def __init__(self, config):
        self._validate_collection_config(config)
        super().__init__(config)
        self._initialize_round_state()

    @staticmethod
    def _validate_collection_config(config):
        if config.get('method') not in ('ar', 'dflash') or config.get('draft_turn_crop') or \
                config.get('draft_rectifier') or config.get('native_tool_protocol') or \
                config.get('ar_implementation') == 'native_generate' or \
                config.get('cache_implementation') != 'sliding_rollback':
            raise ValueError('round cache only supports plain AR/DFlash collection with rollback KV')

    @classmethod
    def sharing(cls, backend):
        cls._validate_collection_config(backend.config)
        other = cls.__new__(cls)
        other.__dict__.update(backend.__dict__)
        other.config = deepcopy(backend.config)
        other._initialize_round_state()
        return other

    def _initialize_round_state(self):
        self.checkpoint = None
        self.round_scope = None
        self.last_turn = None
        self._first_target_call = True
        self.round_info = {}
        processor = getattr(self, 'processor', None)
        # With thinking disabled, Gemma appends an empty thought channel only to
        # the generation prompt. That four-token suffix is absent when this turn
        # becomes historical text. Keep the stable prefix immediately before it.
        self._unstable_suffix_ids = (processor.tokenizer.encode('<|channel>thought\n<channel|>',
                                    add_special_tokens=False) if processor is not None else [])

    def reset_round_cache(self):
        self.checkpoint = None
        self.round_scope = None
        self.last_turn = None

    def _begin_round(self, request):
        scope = (request.get('benchmark'), request.get('task_id'), request.get('cache_namespace'))
        turn = request.get('turn_id')
        reason = 'cold_start'
        if self.checkpoint is not None:
            if scope != self.round_scope:
                reason = 'namespace_changed'; self.reset_round_cache()
            elif turn is None or self.last_turn is None or turn <= self.last_turn:
                reason = 'nonincreasing_turn'; self.reset_round_cache()
            else:
                reason = 'prefix_pending_validation'
        self.round_scope, self.last_turn = scope, turn
        self._first_target_call = True
        self.round_info = dict(reused_tokens=0, computed_tokens=0, reused_images=0, reason=reason)

    def _new_cache(self):
        return self.checkpoint.cache if self.checkpoint is not None else super()._new_cache()

    def _decode_target(self, **kwargs):
        if not self._first_target_call:
            return super()._decode_target(**kwargs)
        self._first_target_call = False
        full_inputs = kwargs
        old = self.checkpoint
        reused = 0
        if old is not None:
            if old.prefix_matches(kwargs, self.torch):
                reused = old.length
            else:
                old.cache.reset()
                self.checkpoint = None
                self.round_info['reason'] = 'tensor_prefix_changed'
                old = None
        if reused:
            kwargs = dict(kwargs)
            for k in ('input_ids', 'position_ids'):
                kwargs[k] = kwargs[k][:, reused:]
            old_images = old.inputs.get('pixel_values')
            count = int(old_images.shape[0]) if old_images is not None else 0
            for k in ('pixel_values', 'image_position_ids'):
                if k in kwargs:
                    kwargs[k] = kwargs[k][count:]
                    if kwargs[k].shape[0] == 0:
                        kwargs.pop(k)
            # mm_token_type_ids and attention_mask retain GLOBAL sequence indices.
            # Transformers' blockwise vision mask indexes them at q/kv offsets.
            self.round_info.update(reused_images=count, reason='verified_prompt_prefix')
        output = super()._decode_target(**kwargs)
        hidden = output.hidden_states
        if reused and hidden is not None:
            hidden = tuple(None if h is None else self.torch.cat((old.hidden[i], h), dim=1)
                           for i, h in enumerate(hidden))
            output.hidden_states = hidden
        suffix = self._unstable_suffix_ids
        trim = len(suffix) if suffix and full_inputs['input_ids'][0, -len(suffix):].tolist() == suffix else 0
        if trim and 'mm_token_type_ids' in full_inputs and bool(full_inputs['mm_token_type_ids'][:, -trim:].any()):
            raise ValueError('Cannot trim a generation suffix containing vision tokens')
        self.checkpoint = PromptCheckpoint(full_inputs['past_key_values'], full_inputs, hidden, trim=trim)
        self.round_info.update(reused_tokens=reused,
                               computed_tokens=int(full_inputs['input_ids'].shape[1]) - reused,
                               unstable_suffix_tokens=trim)
        return output

    def generate(self, request):
        started = time.perf_counter()
        self._begin_round(request)
        try:
            response, cycles = super().generate(request)
            if self.checkpoint is not None:
                self.checkpoint.restore()
            # Include checkpoint restoration in end-to-end collection cost.
            response['timings']['total_seconds'] = time.perf_counter() - started
            response['metadata']['history_policy'] = 'verified_prompt_prefix_reuse'
            response['metadata']['cross_turn_cache'] = dict(self.round_info)
            return response, cycles
        except BaseException:
            self.reset_round_cache()
            raise
