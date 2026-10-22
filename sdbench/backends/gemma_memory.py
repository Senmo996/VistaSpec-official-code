"""Bounded target KV storage and selective features for Gemma speculative decode.

The sliding layer keeps an extra rollback suffix. Its absolute offset is exposed
to Transformers' normal sliding/vision mask builder; no attention rule changes.
"""
from __future__ import annotations

import torch
from transformers.cache_utils import Cache, DynamicLayer


class ResettableFullLayer(DynamicLayer):
    def reset(self):
        self.keys = self.values = None
        self.is_initialized = False


class RollbackSlidingLayer(ResettableFullLayer):
    is_sliding = True

    def __init__(self, sliding_window, rollback_tokens):
        super().__init__()
        if type(sliding_window) is not int or sliding_window < 1:
            raise ValueError("sliding_window must be a positive integer")
        if type(rollback_tokens) is not int or rollback_tokens < 0:
            raise ValueError("rollback_tokens must be a nonnegative integer")
        self.sliding_window = sliding_window
        self.rollback_tokens = rollback_tokens
        self.capacity = sliding_window - 1 + rollback_tokens
        self.cumulative_length = 0

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        full_keys = torch.cat((self.keys, key_states), dim=-2)
        full_values = torch.cat((self.values, value_states), dim=-2)
        self.cumulative_length += key_states.shape[-2]
        # Clone truncated tails: a view alone keeps the entire prefill allocation.
        if full_keys.shape[-2] > self.capacity:
            begin = full_keys.shape[-2] - self.capacity
            self.keys = full_keys[..., begin:, :].clone()
            self.values = full_values[..., begin:, :].clone()
        else:
            self.keys, self.values = full_keys, full_values
        return full_keys, full_values

    def get_seq_length(self):
        return self.cumulative_length

    def get_mask_sizes(self, query_length):
        stored = self.keys.shape[-2] if self.is_initialized else 0
        return stored + query_length, self.cumulative_length - stored

    def get_max_cache_shape(self):
        return self.capacity

    def validate_crop(self, max_length):
        length = max_length if max_length >= 0 else self.cumulative_length + max_length
        if length >= self.cumulative_length:
            return self.cumulative_length
        stored = self.keys.shape[-2] if self.is_initialized else 0
        offset = self.cumulative_length - stored
        needed_start = max(0, length - self.sliding_window + 1)
        if length < 0 or self.cumulative_length - length > self.rollback_tokens or needed_start < offset:
            raise ValueError("rollback exceeds retained sliding-window states")
        return length

    def crop(self, max_length):
        length = self.validate_crop(max_length)
        if length == self.cumulative_length:
            return
        offset = self.cumulative_length - self.keys.shape[-2]
        self.keys = self.keys[..., :length - offset, :]
        self.values = self.values[..., :length - offset, :]
        self.cumulative_length = length

    def reset(self):
        super().reset()
        self.cumulative_length = 0


class RollbackCache(Cache):
    def crop(self, max_length):
        # Reject before modifying any layer, including full-attention layers.
        for layer in self.layers:
            if isinstance(layer, RollbackSlidingLayer):
                layer.validate_crop(max_length)
        super().crop(max_length)


def make_rollback_cache(config, *, rollback_tokens):
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    layer_types = list(text.layer_types)
    shared = getattr(text, "num_kv_shared_layers", 0)
    if len(layer_types) != text.num_hidden_layers or not 0 <= shared < len(layer_types):
        raise ValueError("unexpected Gemma layer/cache configuration")
    if shared:
        layer_types = layer_types[:-shared]
    layers = []
    for kind in layer_types:
        if kind == "sliding_attention":
            layers.append(RollbackSlidingLayer(text.sliding_window, rollback_tokens))
        elif kind == "full_attention":
            layers.append(ResettableFullLayer())
        else:
            raise ValueError(f"unsupported target attention layer: {kind}")
    return RollbackCache(layers=layers)


class SelectedHiddenStates:
    """Capture only DeepSpec's selected states, indexed like HF hidden_states.

Pass the text decoder (with ``layers``), after vision/audio embedding merge.
The final decoder layer is excluded because HF reports its normalized output.
The hooks are temporary and are removed on every exit, including exceptions.
"""
    def __init__(self, text_model, layer_ids):
        self.layers = text_model.layers
        ids = list(layer_ids)
        if not ids or len(set(ids)) != len(ids) or any(
                type(i) is not int or i < -1 or i >= len(self.layers) - 1 for i in ids):
            raise ValueError("selected target layers must be unique and exclude the final decoder layer")
        self.indices = {i + 1 for i in ids}
        self.hidden = [None] * (len(self.layers) + 1)
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError("feature capture is already active")
        self.hidden = [None] * (len(self.layers) + 1)
        try:
            if 0 in self.indices:
                def capture_input(module, args, kwargs):
                    self.hidden[0] = args[0] if args else kwargs["hidden_states"]
                self.handles.append(self.layers[0].register_forward_pre_hook(capture_input, with_kwargs=True))
            for index in sorted(self.indices - {0}):
                def capture_output(module, args, output, index=index):
                    if not isinstance(output, torch.Tensor):
                        raise ValueError("expected a Gemma decoder tensor output")
                    self.hidden[index] = output
                self.handles.append(self.layers[index - 1].register_forward_hook(capture_output))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def result(self):
        if any(self.hidden[index] is None for index in self.indices):
            raise ValueError("target forward did not visit all selected layers")
        return tuple(self.hidden)

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
