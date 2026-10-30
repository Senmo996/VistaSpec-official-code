"""Explicit contiguous two-GPU placement without changing model arithmetic.

Embeddings, vision, the output head and draft stay on CUDA 0. Decoder layers
from split_layer onwards live on CUDA 1. KV cache tensors remain on their
own layer's device; only ordinary tensor arguments cross the boundary.
"""
from contextlib import contextmanager

import torch


class TwoDevicePlacement:
    def __init__(self, target, split_layer):
        language = target.model.language_model
        layers = language.layers
        if type(split_layer) is not int or not 0 < split_layer < len(layers):
            raise ValueError('split_layer must be an interior decoder-layer boundary')
        if getattr(target.config.get_text_config(), 'num_kv_shared_layers', 0):
            raise ValueError('Two-device placement does not support cross-layer shared KV')
        if torch.cuda.device_count() != 2:
            raise ValueError('Two-device placement requires exactly two visible GPUs')
        self.primary, self.secondary = torch.device('cuda:0'), torch.device('cuda:1')
        self.transfers = {}
        self.handles = []
        self.active = False
        # Move small/shared modules first, without ever staging the whole FP32
        # target on one GPU. Restore the exact ModuleList even if loading fails.
        language.layers = torch.nn.ModuleList()
        try:
            target.to(self.primary)
        finally:
            language.layers = layers
        for index, layer in enumerate(layers):
            device = self.primary if index < split_layer else self.secondary
            layer.to(device)
            self.handles.append(layer.register_forward_pre_hook(self._hook(device), with_kwargs=True))
        self.handles.append(language.norm.register_forward_pre_hook(self._hook(self.primary), with_kwargs=True))
        target.eval()
        self.metadata = {'kind': 'contiguous_two_cuda_devices', 'split_layer': split_layer,
                         'decoder_layers': len(layers), 'primary': 'cuda:0', 'secondary': 'cuda:1',
                         'draft_device': 'cuda:0', 'kv_cache': 'per_layer_device'}

    def _move(self, value, device):
        if isinstance(value, torch.Tensor):
            if value.device == device:
                return value
            key = (id(value), device)
            previous = self.transfers.get(key)
            if previous is None:
                # Retain the source too: tensor IDs cannot be reused during a
                # forward, and shared masks/RoPE are copied just once per GPU.
                previous = (value, value.to(device))
                self.transfers[key] = previous
            return previous[1]
        if isinstance(value, tuple):
            return tuple(self._move(v, device) for v in value)
        if isinstance(value, list):
            return [self._move(v, device) for v in value]
        if isinstance(value, dict):
            return {k: self._move(v, device) for k, v in value.items()}
        # Cache objects are deliberately not traversed or copied.
        return value

    def _hook(self, device):
        def move(module, args, kwargs):
            if not self.active:
                raise RuntimeError('Split target forward requires a placement scope')
            return self._move(args, device), self._move(kwargs, device)
        return move

    @contextmanager
    def forward_scope(self):
        if self.active:
            raise RuntimeError('Nested split-target forwards are unsupported')
        self.active = True
        self.transfers.clear()
        try:
            yield
        finally:
            self.active = False
            self.transfers.clear()

    def gather_hidden(self, states):
        return tuple(None if state is None else state.to(self.primary) for state in states)
