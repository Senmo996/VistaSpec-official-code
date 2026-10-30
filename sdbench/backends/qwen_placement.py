"""Contiguous two-GPU Qwen placement with per-forward tensor transfer reuse."""
import torch

from .gemma_placement import TwoDevicePlacement


class QwenTwoDevicePlacement(TwoDevicePlacement):
    """Keep vision, embedding, norm, head and draft on primary; split decoder."""

    def __init__(self, target, split_layer):
        language = target.model
        layers = language.layers
        if type(split_layer) is not int or not 0 < split_layer < len(layers):
            raise ValueError("Qwen split_layer must be an interior decoder boundary")
        if torch.cuda.device_count() != 2:
            raise ValueError("Paired Qwen requires exactly two explicitly visible GPUs")
        self.primary, self.secondary = torch.device("cuda:0"), torch.device("cuda:1")
        self.transfers, self.handles, self.active = {}, [], False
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
        self.metadata = {"kind": "contiguous_two_cuda_devices", "split_layer": split_layer,
            "decoder_layers": len(layers), "primary": "cuda:0", "secondary": "cuda:1",
            "vision_head_draft_device": "cuda:0", "kv_cache": "per_layer_device",
            "timing": "primary CUDA stream; secondary work joins before primary norm/head; synchronize both devices"}

    def bind_forward(self, owner):
        original = owner.forward

        def scoped(*args, **kwargs):
            with self.forward_scope():
                return original(*args, **kwargs)

        owner.forward = scoped
