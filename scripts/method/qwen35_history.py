"""Per-trajectory, prompt-only state for Qwen3.5 collection."""
from copy import copy, deepcopy
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer


@dataclass
class PromptCheckpoint:
    ids: torch.Tensor
    positions: torch.Tensor
    images: tuple
    layers: list
    features: list


class RolloutHistory:
    def __init__(self):
        self.scope = self.turn = self.checkpoint = None
        self.vision = {}

    def begin(self, request, bench, method):
        scope = (bench, request['task_id'], request.get('cache_namespace'), method)
        turn = request['turn_id']
        if scope != self.scope or turn != self.turn + 1:
            self.checkpoint = None
            self.vision.clear()
        self.scope, self.turn = scope, turn
        self.reused = self.vision_hits = 0
        self.images = ()

    def image_features(self, keys, pixels, grid, encode):
        self.images = tuple((key, tuple(shape)) for key, shape in zip(keys, grid.tolist(), strict=True))
        self.vision = {k:self.vision[k] for k in set(self.images) if k in self.vision}
        features = []
        for key, px, shape in zip(self.images, pixels, grid, strict=True):
            if key in self.vision:
                self.vision_hits += 1
            else:
                self.vision[key] = encode(px, shape).cpu()
            features.append(self.vision[key].to(px.device))
        return features

    def restore(self, cache, ids, positions):
        old, self.checkpoint = self.checkpoint, None
        if old is not None:
            n = old.ids.shape[-1]
            if (ids.shape[-1] > n and self.images[:len(old.images)] == old.images
                    and torch.equal(ids[:, :n], old.ids) and torch.equal(positions[..., :n], old.positions)):
                cache.layers = old.layers
                self.reused = n
                return old.features
        return []

    def save(self, cache, ids, positions, features):
        # Full-attention layers append by concatenation. Linear layers mutate both
        # convolution and recurrent state in place, so they need private copies.
        layers = []
        for layer in cache.layers:
            if type(layer) is DynamicLayer:
                layers.append(copy(layer))
            elif type(layer) is LinearAttentionLayer:
                layers.append(deepcopy(layer))
            else:
                raise TypeError(f'Unsupported Qwen3.5 cache layer: {type(layer)}')
        self.checkpoint = PromptCheckpoint(ids.clone(), positions.clone(), self.images, layers, list(features))
