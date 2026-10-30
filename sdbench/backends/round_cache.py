"""Bounded, trajectory-local caches; never infer a hit from a task ID alone."""
from collections import OrderedDict
from copy import copy
import hashlib


def common_prefix(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def image_spans(ids, image_token, keys):
    spans = []
    i = 0
    while i < len(ids):
        if ids[i] != image_token:
            i += 1
            continue
        start = i
        while i < len(ids) and ids[i] == image_token:
            i += 1
        spans.append((start, i))
    if len(spans) != len(keys):
        raise ValueError('Image spans do not match processed image identities')
    return [(a, b, key) for (a, b), key in zip(spans, keys)]


def safe_prefix(old, ids, positions, spans):
    """Never reuse changed image content/positions or a partial visual block."""
    if not old:
        return 0
    n = min(common_prefix(old['ids'], ids), common_prefix(old['positions'], positions))
    old_spans = {a: (b, key) for a, b, key in old['spans']}
    for a, b, key in spans:
        if a >= n:
            break
        if old_spans.get(a) != (b, key) or a < n < b:
            n = min(n, max(0, a-1))
    # Recompute a final position even for identical prompts to obtain logits.
    return min(n, max(0, len(ids)-1))


def fork_cache(cache):
    """Copy HF cache bookkeeping; dynamic layers update via new tensors.

    Supported only for the project's dynamic/rollback caches. No in-place
    static cache is shared by this operation.
    """
    from transformers.cache_utils import DynamicLayer
    if not all(isinstance(layer, DynamicLayer) for layer in cache.layers):
        raise TypeError('Prefix snapshots require dynamic cache layers')
    out = copy(cache)
    out.layers = [copy(layer) for layer in cache.layers]
    return out


def tensor_key(tensor):
    x = tensor.detach().cpu().contiguous()
    import torch
    return (str(x.dtype), tuple(x.shape), hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest())


class RoundCache:
    """At most two conditions of the current trajectory; bounded image LRU."""
    def __init__(self):
        self.task = None
        self.sessions = OrderedDict()
        self.images = OrderedDict()
        self.current = None
        self.stats = {}

    def begin(self, request):
        task = (request['benchmark'], request['task_id'])
        namespace = request.get('cache_namespace', 'default')
        if not isinstance(namespace, str) or not namespace:
            raise ValueError('cache_namespace must be a nonempty string')
        if request.get('cache_control', 'reuse') not in ('reuse', 'reset'):
            raise ValueError('cache_control must be reuse or reset')
        if task != self.task or request.get('cache_control') == 'reset':
            self.clear()
            self.task = task
        turn = request['turn_id']
        previous = self.sessions.get(namespace)
        if previous is not None and (not isinstance(turn, int) or turn <= previous['turn']):
            del self.sessions[namespace]
            self.images.clear()
        if namespace not in self.sessions:
            if len(self.sessions) == 2:
                self.sessions.popitem(last=False)
            self.sessions[namespace] = {}
        self.sessions.move_to_end(namespace)
        self.current = self.sessions[namespace]
        self.current['turn'] = turn
        self.stats = {'enabled': True, 'namespace': namespace, 'target_reused_tokens': 0,
                      'target_prefill_tokens': 0, 'draft_reused_tokens': 0,
                      'vision_cache_hits': 0, 'vision_cache_misses': 0,
                      'policy': 'verified previous-input prefix; trajectory-local; generated suffix recomputed if needed',
                      'fallback_reason': None}
        return self.current

    def image(self, key, compute):
        if key in self.images:
            self.stats['vision_cache_hits'] += 1
            self.images.move_to_end(key)
            return self.images[key]
        self.stats['vision_cache_misses'] += 1
        value = compute().detach()
        # Only the current trajectory is cached; at most 128 distinct images.
        # Eviction affects cost, never the request or output.
        if len(self.images) >= 128:
            self.images.popitem(last=False)
        self.images[key] = value
        return value

    def clear(self):
        self.sessions.clear()
        self.images.clear()
        self.current = None
        self.task = None
