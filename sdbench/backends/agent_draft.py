"""HiViS drafter adapted to long multimodal agent histories (method design, idea step 3).

Adds, on top of HivisBackend's turn-aware drafter context (`draft_turn_policy`), a visual-history
feature correction (`draft_feature_offset`): past images shift the target's last-layer features that the
drafter reads, along a direction that is shared across requests of a benchmark. Before the drafter reads
a target feature we subtract  scale(past_images) * direction,  calibrated offline on held-out tasks
(scripts/method/calibrate_feature_offset.py). Only the drafter's input changes; the target, its context
and verification are untouched, so outputs stay identical to autoregressive decoding.

draft_feature_offset = {
    "path": offsets.pt from the calibration run,
    "benchmark": key of the fitted vector in that file ("balrog" | "sokoban"), or "auto" to pick it from
                 the request's benchmark field,
    "law": "constant" (mean vector) | "log_images" (slope * log(1 + past images) * unit direction),
    "scope": "generated" (features of generated tokens only) | "all" (also the prompt prefix),
    "gain": float multiplier, 1.0 by default
}
"""
import math

from .hivis import HivisBackend


BENCHMARKS = {'balrog-stage2': 'balrog', 'vagen-sokoban-stage2': 'sokoban', 'gui-odyssey': 'gui-odyssey', 'osworld': 'osworld'}


def benchmark_key(request):
    """Calibration key of a request; Crafter episodes share BALROG's request format but get their own key."""
    if request.get('benchmark') not in BENCHMARKS:
        raise ValueError(f"No calibrated feature offset for benchmark {request.get('benchmark')!r}")
    if request['benchmark'] == 'balrog-stage2' and str(request.get('task_id', '')).startswith('crafter'):
        return 'crafter'
    return BENCHMARKS[request['benchmark']]


def past_image_count(request):
    images = sum(1 for m in request['messages'] if m['role'] == 'user' and isinstance(m['content'], list)
                 for b in m['content'] if b.get('type') == 'image')
    return max(0, images - 1)


class AgentDraftBackend(HivisBackend):
    def __init__(self, config):
        spec = config.get('draft_feature_offset')
        base = {k: v for k, v in config.items() if k != 'draft_feature_offset'}
        base['backend'] = 'qwen-hivis-long'
        super().__init__(base)
        self.config['backend'] = config['backend']
        self.config['draft_feature_offset'] = spec
        self._offset = None
        if spec is not None:
            if self.draft is None:
                raise ValueError('draft_feature_offset needs a drafter')
            if set(spec) - {'path', 'benchmark', 'law', 'scope', 'gain'} or spec.get('law') not in ('constant', 'log_images') \
                    or spec.get('scope') not in ('generated', 'all'):
                raise ValueError('Invalid draft_feature_offset')
            fitted = self.torch.load(spec['path'], map_location='cpu')['fitted']
            names = list(fitted) if spec['benchmark'] == 'auto' else [spec['benchmark']]
            self._offset = dict(law=spec['law'], scope=spec['scope'], gain=float(spec.get('gain', 1.0)), benchmark=spec['benchmark'],
                                vectors={b: dict(direction=fitted[b]['direction'].to(self.device, self.torch.float32),
                                                 mean=fitted[b]['mean_vector'].to(self.device, self.torch.float32),
                                                 slope=float(fitted[b]['slope'])) for b in names})
            self._wrap_drafter()

    def _wrap_drafter(self):
        draft, original = self.draft, self.draft.topK_genrate

        def corrected(hidden_states, input_ids, *args, **kwargs):
            first = getattr(draft, 'stable_kv', None) is None
            if self._current_offset is not None and (self._offset['scope'] == 'all' or not first):
                hidden_states = hidden_states - self._current_offset.to(hidden_states.dtype)
            return original(hidden_states, input_ids, *args, **kwargs)

        draft.topK_genrate = corrected
        self._current_offset = None

    def _generate(self, request, start):
        if self._offset is not None:
            o, images = self._offset, past_image_count(request)
            name = benchmark_key(request) if o['benchmark'] == 'auto' else o['benchmark']
            v = o['vectors'][name]
            vector = v['mean'] if o['law'] == 'constant' else v['slope'] * math.log1p(images) * v['direction']
            self._current_offset = o['gain'] * vector if images else None
        response, cycles = super()._generate(request, start)
        if self._offset is not None:
            response['metadata']['execution']['draft_feature_offset'] = dict(
                {k: v for k, v in self.config['draft_feature_offset'].items()}, past_images=past_image_count(request),
                resolved_benchmark=benchmark_key(request) if self._offset['benchmark'] == 'auto' else self._offset['benchmark'],
                applied=self._current_offset is not None)
        return response, cycles
