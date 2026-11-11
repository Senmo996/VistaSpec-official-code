"""HiViS drafter with a learned visual-history feature rectifier (method design, component C2).

The calibrated constant offset (agent_draft.py) removes only the shared part of the shift that past
images cause in the target features the drafter reads (about 21% of the shift energy on held-out tasks).
A small low-rank rectifier predicts the content-dependent shift from the feature itself and the number
of past images (68% on held-out tasks; scripts/method/train_rectifier.py):
    h_rectified = h - [B A LayerNorm(h) + log(1 + n) * c_b + d_b]
Only the drafter's input changes; target, context and verification are untouched, so outputs stay
identical to autoregressive decoding. Combines with the turn-aware drafter context (draft_turn_policy).

draft_feature_rectifier = {"path": rectifier.pt, "scope": "generated" | "all", "gain": float (default 1.0)}
"""
import math

from .agent_draft import benchmark_key, past_image_count
from .hivis import HivisBackend


class AgentRectifierBackend(HivisBackend):
    def __init__(self, config):
        spec = config.get('draft_feature_rectifier')
        base = {k: v for k, v in config.items() if k != 'draft_feature_rectifier'}
        base['backend'] = 'qwen-hivis-long'
        super().__init__(base)
        self.config['backend'] = config['backend']
        self.config['draft_feature_rectifier'] = spec
        self._rectifier, self._context = None, None
        if spec is not None:
            if self.draft is None or set(spec) - {'path', 'scope', 'gain'} or spec.get('scope') not in ('generated', 'all'):
                raise ValueError('Invalid draft_feature_rectifier')
            torch = self.torch
            saved = torch.load(spec['path'], map_location='cpu')
            state = {k: v.to(self.device, torch.float32) for k, v in saved['state'].items()}
            self._rectifier = dict(down=state['down.weight'], up=state['up.weight'], scale=state['scale'], bias=state['bias'],
                                   benchmarks=list(saved['benchmarks']), scope=spec['scope'], gain=float(spec.get('gain', 1.0)))
            self._wrap_drafter()

    def _delta(self, hidden):
        r, (index, images) = self._rectifier, self._context
        torch = self.torch
        h = hidden.float()
        normed = torch.nn.functional.layer_norm(h, (h.shape[-1],))
        delta = (normed @ r['down'].T) @ r['up'].T + math.log1p(images) * r['scale'][index] + r['bias'][index]
        return (r['gain'] * delta).to(hidden.dtype)

    def _wrap_drafter(self):
        draft, original = self.draft, self.draft.topK_genrate

        def rectified(hidden_states, input_ids, *args, **kwargs):
            first = getattr(draft, 'stable_kv', None) is None
            if self._context is not None and (self._rectifier['scope'] == 'all' or not first):
                hidden_states = hidden_states - self._delta(hidden_states)
            return original(hidden_states, input_ids, *args, **kwargs)

        draft.topK_genrate = rectified

    def _generate(self, request, start):
        if self._rectifier is not None:
            images = past_image_count(request)
            index = self._rectifier['benchmarks'].index(benchmark_key(request))
            self._context = (index, images) if images else None
        response, cycles = super()._generate(request, start)
        if self._rectifier is not None:
            response['metadata']['execution']['draft_feature_rectifier'] = dict(
                self.config['draft_feature_rectifier'], past_images=past_image_count(request), applied=self._context is not None)
        return response, cycles
