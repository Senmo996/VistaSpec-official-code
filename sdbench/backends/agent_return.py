"""ReTurn drafter context for multimodal agents: turn-aware crop + visual position compaction + visually
conditioned rectifier (docs/research/agent-sd-method.md; evidence in docs/research/issue-diagnosis.md 3.7-3.8).

Built on the cropped backends (agent_crop.py, unchanged so their measurements stay reusable):
- C2 visual position compaction (`draft_position_compaction: true`). HiViS prunes every image row from the
  drafter but keeps the original positions, so each past image leaves a gap of hundreds of rotary positions
  and the crop of old turns adds another; the drafter was trained on contiguous positions. Compaction
  numbers the kept drafter rows 0..n-1. HiViS: the first proposal gets position_ids = arange(n); upstream
  then sets its offset to 0, so committed rows and tree rows continue contiguously. MSD: positions follow
  the drafter cache slots, which are already contiguous after the crop, so the original-position map of
  agent_crop.py is simply not installed.
- C3 visually conditioned rectifier (`draft_visual_rectifier`, HiViS and MSD). During the target prefill,
  forward hooks read the attention mass of the last prompt row on the keys the cropped drafter cannot see, split
  into image and text keys, per target layer (2L numbers; one query row, cost negligible next to the prefill).
  The rectifier (scripts/method/train_visual_rectifier.py) maps it to a gate once per request:
      z = standardize(log(mass + 1e-4)),  g = sigmoid(W z + b),  g0 = sigmoid(w0 . z + b0)
      h' = h - [U (g * (V LayerNorm(h))) + g0 c]        on generated rows (cycles after the first)
  h is what the drafter reads from the target: its last-layer features, for HiViS and MSD alike. One parameter
  set per drafter; no benchmark key; the gate decides per request how much to correct. The constant-gate
  variant (W = 0) is not part of the method (user decision 2026-11-11) and is not accepted.
The target, its context and verification are untouched, so outputs stay identical to autoregressive decoding.

draft_visual_rectifier = {"path": visual-rectifier.pt, "variant": "visual"}; the file must have been trained for this
drafter and its positions (MSD: compacted, the only positions of qwen-agent-msd-return).
"""
import math

from .agent_crop import AgentMsdCropBackend, AgentRectifierCropBackend
from .hivis import turn_keep_mask

IMAGE_PAD = 151655
SIGNAL_GROUPS = ('hidden_image', 'hidden_text')


class HiddenAttentionMass:
    """Attention mass of one target query row on key groups, per layer (forward hooks on target self-attention).

    Same computation as scripts/method/analyze_visual_gate.py (used to build the rectifier's training signals):
    q of the row with its rotary embedding, keys of the cache up to the current chunk, causal softmax in FP32,
    mean over heads, summed over each group's keys."""

    def __init__(self, backend):
        import torch
        from importlib import import_module
        self.torch = torch
        modeling = import_module(type(backend.target).__module__)
        self.rope, self.repeat = modeling.apply_multimodal_rotary_pos_emb, modeling.repeat_kv
        self.layers = list(backend.target_decoder.layers)
        self.row, self.groups, self.mass = None, None, {}
        self.handles = [layer.self_attn.register_forward_hook(self._hook(i), with_kwargs=True) for i, layer in enumerate(self.layers)]

    def arm(self, row, groups):
        self.row, self.groups, self.mass = row, groups, {}

    def disarm(self):
        self.row = None

    def _hook(self, index):
        def hook(module, args, kwargs, output):
            if self.row is None:
                return
            torch = self.torch
            hs, cache = kwargs['hidden_states'], kwargs['past_key_value']
            end = int(cache[0].current_length)
            begin = end - hs.shape[1]
            if not begin <= self.row < end:
                return
            local = self.row - begin
            heads, dim = module.num_heads, module.head_dim
            q = module.q_proj(hs[:, local:local + 1]).view(1, 1, heads, dim).transpose(1, 2)
            cos, sin = kwargs['position_embeddings']
            q, _ = self.rope(q, q, cos[:, :, local:local + 1], sin[:, :, local:local + 1], module.rope_scaling['mrope_section'])
            k = self.repeat(cache[0].data[:, :, :self.row + 1], module.num_key_value_groups)  # causal: keys up to the row
            p = ((q.float() @ k.float().transpose(2, 3)) / math.sqrt(dim)).softmax(-1).mean(1)[0, 0]
            for name, mask in self.groups.items():
                self.mass.setdefault(name, {})[index] = float(p[mask[:self.row + 1].to(p.device)].sum(dtype=torch.float64))
        return hook

    def collect(self):
        return {g: [self.mass[g][i] for i in range(len(self.layers))] for g in self.groups}


class VisualRectifierMixin:
    """C3 for a cropped drafter whose rows carry target features through draft.topK_genrate (HiViS, MSD)."""

    def _setup_visual_rectifier(self, spec, drafter, positions):
        self._vcr, self._gate, self._signals, self._mass = None, None, None, None
        if spec is None:
            return
        if self.draft is None or set(spec) != {'path', 'variant'} or spec['variant'] != 'visual':
            raise ValueError('Invalid draft_visual_rectifier: expected {"path": ..., "variant": "visual"}')
        torch = self.torch
        saved = torch.load(spec['path'], map_location='cpu')
        if list(saved['signal_groups']) != list(SIGNAL_GROUPS) or saved['positions'] != positions \
                or saved.get('drafter', 'hivis') != drafter:  # the HiViS file (415752) predates the drafter field
            raise ValueError(f'Visual rectifier was trained for other signals, drafter or positions (need {drafter}, {positions})')
        self._vcr = {k: v.to(self.device, torch.float32) for k, v in saved['states']['visual'].items()}
        self._mass = HiddenAttentionMass(self)
        self._wrap_visual_rectifier()

    def _prefill_custom(self, inputs, generation):
        if self._mass is None:
            return super()._prefill_custom(inputs, generation)
        torch, ids = self.torch, inputs['input_ids']
        keep = torch.tensor(turn_keep_mask(ids[0].tolist(), **self.config['draft_turn_policy']), device=ids.device)
        image = ids[0] == IMAGE_PAD
        self._mass.arm(ids.shape[1] - 1, dict(hidden_image=image & ~keep, hidden_text=~image & ~keep))
        try:
            state = super()._prefill_custom(inputs, generation)
            signals = self._mass.collect()
        finally:
            self._mass.disarm()
        r = self._vcr
        s = torch.tensor([v for g in SIGNAL_GROUPS for v in signals[g]], device=self.device, dtype=torch.float64)
        z = ((torch.log(s + 1e-4).float() - r['mean']) / r['std'])[None]
        self._gate = (torch.sigmoid(z @ r['gate.weight'].T + r['gate.bias']), torch.sigmoid(z @ r['gate0.weight'].T + r['gate0.bias']))
        self._signals = {g: sum(signals[g]) / len(signals[g]) for g in SIGNAL_GROUPS}
        return state

    def _visual_delta(self, hidden):
        torch, r, (g, g0) = self.torch, self._vcr, self._gate
        h = hidden.to(r['c'].device).float()
        n = torch.nn.functional.layer_norm(h, (h.shape[-1],))
        return (((n @ r['down.weight'].T) * g) @ r['up.weight'].T + g0 * r['c']).to(hidden.device, hidden.dtype)

    def _wrap_visual_rectifier(self):
        draft, original = self.draft, self.draft.topK_genrate

        def rectified(hidden_states, input_ids, *args, **kwargs):
            if self._gate is not None and getattr(draft, 'stable_kv', None) is not None:  # generated rows only
                hidden_states = hidden_states - self._visual_delta(hidden_states)
            return original(hidden_states, input_ids, *args, **kwargs)

        draft.topK_genrate = rectified

    def _generate(self, request, start):
        self._gate, self._signals = None, None
        response, cycles = super()._generate(request, start)
        if getattr(self, '_vcr', None) is not None and self._gate is not None:
            g, g0 = self._gate
            response['metadata']['execution']['draft_visual_rectifier'] = dict(
                self.config['draft_visual_rectifier'], hidden_attention=self._signals, gate_mean=float(g.mean()), gate0=float(g0))
        return response, cycles


class AgentReturnBackend(VisualRectifierMixin, AgentRectifierCropBackend):
    """HiViS drafter: crop (C1) + optional position compaction (C2) + optional visual rectifier (C3)."""

    def __init__(self, config):
        compact, spec = bool(config.get('draft_position_compaction', False)), config.get('draft_visual_rectifier')
        if config.get('draft_feature_rectifier') is not None or config.get('draft_rectifier_benchmarks') is not None:
            raise ValueError('ReTurn uses draft_visual_rectifier, not the benchmark-keyed rectifier')
        base = {k: v for k, v in config.items() if k not in ('draft_position_compaction', 'draft_visual_rectifier')}
        AgentRectifierCropBackend.__init__(self, dict(base, backend='qwen-agent-rectifier-crop'))
        self.config.update(backend=config['backend'], draft_position_compaction=compact, draft_visual_rectifier=spec)
        self._setup_visual_rectifier(spec, 'hivis', 'compact' if compact else 'orig')

    def _draft_tree(self, state, first):
        if not first or not self.config['draft_position_compaction']:
            return super()._draft_tree(state, first)
        draft, original = self.draft, self.draft.topK_genrate

        def compact(hidden_states, input_ids, head, logits_processor, input_embeds=None, position_ids=None):
            n = hidden_states.shape[1]
            return original(hidden_states, input_ids, head, logits_processor, input_embeds=input_embeds,
                            position_ids=self.torch.arange(n, device=hidden_states.device)[None])

        draft.topK_genrate = compact
        try:
            return super()._draft_tree(state, first)
        finally:
            draft.topK_genrate = original

    def _generate(self, request, start):
        response, cycles = super()._generate(request, start)
        response['metadata']['execution']['draft_position_compaction'] = self.config['draft_position_compaction']
        return response, cycles


class AgentMsdReturnBackend(VisualRectifierMixin, AgentMsdCropBackend):
    """MSD drafter: crop (C1) + position compaction (C2): drafter positions are the contiguous cache slots;
    optional visual rectifier (C3) on the target features of generated rows."""

    def __init__(self, config):
        if not config.get('draft_position_compaction'):
            raise ValueError('qwen-agent-msd-return is the compacted crop; use qwen-agent-msd-crop for original positions')
        if config.get('draft_feature_rectifier') is not None or config.get('draft_rectifier_benchmarks') is not None:
            raise ValueError('ReTurn uses draft_visual_rectifier, not the benchmark-keyed rectifier')
        spec = config.get('draft_visual_rectifier')
        base = {k: v for k, v in config.items() if k not in ('draft_position_compaction', 'draft_visual_rectifier')}
        AgentMsdCropBackend.__init__(self, dict(base, backend='qwen-agent-msd-crop'))
        self.config.update(backend=config['backend'], draft_position_compaction=True, draft_visual_rectifier=spec)
        self._setup_visual_rectifier(spec, 'msd', 'compact')

    def _map_positions(self):
        """Committed rows: upstream numbers them by cache slot, already contiguous after the crop (no map). Tree rows:
        upstream places them at len(input_ids) + depth; the first proposal passes the cropped ids, so that is already the
        compacted length, but later cycles pass the full uncropped ids, so their tree rows must be moved back by the
        number of dropped rows to follow the committed rows (without this they sit thousands of positions away)."""
        draft, original = self.draft, self.draft.forward

        def forward(hidden_states, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
            crop = self._crop
            if crop is not None and position_ids is not None and not crop['first_tree']:
                position_ids = position_ids - crop['dropped']
            return original(hidden_states, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, **kwargs)

        draft.forward = forward

    def _generate(self, request, start):
        response, cycles = super()._generate(request, start)
        response['metadata']['execution']['draft_position_compaction'] = True
        return response, cycles
