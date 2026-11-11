"""ReTurn drafter context for the EAGLE-3 drafter on Qwen3-VL (docs/research/agent-sd-method.md section 5).

Built on Qwen3VLEagle3Backend (qwen3vl_eagle3.py, unchanged so its measurements stay reusable):
- C1 turn-aware crop: `draft_turn_policy` + `draft_turn_crop: true` of the base backend.
- C2 position compaction (`draft_position_compaction: true`). One rule for every drafter that reads target features:
  the drafter sees its rows at the positions they would have if the rows it does not see had never been in the
  sequence, in the drafter's own position scheme. Qwen3-VL uses 3-axis mRoPE and keeps image rows, so each maximal run
  of kept rows is shifted, on all three axes, to start right after the largest position of the previous kept run
  (the first run starts at 0). This is what the target's own rope index gives for the cropped sequence: text advances
  by one, an image keeps its internal (t, h, w) layout. Rows after the prompt (generated and tree rows) take the
  shift of the last run. For HiViS (all image rows pruned, text only) the same rule is arange(n); for MSD (row
  index positions) it is the drafter cache slot, so agent_return.py implements both directly.
- C3 visually conditioned rectifier (`draft_visual_rectifier: {"path", "variant": "visual"}`), as in agent_return.py:
  during the target prefill the attention mass of the last prompt row on the keys the cropped drafter cannot see
  (image / text, per target layer) is measured once; the rectifier (scripts/method/train_visual_rectifier.py
  --drafter eagle3-qwen3vl) maps it to a gate and corrects the drafter's fc output on generated rows:
      z = standardize(log(mass + 1e-4)),  g = sigmoid(W z + b),  g0 = sigmoid(w0 . z + b0)
      h' = h - [U (g * (V LayerNorm(h))) + g0 c]
The target, its context and verification are untouched: outputs stay identical to autoregressive decoding.
"""
from .qwen3vl_eagle3 import Qwen3VLEagle3Backend

IMAGE_PAD = 151655
SIGNAL_GROUPS = ('hidden_image', 'hidden_text')


def compact_positions(positions, keep):
    """positions: [3, L] integer target mRoPE positions; keep: bool [L]. Returns the compacted positions of the kept rows
    [3, n] and the shift of the last kept run (<= 0), which rows after the prompt continue with."""
    rows = keep.nonzero().flatten()
    if rows.numel() == 0:
        raise ValueError('No kept rows')
    breaks = ((rows[1:] != rows[:-1] + 1).nonzero().flatten() + 1).tolist()
    bounds = [0] + breaks + [rows.numel()]
    out, top, shift = positions[:, rows].clone(), None, 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = out[:, a:b]
        shift = (0 if top is None else top + 1) - int(seg.min())
        out[:, a:b] = seg + shift
        top = int(out[:, a:b].max())
    return out, shift


class Qwen3HiddenAttentionMass:
    """Attention mass of one target query row on key groups, per layer, for the project's Qwen3-VL layer loop
    (wraps backend._attend). Same quantity as agent_return.HiddenAttentionMass: q of the row after q_norm and its
    rotary embedding, keys of the cache up to the row, FP32 softmax, mean over heads, summed over each group."""

    def __init__(self, backend):
        self.backend, self.torch = backend, backend.torch
        self.row, self.groups, self.mass = None, None, {}
        original = backend._attend

        def attend(layer, h, cos, sin, bias, mask, index, start):
            out = original(layer, h, cos, sin, bias, mask, index, start)
            if self.row is not None and start <= self.row < start + h.shape[1]:
                self._measure(layer, h, cos, sin, index, self.row - start)
            return out
        backend._attend = attend

    def arm(self, row, groups):
        self.row, self.groups, self.mass = row, groups, {}

    def disarm(self):
        self.row = None

    def _measure(self, layer, h, cos, sin, index, local):
        torch, a = self.torch, layer.self_attn
        hd = a.head_dim
        x = layer.input_layernorm(h[:, local:local + 1])
        q = a.q_norm(a.q_proj(x).view(1, 1, -1, hd)).transpose(1, 2)  # [1, heads, 1, hd]
        c, s = cos[:, local:local + 1].unsqueeze(1), sin[:, local:local + 1].unsqueeze(1)
        q = q * c + torch.cat((-q[..., hd // 2:], q[..., :hd // 2]), dim=-1) * s
        k = self.backend.cache_storage[index][0, 0, :, :self.row + 1]  # [kv_heads, keys, hd]
        k = k.repeat_interleave(q.shape[1] // k.shape[0], dim=0)
        p = ((q[0, :, 0].float()[:, None] @ k.float().transpose(1, 2))[:, 0] * a.scaling).softmax(-1).mean(0)
        for name, m in self.groups.items():
            self.mass.setdefault(name, {})[index] = float(p[m[:self.row + 1].to(p.device)].sum(dtype=torch.float64))

    def collect(self):
        layers = len(self.backend.language.layers)
        return {g: [self.mass[g][i] for i in range(layers)] for g in self.groups}


class Qwen3VLReturnBackend(Qwen3VLEagle3Backend):
    """EAGLE-3 on Qwen3-VL: crop (C1) + position compaction (C2) + optional visual rectifier (C3)."""

    def __init__(self, config):
        if config.get('backend') != 'qwen3vl-eagle3-return':
            raise ValueError('Unsupported backend')
        if not config.get('draft_position_compaction') or not config.get('draft_turn_crop'):
            raise ValueError('qwen3vl-eagle3-return is the compacted crop; use qwen3vl-eagle3 for original positions')
        if config.get('draft_feature_rectifier') is not None:
            raise ValueError('ReTurn uses draft_visual_rectifier, not the benchmark-keyed rectifier')
        spec = config.get('draft_visual_rectifier')
        base = {k: v for k, v in config.items() if k not in ('draft_position_compaction', 'draft_visual_rectifier')}
        super().__init__(dict(base, backend='qwen3vl-eagle3'))
        self.config.update(backend=config['backend'], draft_position_compaction=True, draft_visual_rectifier=spec)
        self._compaction, self._vcr, self._gate, self._signals, self._mass = None, None, None, None, None
        if spec is not None:
            if set(spec) != {'path', 'variant'} or spec['variant'] != 'visual':
                raise ValueError('draft_visual_rectifier = {"path", "variant": "visual"}')
            torch = self.torch
            saved = torch.load(spec['path'], map_location='cpu')
            if saved.get('drafter') != 'eagle3-qwen3vl' or saved['positions'] != 'compact' \
                    or list(saved['signal_groups']) != list(SIGNAL_GROUPS):
                raise ValueError('Visual rectifier was trained for another drafter, positions or signals')
            self._vcr = {k: v.to(self.device, torch.float32) for k, v in saved['states']['visual'].items()}
            self._mass = Qwen3HiddenAttentionMass(self)

    def _prefill_custom(self, inputs, generation):
        if self._mass is None:
            return super()._prefill_custom(inputs, generation)
        from .hivis import turn_keep_mask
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

    def _visual_transform(self, h, first_row):
        """Drafter fc output of rows from cache slot first_row on; prompt slots (< kept prompt rows) stay uncorrected."""
        if first_row < self.draft.kept:
            return h
        torch, r, (g, g0) = self.torch, self._vcr, self._gate
        x = h.float()
        n = torch.nn.functional.layer_norm(x, (x.shape[-1],))
        return h - ((((n @ r['down.weight'].T) * g) @ r['up.weight'].T + g0 * r['c']).to(h.dtype))

    def _draft_tree(self, state, first):
        if not first:
            return super()._draft_tree(state, first)
        draft, crop = self.draft, self.draft.crop

        def compacted(keep):
            full = draft.prompt_positions
            rows = crop(keep)
            draft.prompt_positions, shift = compact_positions(full, keep)
            draft.delta += shift
            self._compaction = dict(shift=-shift, runs=1 + int((rows[1:] != rows[:-1] + 1).sum()))
            return rows

        draft.crop = compacted
        if self._gate is not None:
            draft.feature_transform = self._visual_transform  # begin() at prefill cleared it
        try:
            return super()._draft_tree(state, first)
        finally:
            del draft.crop  # back to the class method

    def _generate(self, request, start):
        self._compaction, self._gate, self._signals = None, None, None
        response, cycles = super()._generate(request, start)
        execution = response['metadata']['execution']
        execution['draft_position_compaction'] = True
        execution['draft_position_shift'] = self._compaction
        if self._vcr is not None:
            g, g0 = self._gate
            execution['draft_visual_rectifier'] = dict(self.config['draft_visual_rectifier'], hidden_attention=self._signals,
                                                       gate_mean=float(g.mean()), gate0=float(g0))
        return response, cycles
