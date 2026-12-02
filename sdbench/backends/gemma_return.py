"""ReTurn drafter context (C1 + C2) for the upstream DeepSpec EAGLE-3 and DFlash drafters on Gemma 4
(docs/research/agent-sd-method.md section 5; small-sample check in docs/research/gemma-agent-sd-check.md).

- C1 turn-aware crop: the drafter keeps only the system/prefix segments, the most recent `observations` user turns,
  the most recent `replies` model turns, and the current user turn with the generation prompt. Dropped rows are
  removed from the drafter's context (not masked); the target and its cache are untouched.
- C2 position compaction: Gemma uses 1-D positions, so the kept rows take positions 0..n-1 and every row after the
  prompt is shifted down by the number of dropped rows -- the positions the rows would have if the dropped rows had
  never been in the sequence.
- C3 visual-gated rectifier (docs/research/gemma-agent-sd-check.md section 9): the projected context feature of every
  generated row is corrected, h' = h - [U(g * V LN(h)) + g0 c], gated by the target's attention mass on the dropped
  image / text rows (GemmaHiddenAttentionMass, full-attention layers only). EAGLE-3 corrects the fc output, DFlash the
  hidden_norm(fc(.)) output; prompt rows are never corrected.
Verification is unchanged, so outputs equal AR decoding up to the numerics of the target forward.
"""
from types import SimpleNamespace

TURN_START = 105  # <|turn>
ROLE_TOKENS = {2364: 'user', 4368: 'assistant', 9731: 'system'}  # 'user', 'model', 'system' after <|turn>
IMAGE_TOKEN = 258880
SIGNAL_GROUPS = ('hidden_image', 'hidden_text')


def gemma_turn_segments(ids):
    """Split Gemma chat-template ids into (role, start, end) segments, each starting at <|turn>."""
    starts = [i for i, t in enumerate(ids) if t == TURN_START]
    segments = [('prefix', 0, starts[0])] if starts and starts[0] > 0 else []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(ids)
        segments.append((ROLE_TOKENS.get(ids[s + 1], 'other') if s + 1 < len(ids) else 'other', s, end))
    return segments


def gemma_turn_keep(ids, observations=None, replies=None):
    """Drafter-visible prompt rows under the turn policy (same rule as hivis.turn_keep_mask, Gemma turn markers)."""
    segments = gemma_turn_segments(ids)
    users = [i for i, (role, _, _) in enumerate(segments) if role == 'user']
    if not users:
        raise ValueError('Turn-aware draft context needs a user turn')
    current = users[-1]
    past = {'user': users[:-1], 'assistant': [i for i, (r, _, _) in enumerate(segments) if r == 'assistant' and i < current]}
    keep_index = {i for i, (r, _, _) in enumerate(segments) if r not in ('user', 'assistant')}
    keep_index |= set(range(current, len(segments)))
    for role, limit in (('user', observations), ('assistant', replies)):
        if limit is None:
            keep_index |= set(past[role])
        elif limit > 0:
            keep_index |= set(past[role][-limit:])
    keep = [False] * len(ids)
    for i in keep_index:
        _, s, e = segments[i]
        keep[s:e] = [True] * (e - s)
    return keep


class ReturnContextMixin:
    """Holds the kept prompt rows of the current request (set by GemmaBackend.generate before decoding)."""
    rows = None

    def set_keep(self, keep, torch, device, ids=None):
        self.rows = torch.tensor([i for i, k in enumerate(keep) if k], device=device, dtype=torch.long)
        self.dropped = len(keep) - int(self.rows.numel())
        return dict(prompt_rows=len(keep), kept_rows=int(self.rows.numel()), dropped_rows=self.dropped)


def signal_groups(torch, ids, keep):
    """Key groups of the gate signal: dropped image rows and dropped other rows of the prompt."""
    ids = torch.as_tensor(ids)
    keep = torch.as_tensor(keep, dtype=torch.bool, device=ids.device)
    image = ids == IMAGE_TOKEN
    return dict(hidden_image=image & ~keep, hidden_text=~image & ~keep)


class GemmaHiddenAttentionMass:
    """Attention mass of the last prompt row on key groups, per full-attention layer, during the Gemma 4 prefill.

    Wraps the 'sdpa' attention function of transformers (no-op unless armed). In the prefill call of a full-attention
    text layer the query of the last prompt row (after q_norm and rotary embedding, as SDPA receives it) is scored
    against all prompt keys: FP32 softmax with the module scaling (no attention softcapping in Gemma 4), mean over
    heads, summed per group. Sliding-window layers see only the last 1024 rows and are skipped."""

    def __init__(self, torch):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.torch, self.mapping = torch, ALL_ATTENTION_FUNCTIONS._global_mapping
        self.original = self.mapping['sdpa']
        self.length, self.groups, self.mass = None, None, {}

        def attend(module, query, key, value, attention_mask, **kwargs):
            if (self.length is not None and getattr(module, 'is_sliding', True) is False
                    and query.shape[2] == self.length and key.shape[2] == self.length):
                self._measure(module, query, key)
            return self.original(module, query, key, value, attention_mask, **kwargs)
        self.attend = attend

    def install(self):
        if self.mapping['sdpa'] is not self.attend:
            if self.mapping['sdpa'] is not self.original:
                raise RuntimeError('sdpa attention is already wrapped')
            self.mapping['sdpa'] = self.attend
        return self

    def uninstall(self):
        if self.mapping['sdpa'] is self.attend:
            self.mapping['sdpa'] = self.original

    def arm(self, length, groups):
        self.length, self.groups, self.mass = int(length), groups, {}

    def disarm(self):
        self.length, self.groups = None, None

    def _measure(self, module, query, key):
        torch = self.torch
        k = key[0].float()  # [kv_heads, keys, hd]; query heads grouped by kv head, no key copies
        q = query[0, :, -1].float().view(k.shape[0], -1, k.shape[-1])  # [kv_heads, group, hd]
        p = ((q @ k.transpose(1, 2)) * module.scaling).softmax(-1).flatten(0, 1).mean(0)
        for name, m in self.groups.items():
            self.mass.setdefault(name, {})[module.layer_idx] = float(p[m.to(p.device)].sum(dtype=torch.float64))

    def collect(self):
        layers = sorted(next(iter(self.mass.values()))) if self.mass else []
        if not layers:
            raise RuntimeError('no full-attention prefill was measured')
        return {g: [self.mass[g][i] for i in layers] for g in SIGNAL_GROUPS}, layers


def build_rectifier(torch, hidden, signals, rank):
    """Same parameterisation (and state-dict names) as train_visual_rectifier.VisualRectifier."""

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down = torch.nn.Linear(hidden, rank, bias=False)
            self.up = torch.nn.Linear(rank, hidden, bias=False)
            torch.nn.init.zeros_(self.up.weight)
            self.gate = torch.nn.Linear(signals, rank)
            self.gate0 = torch.nn.Linear(signals, 1)
            for m in (self.gate, self.gate0):
                torch.nn.init.zeros_(m.weight)
                torch.nn.init.zeros_(m.bias)
            self.c = torch.nn.Parameter(torch.zeros(hidden))
            self.register_buffer('mean', torch.zeros(signals))
            self.register_buffer('std', torch.ones(signals))

        def forward(self, h, s):
            z = (s - self.mean) / self.std
            g = torch.sigmoid(self.gate(z))
            g0 = torch.sigmoid(self.gate0(z))
            n = torch.nn.functional.layer_norm(h, (h.shape[-1],))
            return self.up(g * self.down(n)) + g0 * self.c
    return Net()


def signal_vector(torch, signals):
    """log(mass + 1e-4) of the hidden image and hidden text groups, layer by layer (the rectifier input s)."""
    s = torch.cat([torch.tensor(signals[g], dtype=torch.float64) for g in SIGNAL_GROUPS])
    return torch.log(s + 1e-4).float()


def load_rectifier(torch, path, device):
    saved = torch.load(path, map_location='cpu')
    net = build_rectifier(torch, saved['hidden'], saved['signals'], saved['rank'])
    net.load_state_dict(saved['state'])
    return net.to(device).eval(), saved


def dflash_backbone(model, *, noise_embedding, context, position_ids, attention_mask=None, past_key_values=None,
                    use_cache=False, is_causal=False):
    """DSpark _forward_backbone with the context already projected (hidden_norm(fc(.)), possibly rectified)."""
    hidden = noise_embedding
    position_embeddings = model.rotary_emb(hidden, position_ids, layer_type='full_attention')
    for layer in model.layers:
        hidden = layer(hidden_states=hidden, target_hidden_states=context, attention_mask=attention_mask,
                       position_ids=position_ids, past_key_value=past_key_values, use_cache=use_cache,
                       position_embeddings=position_embeddings, is_causal=is_causal)
    return model.norm(hidden)


class RectifierMixin:
    """C3 state of a ReTurn proposer: the rectifier and the per-request signal measured during the prefill."""
    rectifier = None
    mass = None

    def set_keep(self, keep, torch, device, ids=None):
        info = super().set_keep(keep, torch, device)
        if self.rectifier is not None:
            if ids is None:
                raise ValueError('C3 needs the prompt ids to build the signal groups')
            self.mass.arm(len(keep), signal_groups(torch, torch.as_tensor(ids, device=device), keep))
        return info

    def _signal(self, device):
        import torch
        signals, layers = self.mass.collect()
        self.mass.disarm()
        if layers != self.signal_layers:
            raise ValueError(f'signal layers {layers} differ from the rectifier {self.signal_layers}')
        self.last_signals = signals
        return signal_vector(torch, signals).to(device)[None]

    def _rectify(self, h, s):
        """Corrected generated-row features in the drafter dtype (rectifier in FP32)."""
        return (h.float() - self.rectifier(h.float(), s)).to(h.dtype)


def make_return_eagle3(base_cls):
    import torch
    from transformers import DynamicCache
    from deepspec.modeling.eagle3.common import extract_eagle3_context_feature

    class ReturnEagle3(ReturnContextMixin, base_cls):
        def _init_context(self, *, initial_output, output_ids, position_ids, num_input_tokens):
            """Upstream prefill of the draft cache on the kept rows only; feature i stays paired with token i + 1."""
            rows = self.rows
            if rows is None or int(rows[-1]) != num_input_tokens - 1:
                raise ValueError('ReTurn keep rows were not set for this request')
            target_hidden = extract_eagle3_context_feature(
                initial_output.hidden_states, self.draft_model.target_layer_ids)[:, rows]
            shifted = torch.cat([output_ids[:, 1:num_input_tokens],
                                 output_ids[:, num_input_tokens:num_input_tokens + 1]], dim=1)[:, rows]
            draft_cache = DynamicCache()
            draft_hidden = self.draft_model.extend_draft_cache(
                hidden_states=target_hidden, input_ids=shifted,
                position_ids=position_ids[:, :rows.numel()], past_key_values=draft_cache)
            # _propose/_update index this table with absolute rows (start, current_pos >= prompt length):
            # every later row moves down by the number of dropped rows (C2).
            return SimpleNamespace(draft_cache=draft_cache, draft_hidden=draft_hidden,
                                   position_ids=position_ids - self.dropped,
                                   current_pos=num_input_tokens, cache_len_before=0)

    return ReturnEagle3


def make_return_dflash(base_cls):
    import torch
    from transformers import DynamicCache
    from deepspec.modeling.dspark.common import extract_context_feature
    from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block, build_dspark_proposal

    class ReturnDFlash(ReturnContextMixin, base_cls):
        def _init_context(self, *, initial_output, num_input_tokens, **kwargs):
            rows = self.rows
            if rows is None or int(rows[-1]) != num_input_tokens - 1:
                raise ValueError('ReTurn keep rows were not set for this request')
            return SimpleNamespace(
                past_key_values_draft=DynamicCache(), dropped=self.dropped,
                target_hidden_states=extract_context_feature(
                    initial_output.hidden_states, self.draft_model.target_layer_ids)[:, rows])

        def _propose(self, *, context, output_ids, position_ids, start, stop_token_ids=None):
            """Upstream proposal; the draft cache holds kept rows only, so its row index (and with the contiguous
            position table, its position) is the absolute row minus the dropped rows (C1 + C2)."""
            model = self.draft_model
            draft_input_ids = torch.full((output_ids.size(0), self.max_proposal_tokens), int(model.mask_token_id),
                                         dtype=torch.long, device=output_ids.device)
            draft_input_ids[:, 0] = output_ids[:, start]
            block_hidden = forward_dspark_draft_block(
                model, draft_input_ids=draft_input_ids, position_ids=position_ids,
                past_key_values_draft=context.past_key_values_draft,
                target_hidden_states=context.target_hidden_states,
                start=start - context.dropped, block_size=self.max_proposal_tokens)
            return build_dspark_proposal(
                model=model, draft_input_ids=draft_input_ids, block_hidden=block_hidden,
                block_size=self.max_proposal_tokens, temperature=float(self.args.temperature),
                confidence_threshold=float(self.args.confidence_threshold))

    return ReturnDFlash


def make_c3_eagle3(base_cls):
    """ReTurn C1 + C2 + C3 for EAGLE-3: generated rows enter the draft cache with the rectified fc output."""
    from deepspec.modeling.eagle3.common import extract_eagle3_context_feature
    Return = make_return_eagle3(base_cls)

    class C3Eagle3(RectifierMixin, Return):
        def _init_context(self, **kwargs):
            context = super()._init_context(**kwargs)
            context.signal = self._signal(kwargs['output_ids'].device)
            return context

        def _update(self, context, verification):
            """Upstream _update; the committed (generated) rows' projected features are rectified first."""
            committed_length = int(verification.committed_tokens.shape[1])
            context.draft_cache.crop(int(context.cache_len_before))
            committed = extract_eagle3_context_feature(
                verification.target_output.hidden_states, self.draft_model.target_layer_ids)[:, :committed_length, :]
            hidden = self._rectify(self.draft_model.project_hidden_states(committed), context.signal)
            context.draft_hidden = self.draft_model.extend_draft_cache(
                hidden_states=hidden, input_ids=verification.committed_tokens,
                position_ids=context.position_ids[:, context.current_pos:context.current_pos + committed_length],
                past_key_values=context.draft_cache)
            context.current_pos += committed_length

    return C3Eagle3


def make_c3_dflash(base_cls):
    """ReTurn C1 + C2 + C3 for DFlash: the context features are projected (hidden_norm(fc(.))) before they reach the
    drafter, and the generated rows' projections are rectified."""
    from deepspec.modeling.dspark.common import extract_context_feature
    from deepspec.eval.dspark.draft_ops import build_dspark_proposal
    Return = make_return_dflash(base_cls)

    class C3DFlash(RectifierMixin, Return):
        def _init_context(self, *, initial_output, num_input_tokens, **kwargs):
            context = super()._init_context(initial_output=initial_output, num_input_tokens=num_input_tokens, **kwargs)
            m = self.draft_model
            context.target_hidden_states = m.hidden_norm(m.fc(context.target_hidden_states))
            context.signal = self._signal(context.target_hidden_states.device)
            return context

        def _update(self, context, verification):
            m = self.draft_model
            raw = extract_context_feature(verification.target_output.hidden_states, m.target_layer_ids)[
                :, :verification.accepted_draft_tokens + 1, :]
            context.target_hidden_states = self._rectify(m.hidden_norm(m.fc(raw)), context.signal)

        def _propose(self, *, context, output_ids, position_ids, start, stop_token_ids=None):
            """ReturnDFlash._propose with forward_dspark_draft_block inlined on the projected context."""
            import torch
            model = self.draft_model
            block = self.max_proposal_tokens
            draft_input_ids = torch.full((output_ids.size(0), block), int(model.mask_token_id),
                                         dtype=torch.long, device=output_ids.device)
            draft_input_ids[:, 0] = output_ids[:, start]
            row = start - context.dropped
            cache = context.past_key_values_draft
            block_hidden = dflash_backbone(
                model, noise_embedding=model.embed_tokens(draft_input_ids), context=context.target_hidden_states,
                position_ids=position_ids[:, cache.get_seq_length():row + block], past_key_values=cache,
                use_cache=True, is_causal=False)
            cache.crop(row)
            return build_dspark_proposal(
                model=model, draft_input_ids=draft_input_ids, block_hidden=block_hidden, block_size=block,
                temperature=float(self.args.temperature), confidence_threshold=float(self.args.confidence_threshold))

    return C3DFlash
