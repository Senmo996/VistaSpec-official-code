"""Turn-aware drafter context by cropping instead of masking (method component C1, efficient form).

`turn_draft_attention` (hivis.py) hides past turns with an additive attention mask: the drafter cache still
holds every history row, so each drafting step attends over the whole history and its cost grows with the
context. The drafters here have a single decoder layer, so a hidden row never influences a visible one;
dropping the hidden prompt rows before they reach the drafter, with every kept row at its original
position, therefore gives the same trees while the drafter only attends over the kept rows (Proposition 2;
CPU check in docs/research/issue-diagnosis.md section 2.2). The target, its context and verification are
untouched, so outputs stay identical to autoregressive decoding.

Backends (same worker options as the masked ones; draft_turn_policy is required):
- qwen-agent-rectifier-crop: HiViS drafter, optional draft_feature_rectifier (agent_rectifier.py). HiViS
  already prunes image rows this way; the turn policy is applied to the pruned rows and the same position
  ids are passed, later rows follow from the drafter's own offset.
- qwen-agent-msd-crop: MSD drafter, optional rectifier (agent_msd.py). MSD derives positions from cache
  rows, so the kept prompt rows carry their original row index and later rows are shifted by the number of
  dropped rows; image rows are handled per row by token id, so cropping whole turns keeps them intact.
The masked backends and their files stay unchanged, so their measurements remain reusable.

Optional `draft_rectifier_benchmarks` (list of calibration keys, e.g. ["balrog", "sokoban", "crafter"]): the rectifier
is applied only to requests of these benchmarks (calibration-gated component, issue-diagnosis section 3.5); other
requests run with the turn-aware context alone. Absent: the rectifier applies wherever it has parameters.
"""
from .agent_draft import benchmark_key
from .agent_msd import AgentMsdBackend, chunk_msd_prefill
from .agent_rectifier import AgentRectifierBackend
from .hivis import turn_keep_mask

IMAGE_PAD = 151655


def _require_policy(config):
    if config.get('draft_turn_policy') is None:
        raise ValueError('Cropped drafter context needs draft_turn_policy')


def _split_gate(config):
    """Remove draft_rectifier_benchmarks from the config passed upstream; validate it."""
    gate = config.get('draft_rectifier_benchmarks')
    if gate is not None and (not isinstance(gate, list) or not gate or not all(isinstance(b, str) for b in gate)
                             or config.get('draft_feature_rectifier') is None):
        raise ValueError('draft_rectifier_benchmarks must be a non-empty list of benchmark keys next to draft_feature_rectifier')
    return {k: v for k, v in config.items() if k != 'draft_rectifier_benchmarks'}, gate


def _gated_generate(backend, parent, request, start):
    """Run parent._generate with the rectifier switched off for benchmarks outside the gate."""
    gate = backend.config.get('draft_rectifier_benchmarks')
    off = gate is not None and backend._rectifier is not None and benchmark_key(request) not in gate
    saved = backend._rectifier
    if off:
        backend._rectifier, backend._context = None, None
    try:
        response, cycles = parent._generate(backend, request, start)
    finally:
        backend._rectifier = saved
    execution = response['metadata']['execution']
    execution['draft_turn_context'] = 'crop'
    if gate is not None:
        execution['draft_rectifier_gate'] = dict(benchmarks=gate, resolved_benchmark=benchmark_key(request), applied=not off)
    return response, cycles


class AgentRectifierCropBackend(AgentRectifierBackend):
    def __init__(self, config):
        _require_policy(config)
        config, gate = _split_gate(config)
        super().__init__(dict(config, backend='qwen-agent-rectifier'))
        self.config.update(backend=config['backend'], draft_rectifier_benchmarks=gate)
        if self.config.get('cross_turn_cache'):
            raise ValueError('Cropped drafter context excludes cross_turn_cache')

    def _draft_tree(self, state, first):
        if not first:
            return super()._draft_tree(state, first)
        torch, ids = self.torch, state['input_ids']
        draft_ids, embeds, hidden, positions = self.utils.prune_image_tokens(
            ids, state['embeds'], state['hidden'], text_position_ids=torch.arange(ids.shape[1], device=ids.device)[None],
            image_token_id=IMAGE_PAD)
        keep = turn_keep_mask(draft_ids[0].tolist(), **self.config['draft_turn_policy'])
        rows = torch.tensor(keep, dtype=torch.bool, device=self.device).nonzero().flatten()
        # Row r of the drafter = (target feature r, token r + 1 and its embedding); upstream drops the first id and
        # embedding inside topK_genrate, so select rows after that shift and put a placeholder first entry back.
        next_ids = torch.cat((draft_ids[:, 1:], state['root']), dim=1)[:, rows]
        next_embeds = torch.cat((embeds[:, 1:], self.draft.embed_tokens(state['root']).to(embeds.dtype)), dim=1)[:, rows]
        ids = torch.cat((draft_ids[:, :1], next_ids), dim=1)  # ends with the root (the last prompt row is always kept)
        self.draft.turn_keep = self.draft.turn_bias = None  # no mask: hidden rows are absent
        state['draft_input_ids'] = ids[:, :-1]  # later cycles append committed tokens, as for the full pruned prefix
        state['draft_turn_visible'] = dict(prompt=len(keep), visible=sum(keep), context='crop')
        tree = self.draft.topK_genrate(hidden[:, rows], ids, self.head, None,
                                       input_embeds=torch.cat((embeds[:, :1], next_embeds), dim=1),
                                       position_ids=positions[:, rows])
        state['draft_synced_target_length'] = state['input_ids'].shape[1]
        return tree

    def _generate(self, request, start):
        return _gated_generate(self, AgentRectifierBackend, request, start)


class AgentMsdCropBackend(AgentMsdBackend):
    def __init__(self, config):
        _require_policy(config)
        config, gate = _split_gate(config)
        super().__init__(dict(config, backend='qwen-agent-msd'))
        self.config.update(backend=config['backend'], draft_rectifier_benchmarks=gate)
        self._crop = None
        # Position ids go below the chunked prefill: drop the chunk wrapper, add the position map, re-chunk.
        del self.draft.forward
        self._map_positions()
        chunk_msd_prefill(self.draft, self.config['prefill_chunk_size'])

    def _map_positions(self):
        draft, original, torch = self.draft, self.draft.forward, self.torch

        def forward(hidden_states, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
            crop = self._crop
            if crop is not None:
                if position_ids is None:  # committed rows: cache slot -> original row index
                    past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
                    slots = torch.arange(past, past + hidden_states.shape[1], device=hidden_states.device)
                    kept = crop['rows']
                    position_ids = torch.where(slots < kept.numel(), kept[slots.clamp(max=kept.numel() - 1)],
                                               slots + crop['dropped'])[None]
                elif crop['first_tree']:  # tree rows of the first proposal: upstream counts only the kept rows
                    position_ids = position_ids + crop['dropped']
            return original(hidden_states, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, **kwargs)

        draft.forward = forward

    def _draft_tree(self, state, first):
        if not first:
            return super()._draft_tree(state, first)
        torch = self.torch
        full = torch.cat((state['input_ids'], state['root']), dim=1)
        keep = turn_keep_mask(state['input_ids'][0].tolist(), **self.config['draft_turn_policy'])
        rows = torch.tensor(keep, dtype=torch.bool, device=self.device).nonzero().flatten()
        # Row r of the drafter = (target feature r, token r + 1); upstream drops the first id and shifts embeddings.
        shifted = torch.cat((state['embeds'][:, 1:], self.draft.embed_tokens(state['root']).to(state['embeds'].dtype)), dim=1)[:, rows]
        ids = torch.cat((full[:, :1], full[:, 1:][:, rows]), dim=1)
        embeds = torch.cat((state['embeds'][:, :1], shifted[:, :-1]), dim=1)
        self.draft.turn_keep = self.draft.turn_bias = None
        self._crop = dict(rows=rows, dropped=len(keep) - int(rows.numel()), first_tree=True)
        state['draft_turn_visible'] = dict(prompt=len(keep), visible=sum(keep), context='crop')
        try:
            return self.draft.topK_genrate(state['hidden'][:, rows], ids, self.head, None, inputs_embeds=embeds)
        finally:
            self._crop['first_tree'] = False

    def _generate(self, request, start):
        self._crop = None
        return _gated_generate(self, AgentMsdBackend, request, start)
