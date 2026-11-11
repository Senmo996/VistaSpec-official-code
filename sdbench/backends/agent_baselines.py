"""Two more drafters for Qwen2.5-VL on long agent histories: MMSpec's EAGLE-3 head and prompt lookup (PLD).

Both reuse the bounded target path of agent_msd.py (chunked causal target prefill with one vision call per
image, tree verification on the same MMSpec target, common EOS/budget stopping), so their timings compare
directly with HiViS and MSD.

qwen-agent-eagle3 / eagle3  MMSpec's EAGLE-3 drafter (Cloudriver checkpoint). As in MMSpec training and
    inference, it reads the concatenation of the target's embedding output and the outputs of its first two
    decoder layers (hidden_states[0..2]), with the rows of image tokens set to zero, and drafts with row-index
    positions. Its first pass over the request runs in causal chunks to bound memory. The checkpoint declares
    32768 positions; longer requests extrapolate (the rotary cache extends itself) and are reported apart.
    Optional draft_turn_policy as for HiViS and MSD. The visual-history rectifier is not wired: EAGLE-3 reads
    fused early-layer features, which would need their own calibration.
qwen-agent-pld / pld  prompt lookup as in MMSpec's PLD: the last `pld_ngram` committed tokens are searched in
    the request and the output so far, latest match first; up to `pld_max_draft` following tokens form a chain
    draft. Queries or continuations that contain image tokens are skipped. Without a match the cycle verifies
    the root only, which is one autoregressive step.
"""
import json
from pathlib import Path

from .agent_msd import AgentMsdBackend
from .hivis import encode_independent_images, turn_draft_attention

IMAGE_PAD = 151655


def chunk_eagle3_prefill(draft, chunk):
    """Run the drafter's first causal pass over a long request in chunks (keys and values are per-row)."""
    original = draft.forward

    def forward(hidden_states, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                return_dict=None, std=None):
        if hidden_states.shape[1] <= chunk or past_key_values is not None:
            return original(hidden_states, input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, use_cache=use_cache, output_attentions=output_attentions)
        if not use_cache or position_ids is not None or attention_mask is not None or getattr(draft, 'tree_mask', None) is not None:
            raise ValueError('Chunked EAGLE-3 calls must be the causal first pass with caching')
        import torch
        cache, pieces = None, []
        for begin in range(0, hidden_states.shape[1], chunk):
            end = min(begin + chunk, hidden_states.shape[1])
            out, cache = original(hidden_states[:, begin:end], input_ids[:, begin:end], past_key_values=cache, use_cache=True)
            pieces.append(out)
        return torch.cat(pieces, dim=1), cache

    draft.forward = forward


def pad_drafter_image_ids(draft, pad, image_token=IMAGE_PAD):
    """As MMSpec's EAGLE-3 initialize_tree: the drafter sees the pad id instead of the image token id
    (its features at those rows are zero). The target and the turn mask still use the original ids."""
    original = draft.topK_genrate

    def topk(hidden_states, input_ids, *args, **kwargs):
        return original(hidden_states, input_ids.masked_fill(input_ids == image_token, pad), *args, **kwargs)

    draft.topK_genrate = topk


def pld_draft(ids, ngram, max_draft, image_token=IMAGE_PAD):
    """Prompt-lookup continuation for the committed ids (MMSpec PLD rule); [] when there is none."""
    if len(ids) < ngram + 1:
        return []
    query = ids[-ngram:]
    if image_token in query:
        return []
    search = ids[:-ngram]
    for start in range(len(search) - ngram, -1, -1):  # latest match first
        if search[start:start + ngram] == query:
            candidate = ids[start + ngram:start + ngram + max_draft]
            if image_token in candidate:
                continue
            return candidate
    return []


class _AgentBaseline(AgentMsdBackend):
    """Loads the shared MMSpec target through AgentMsdBackend (as its AR path), then adds its own drafter."""
    METHOD, BACKEND = None, None

    def _load_target(self, config, extra_keys):
        if config['backend'] != self.BACKEND or config['method'] != self.METHOD:
            raise ValueError(f'{self.BACKEND} supports method {self.METHOD} only')
        if config.get('draft_feature_rectifier') is not None:
            raise ValueError('The visual-history rectifier is not wired for this drafter')
        base = {k: v for k, v in config.items() if k not in extra_keys | {'draft_turn_policy', 'draft_path', 'draft_revision'}}
        base.update(backend='qwen-agent-msd', method='ar')
        AgentMsdBackend.__init__(self, base)
        self.config.update(backend=config['backend'], method=config['method'],
                           **{k: config[k] for k in extra_keys | {'draft_path', 'draft_revision'} if k in config})


class AgentEagle3Backend(_AgentBaseline):
    METHOD, BACKEND = 'eagle3', 'qwen-agent-eagle3'

    def __init__(self, config):
        policy = config.get('draft_turn_policy')
        self._load_target(config, set())
        torch = self.torch
        from method.eagle3.cnets import Model as Draft
        from method.eagle3.configs import EConfig
        from method.eagle3.spec_model import _normalize_eagle3_checkpoint_keys
        draft_path = Path(config['draft_path']).resolve()
        econfig = EConfig.from_pretrained(str(draft_path / 'config.json'))
        bias = json.loads((draft_path / 'config.json').read_text()).get('bias', True)
        draft = Draft(econfig, load_emb=True, path=str(Path(config['target_path']).resolve()), bias=bias,
                      total_tokens=self.total_token, depth=self.depth, top_k=self.top_k)
        state = torch.load(draft_path / 'pytorch_model.bin', map_location='cpu', weights_only=True)
        state.pop('weight', None)
        state = _normalize_eagle3_checkpoint_keys(state)
        own = draft.state_dict()
        bad = [k for k, v in state.items() if k in own and tuple(v.shape) != tuple(own[k].shape)]
        missing, unexpected = draft.load_state_dict(state, strict=False)
        missing = [k for k in missing if k != 'embed_tokens.weight']
        if bad or missing or unexpected:
            raise ValueError(f'EAGLE-3 checkpoint mismatch: shapes {bad}, missing {missing}, unexpected {unexpected}')
        del state
        self.draft = draft.to(device=self.device, dtype=torch.float32).eval()
        self.draft.init_tree()
        self.draft.layers = [self.draft.midlayer]  # one decoder layer, as turn_draft_attention requires
        self.model.ea_layer = self.draft
        chunk_eagle3_prefill(self.draft, self.config['prefill_chunk_size'])
        if policy is not None:
            if set(policy) != {'observations', 'replies'} or any(v is not None and (type(v) is not int or v < 0) for v in policy.values()):
                raise ValueError('draft_turn_policy must be null or {observations: int>=0|null, replies: int>=0|null}')
            turn_draft_attention(self.draft)
        self.config['draft_turn_policy'] = policy
        self._bind_three_layer_forward()
        pad_drafter_image_ids(self.draft, self.processor.tokenizer.pad_token_id or 0)

    def _bind_three_layer_forward(self):
        """Target forward that also returns concat(hidden_states[0..2]), the features EAGLE-3 was trained on."""
        torch, model = self.torch, self.model
        language, head = model._get_language_model(), self.head

        def forward(input_ids=None, inputs_embeds=None, attention_mask=None, past_key_values=None,
                    output_orig=False, position_ids=None, output_attentions=False):
            with torch.inference_mode():
                outputs = language(input_ids=input_ids if inputs_embeds is None else None, inputs_embeds=inputs_embeds,
                                   attention_mask=attention_mask, past_key_values=past_key_values, position_ids=position_ids,
                                   output_attentions=output_attentions, output_hidden_states=True)
                hs = outputs.hidden_states
                hidden = torch.cat((hs[0], hs[1], hs[2]), dim=-1)
                logits = head(outputs[0]) if output_orig else None
            return outputs, logits, hidden  # always three values; logits only when requested

        model.forward = forward
        if self.placement is not None:
            self.placement.bind_forward(model)

    def _prefill_custom(self, inputs, generation):
        """Chunked target prefill as in AgentMsdBackend, capturing the three EAGLE-3 feature layers."""
        torch, ids = self.torch, inputs['input_ids']
        self.target_decoder.tree_mask = None
        self.target_decoder.tree_mode = None
        self.draft.reset_kv()
        self.draft.reset()
        self.target.rope_deltas = None
        embeds = self.target.model.embed_tokens(ids)
        image = ids == self.target.config.image_token_id
        if inputs.get('pixel_values') is not None:
            features = encode_independent_images(self.target.visual, inputs['pixel_values'].to(self.target.visual.dtype),
                                                 inputs['image_grid_thw'])
            if int(image.sum()) != features.shape[0]:
                raise ValueError('Expanded visual tokens and image features disagree')
            embeds = embeds.masked_scatter(image.unsqueeze(-1).expand_as(embeds), features.to(embeds))
        positions, delta = self.target.get_rope_index(ids, image_grid_thw=inputs.get('image_grid_thw'),
                                                     attention_mask=inputs.get('attention_mask'))
        self.target.rope_deltas = delta
        self._allocate_cache(ids.shape[1] + generation['max_new_tokens'] + self.total_token)
        hidden = None
        chunk = self.config['prefill_chunk_size']
        for begin in range(0, ids.shape[1], chunk):
            end = min(begin + chunk, ids.shape[1])
            _, logits, h = self.model(inputs_embeds=embeds[:, begin:end], past_key_values=self.cache,
                                      position_ids=positions[..., begin:end], attention_mask=inputs['attention_mask'][:, :end],
                                      output_orig=end == ids.shape[1])
            if hidden is None:
                hidden = torch.empty((1, ids.shape[1], h.shape[-1]), dtype=h.dtype, device=h.device)
            hidden[:, begin:end].copy_(h)
        hidden[image] = 0.0  # MMSpec zeroes the features of image tokens before the drafter reads them
        root = self._suppress(logits[:, -1].clone(), generation).argmax(-1, keepdim=True)
        return {'input_ids': ids.clone(), 'root': root, 'hidden': hidden, 'embeds': embeds, 'rope_delta': delta}

    def _generate(self, request, start):
        response, cycles = super()._generate(request, start)
        execution = response['metadata']['execution']
        execution.update(draft='MMSpec EAGLE-3 (concat of target hidden_states[0..2]; image rows zeroed); chunked first draft pass',
                         msd_implementation=None, viskip=None,
                         declared_draft_positions=32768,
                         beyond_declared_positions=response['metadata']['input']['input_token_count'] > 32768)
        return response, cycles


class AgentPldBackend(_AgentBaseline):
    METHOD, BACKEND = 'pld', 'qwen-agent-pld'

    def __init__(self, config):
        if config.get('draft_turn_policy') is not None:
            raise ValueError('PLD has no drafter context to restrict')
        self._load_target(config, {'pld_ngram', 'pld_max_draft'})
        self.config.setdefault('pld_ngram', 4)
        self.config.setdefault('pld_max_draft', 10)
        if any(type(self.config[k]) is not int or self.config[k] < 1 for k in ('pld_ngram', 'pld_max_draft')):
            raise ValueError('pld_ngram and pld_max_draft must be positive integers')
        # The verifier only needs the tree budget of a chain draft plus its root.
        self.total_token, self.depth = self.config['pld_max_draft'] + 1, self.config['pld_max_draft']

    def _draft_tree(self, state, first):
        torch = self.torch
        ids = torch.cat((state['input_ids'], state['root']), dim=1)[0].tolist()
        chain = [ids[-1]] + pld_draft(ids, self.config['pld_ngram'], self.config['pld_max_draft'])
        n = len(chain)
        tokens = torch.tensor([chain], dtype=torch.long, device=self.device)
        retrieve = torch.arange(n, device=self.device)[None]
        mask = torch.tril(torch.ones((n, n), device=self.device))[None, None]
        positions = torch.arange(n, device=self.device)
        return tokens, retrieve, mask, positions

    def _generate(self, request, start):
        response, cycles = super()._generate(request, start)
        response['metadata']['execution'].update(
            draft=f"prompt lookup: last {self.config['pld_ngram']} tokens, latest match, up to {self.config['pld_max_draft']} tokens; "
                  'image-token queries and continuations skipped (MMSpec PLD rule)',
            msd_implementation=None, viskip=None)
        return response, cycles
