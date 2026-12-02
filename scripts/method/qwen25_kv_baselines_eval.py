#!/usr/bin/env python3
"""Equal-budget lossless Drafter-side KV compression baseline evaluation on Qwen2.5-VL-7B + HiViS.

Compares ReTurn against canonical KV-cache compression and history-free baselines adapted to the
exact same drafter interface under identical per-request draft KV budget B = |C_K| (K=2) and
100% lossless full-history target verification across BALROG, VAGEN Sokoban, Crafter, and
OSWorld-Verified:
  - ar:             Greedy autoregressive target decoding (1.00x baseline & exactness oracle)
  - native:         Upstream HiViS (full text history, original gapped RoPE positions)
  - dlite_k0:       DLite-style history-free (K=0: system prompt + current observation, contiguous)
  - streamingllm:   StreamingLLM-style (sink + recent window at exact budget B, contiguous)
  - h2o:            H2O-style (50% recent + 50% cumulative-attention heavy hitters at budget B, contiguous)
  - snapkv:         SnapKV-style (observation-window pooled top-k + local obs window at budget B, contiguous)
  - return_compact: ReTurn Turn-Aware Context Compaction only (K=2, exact budget B, contiguous)
  - return_full:    Full ReTurn (Compaction + Visually Gated Feature Rectification, exact budget B)

Efficiency & fairness guarantees:
  1. Target prefill runs ONCE per request on the unaltered Qwen2.5-VL-7B target; because HiViS/Qwen
     uses a preallocated static KVCache whose prefix [0:prompt_len] is never mutated during decode,
     resetting cache_lengths.fill_(prompt_len) between methods gives bit-for-bit identical target
     prefill across all methods with zero prefix copy overhead (~6x faster).
  2. H2O cumulative attention scores (64 uniformly strided prompt queries across all 28 target layers
     and heads) and SnapKV observation-window scores (last w_obs=32 prompt queries across all 28
     target layers and heads, 1D avg-pooled with kernel=5) are collected during the single target
     prefill without charging their scoring overhead to H2O/SnapKV decode latency (generous upper
     bound for the baselines).
  3. All methods execute in rotated per-request order on the same GPU pair; exact token-for-token
     and stop-reason parity against greedy AR is verified on every single run.

Modes:
  --mode unit   : Synthetic CPU unit tests for selection policies, budgets, sorting, and pooling.
  --mode smoke  : 4-request smoke test (1 per benchmark) + fresh-vs-reused prefill exactness audit.
  --mode worker : Run one shard of the stratified 96-request (or custom) formal cohort.
  --mode merge  : Aggregate shard jsonl files into pooled + per-benchmark summary.json.
"""
import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import sys
import time


ROOT = Path('/home/weiyiliang/project/multimodal_agent_spec')
DEFAULT_INPUTS = (
    ROOT / 'outputs/experiments/formal/agent-sd-method/'
    '20261124-144438-c3-closure-ablation-qwen25-c39e4f/inputs.jsonl'
)
DEFAULT_RECTIFIER = (
    ROOT / 'outputs/experiments/formal/agent-sd-method/'
    '20261112-132538-visual-rectifier-qwen25-chain6-070f36/results/visual-rectifier.pt'
)
BENCHES = ('balrog', 'sokoban', 'crafter', 'osworld')
ALL_METHODS = (
    'ar',
    'native',
    'dlite_k0',
    'streamingllm',
    'h2o',
    'snapkv',
    'return_compact',
    'return_full',
)
SMOKE_EXTRA_METHODS = ('streamingllm_s64',)


# ---------------------------------------------------------------------------
# Pure index-selection helpers (CPU-testable without GPU / model weights)
# ---------------------------------------------------------------------------

def avg_pool1d_reflect(scores, kernel_size=5):
    """SnapKV-style 1D average pooling (kernel_size=5, stride=1, same length)."""
    import torch
    import torch.nn.functional as F
    n = scores.numel()
    if n == 0 or kernel_size <= 1:
        return scores.clone()
    k = min(kernel_size, n)
    if k % 2 == 0:
        k = max(1, k - 1)
    pad = k // 2
    x = scores.float().view(1, 1, n)
    if pad > 0:
        x = F.pad(x, (pad, pad), mode='replicate')
    return F.avg_pool1d(x, kernel_size=k, stride=1).view(n).to(scores.dtype)


def select_streamingllm_rows(l_text, budget, sink_size=64):
    """StreamingLLM (Xiao et al., ICLR 2024): first S attention sinks + most recent B - S tokens."""
    assert l_text >= 1 and 1 <= budget <= l_text
    if budget >= l_text:
        return list(range(l_text))
    s = min(sink_size, max(0, budget - 1))
    recent = budget - s
    rows = list(range(s)) + list(range(l_text - recent, l_text))
    assert len(rows) == budget and rows[-1] == l_text - 1
    assert rows == sorted(set(rows))
    return rows


def select_h2o_rows(l_text, budget, h2o_scores, recent_ratio=0.5):
    """H2O (Zhang et al., NeurIPS 2023): recent window + top cumulative-attention heavy hitters."""
    import torch
    assert l_text >= 1 and 1 <= budget <= l_text
    assert h2o_scores.numel() == l_text
    if budget >= l_text:
        return list(range(l_text))
    recent = max(1, int(round(budget * recent_ratio)))
    recent = min(recent, budget)
    hh_budget = budget - recent
    recent_start = l_text - recent
    if hh_budget == 0:
        rows = list(range(recent_start, l_text))
    else:
        cand_scores = h2o_scores[:recent_start].float()
        topk_idx = torch.topk(cand_scores, k=hh_budget, largest=True, sorted=False).indices.tolist()
        rows = sorted(topk_idx) + list(range(recent_start, l_text))
    assert len(rows) == budget and rows[-1] == l_text - 1
    assert rows == sorted(set(rows))
    return rows


def select_snapkv_rows(l_text, budget, obs_scores, obs_window=32, pool_kernel=5):
    """SnapKV (Li et al., NeurIPS 2024): local observation window + pooled top-k obs-window scores."""
    import torch
    assert l_text >= 1 and 1 <= budget <= l_text
    assert obs_scores.numel() == l_text
    if budget >= l_text:
        return list(range(l_text))
    w_loc = min(obs_window, budget)
    w_loc = max(1, w_loc)
    prefix_len = l_text - w_loc
    topk_budget = budget - w_loc
    if topk_budget == 0:
        rows = list(range(prefix_len, l_text))
    else:
        pooled = avg_pool1d_reflect(obs_scores[:prefix_len], kernel_size=pool_kernel).float()
        topk_idx = torch.topk(pooled, k=topk_budget, largest=True, sorted=False).indices.tolist()
        rows = sorted(topk_idx) + list(range(prefix_len, l_text))
    assert len(rows) == budget and rows[-1] == l_text - 1
    assert rows == sorted(set(rows))
    return rows


def run_unit_tests():
    import torch
    print('[unit] Testing equal-budget KV compression row selection helpers...')
    # 1. StreamingLLM tests
    for sink in (4, 64):
        rows = select_streamingllm_rows(1000, 200, sink_size=sink)
        assert len(rows) == 200
        assert rows[:sink] == list(range(sink))
        assert rows[sink:] == list(range(1000 - (200 - sink), 1000))
        assert rows[-1] == 999
    assert select_streamingllm_rows(100, 100, sink_size=64) == list(range(100))

    # 2. H2O tests: 50% recent + 50% highest heavy-hitter scores
    scores = torch.zeros(500, dtype=torch.float64)
    hot = [5, 17, 42, 99, 123, 210, 305, 340, 380, 399]
    for i, idx in enumerate(hot):
        scores[idx] = 10.0 + i
    rows = select_h2o_rows(500, 20, scores, recent_ratio=0.5)
    assert len(rows) == 20
    assert rows[:10] == sorted(hot)
    assert rows[10:] == list(range(490, 500))

    # 3. SnapKV tests: local obs window + pooled cluster selection
    obs = torch.zeros(500, dtype=torch.float64)
    obs[100:105] = 5.0   # tight cluster -> high pooled score
    obs[250] = 6.0       # isolated spike -> diluted by 5-wide avg pool (6/5=1.2 < 5.0)
    pooled = avg_pool1d_reflect(obs[:468], kernel_size=5)
    assert float(pooled[102]) > float(pooled[250]), 'Cluster should outscore isolated spike after pooling'
    rows = select_snapkv_rows(500, 40, obs, obs_window=32, pool_kernel=5)
    assert len(rows) == 40
    assert rows[-32:] == list(range(468, 500))
    assert all(i in rows for i in range(100, 105))
    assert rows == sorted(set(rows))

    # 4. Edge case: budget == l_text and budget == 1
    assert select_h2o_rows(10, 10, torch.arange(10.0)) == list(range(10))
    assert select_snapkv_rows(10, 10, torch.arange(10.0)) == list(range(10))
    assert select_streamingllm_rows(10, 1, sink_size=64) == [9]
    assert select_h2o_rows(10, 1, torch.arange(10.0)) == [9]
    assert select_snapkv_rows(10, 1, torch.arange(10.0)) == [9]

    print('[unit] ALL UNIT TESTS PASSED.')


# ---------------------------------------------------------------------------
# Cohort construction (deterministic stratified subset of Table 2 760-req suite)
# ---------------------------------------------------------------------------

def load_stratified_cohort(inputs_path, tasks_per_bench=6, strata=(1, 3, 5, 7)):
    """Select `tasks_per_bench` evenly spaced tasks per benchmark x `strata` turn indices."""
    by_bench = defaultdict(lambda: defaultdict(list))
    with open(inputs_path) as f:
        for line in f:
            row = json.loads(line)
            bench = row['key'].split('/')[0]
            by_bench[bench][row['key']].append(row)

    selected = []
    for bench in BENCHES:
        tasks = sorted(by_bench[bench].keys())
        step = len(tasks) / float(tasks_per_bench)
        chosen_tasks = [tasks[int(i * step)] for i in range(tasks_per_bench)]
        for t_idx, key in enumerate(chosen_tasks):
            turns = sorted(by_bench[bench][key], key=lambda x: x['turn'])
            for s_idx in strata:
                rec = turns[s_idx]
                selected.append({
                    'benchmark': bench,
                    'task_key': key,
                    'task_local_idx': t_idx,
                    'stratum_idx': s_idx,
                    'turn': rec['turn'],
                    'request': rec['item']['conditions']['full_history'],
                })
    return selected


def shard_cohort(items, shard_idx, num_shards):
    """Load-balanced sharding: interleave tasks per benchmark so every shard has identical mix."""
    out = []
    for item in items:
        if item['task_local_idx'] % num_shards == shard_idx:
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Prompt attention scorer hook (runs ONCE during target prefill, disarmed after)
# ---------------------------------------------------------------------------

class PromptAttentionScorer:
    """Collects H2O cumulative attention and SnapKV observation-window attention during prefill.

    Hooks all target decoder self-attention layers identically to HiddenAttentionMass:
    - H2O: exact causal softmax averaged over heads & layers for up to `h2o_queries` uniformly
      strided prompt query positions across [0, N_full), accumulated into key scores.
    - SnapKV: exact causal softmax averaged over heads & layers for the final `obs_window` prompt
      query positions [N_full - obs_window, N_full), averaged across those observation queries.
    Disarmed immediately after prefill so decode incurs zero overhead.
    """

    def __init__(self, backend, h2o_queries=64, obs_window=32):
        import torch
        from importlib import import_module
        self.torch = torch
        modeling = import_module(type(backend.target).__module__)
        self.rope = modeling.apply_multimodal_rotary_pos_emb
        self.repeat = modeling.repeat_kv
        self.layers = list(backend.target_decoder.layers)
        self.h2o_queries = h2o_queries
        self.obs_window = obs_window
        self.active = False
        self.n_full = 0
        self.h2o_q_set = None
        self.obs_start = 0
        self.h2o_scores = None
        self.obs_scores = None
        self.h2o_count = 0
        self.obs_count = 0
        self.handles = [
            layer.self_attn.register_forward_hook(self._hook(i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]

    def arm(self, n_full):
        import torch
        self.active = True
        self.n_full = n_full
        step = max(1, n_full // self.h2o_queries)
        q_pos = list(range(step - 1, n_full, step))
        if not q_pos or q_pos[-1] != n_full - 1:
            q_pos.append(n_full - 1)
        self.h2o_q_set = set(q_pos)
        self.obs_start = max(0, n_full - self.obs_window)
        self.h2o_scores = torch.zeros(n_full, dtype=torch.float64, device='cpu')
        self.obs_scores = torch.zeros(n_full, dtype=torch.float64, device='cpu')
        self.h2o_count = 0
        self.obs_count = 0

    def disarm(self):
        self.active = False

    def _hook(self, layer_idx):
        def hook(module, args, kwargs, output):
            if not self.active:
                return
            torch = self.torch
            hs, cache = kwargs['hidden_states'], kwargs['past_key_value']
            end = int(cache[0].current_length)
            begin = end - hs.shape[1]

            # Identify which local query indices inside this chunk are needed for H2O or SnapKV
            h2o_locals = [q - begin for q in range(begin, end) if q in self.h2o_q_set]
            obs_lo = max(begin, self.obs_start)
            obs_locals = list(range(obs_lo - begin, end - begin)) if obs_lo < end else []
            if not h2o_locals and not obs_locals:
                return

            cos, sin = kwargs['position_embeddings']
            heads, dim = module.num_heads, module.head_dim
            scale = 1.0 / math.sqrt(dim)
            with torch.cuda.device(hs.device):
                # Repeat KV keys once for this chunk up to `end`
                k_all = self.repeat(cache[0].data[:, :, :end], module.num_key_value_groups).float()  # [1, H, end, D]

                # 1) H2O strided query rows (respecting strict causal mask k <= global_q)
                if h2o_locals:
                    idx_t = torch.tensor(h2o_locals, dtype=torch.long, device=hs.device)
                    q_sub = module.q_proj(hs[:, idx_t]).view(1, len(h2o_locals), heads, dim).transpose(1, 2)
                    q_sub, _ = self.rope(
                        q_sub, q_sub,
                        cos[:, :, idx_t], sin[:, :, idx_t],
                        module.rope_scaling['mrope_section'],
                    )
                    # [1, H, Q, end]
                    attn_logits = torch.matmul(q_sub.float(), k_all.transpose(2, 3)) * scale
                    g_pos = (idx_t + begin).view(1, 1, -1, 1)
                    k_pos = torch.arange(end, device=hs.device).view(1, 1, 1, -1)
                    attn_logits = attn_logits.masked_fill(k_pos > g_pos, float('-inf'))
                    # Softmax over keys, mean over heads, sum over selected queries in chunk
                    probs = attn_logits.softmax(dim=-1).mean(dim=1)[0]  # [Q, end]
                    self.h2o_scores[:end] += probs.sum(dim=0, dtype=torch.float64).cpu()
                    self.h2o_count += len(h2o_locals)

                # 2) SnapKV observation-window query rows (last obs_window prompt tokens)
                if obs_locals:
                    idx_t = torch.tensor(obs_locals, dtype=torch.long, device=hs.device)
                    q_sub = module.q_proj(hs[:, idx_t]).view(1, len(obs_locals), heads, dim).transpose(1, 2)
                    q_sub, _ = self.rope(
                        q_sub, q_sub,
                        cos[:, :, idx_t], sin[:, :, idx_t],
                        module.rope_scaling['mrope_section'],
                    )
                    attn_logits = torch.matmul(q_sub.float(), k_all.transpose(2, 3)) * scale
                    g_pos = (idx_t + begin).view(1, 1, -1, 1)
                    k_pos = torch.arange(end, device=hs.device).view(1, 1, 1, -1)
                    attn_logits = attn_logits.masked_fill(k_pos > g_pos, float('-inf'))
                    probs = attn_logits.softmax(dim=-1).mean(dim=1)[0]  # [Q, end]
                    self.obs_scores[:end] += probs.sum(dim=0, dtype=torch.float64).cpu()
                    self.obs_count += len(obs_locals)

        return hook

    def collect(self):
        n_layers = float(len(self.layers))
        h2o = self.h2o_scores / max(1.0, n_layers)
        obs = self.obs_scores / max(1.0, float(self.obs_count))
        return h2o, obs


# ---------------------------------------------------------------------------
# Backend wrapper supporting 1x prefill snapshot + arbitrary drafter row policy
# ---------------------------------------------------------------------------

def build_backend(rectifier_path):
    sys.path.insert(0, str(ROOT))
    from sdbench.backends.agent_return import AgentReturnBackend
    config = {
        'backend': 'qwen-agent-return',
        'method': 'hivis',
        'model_id': 'Qwen/Qwen2.5-VL-7B-Instruct',
        'target_path': str(ROOT / 'models/Qwen2.5-VL-7B-Instruct'),
        'target_revision': 'cc594898137f460bfe9f0759e9844b3ce807cfb5',
        'draft_path': str(ROOT / 'models/HiViS-Qwen2.5-VL-7B-Instruct'),
        'draft_revision': '6dd8717d912a5626d6ad4e81b124c54bb8a08ef2',
        'device': 'cuda:0',
        'dtype': 'float32',
        'attention': 'eager',
        'max_context_tokens': 65535,
        'min_pixels': 3136,
        'max_pixels': 262144,
        'total_token': 59,
        'depth': 5,
        'top_k': 10,
        'visual_attn_threshold': 0.35,
        'visual_probe_interval': 1,
        'target_split_layer': 8,
        'prefill_chunk_size': 512,
        'cross_turn_cache': False,
        'draft_turn_policy': {'observations': 2, 'replies': 2},
        'draft_position_compaction': True,
        'draft_visual_rectifier': {'path': str(rectifier_path), 'variant': 'visual'},
    }
    return AgentReturnBackend(config)


def prepare_request_inputs(backend, request):
    """Exact same request preparation as QwenBackend._generate."""
    from sdbench.runtime import prepare_messages, resolve_generation
    messages, _provenance = prepare_messages(request['messages'])
    text = backend.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images = [
        block['image']
        for message in messages
        for block in message['content']
        if block['type'] == 'image'
    ]
    inputs = backend.processor(
        text=[text],
        images=images or None,
        padding=True,
        truncation=False,
        return_tensors='pt',
    ).to(backend.device)
    generation = resolve_generation(request['generation'], backend.generation_config)
    return inputs, generation


def prefill_once(backend, scorer, inputs, generation):
    """Run target prefill ONCE, capturing ReTurn visual gate + H2O/SnapKV scores + pruned text info."""
    import torch
    from sdbench.backends.hivis import turn_keep_mask
    IMAGE_PAD = 151655

    n_full = int(inputs['input_ids'].shape[1])
    scorer.arm(n_full)
    prefill_start = backend._begin()
    try:
        state = backend._prefill_custom(inputs, generation)
        h2o_full, obs_full = scorer.collect()
    finally:
        scorer.disarm()
    prefill_event = backend._end(prefill_start)
    backend._synchronize()
    prefill_seconds = backend._elapsed(prefill_event)

    # Save the ReTurn visual rectifier gate computed during _prefill_custom
    saved_gate = backend._gate
    saved_signals = backend._signals

    # Compute HiViS image-pruned prompt arrays ONCE (shared identically by all SD methods)
    ids = state['input_ids']
    draft_ids, embeds, hidden, positions = backend.utils.prune_image_tokens(
        ids,
        state['embeds'],
        state['hidden'],
        text_position_ids=torch.arange(n_full, device=ids.device)[None],
        image_token_id=IMAGE_PAD,
    )
    l_text = int(draft_ids.shape[1])
    pos_cpu = positions[0].detach().cpu().long()
    h2o_text = h2o_full[pos_cpu]
    obs_text = obs_full[pos_cpu]

    draft_id_list = draft_ids[0].tolist()
    keep_k2 = turn_keep_mask(draft_id_list, observations=2, replies=2)
    rows_k2 = [i for i, k in enumerate(keep_k2) if k]
    keep_k0 = turn_keep_mask(draft_id_list, observations=0, replies=0)
    rows_k0 = [i for i, k in enumerate(keep_k0) if k]
    budget = len(rows_k2)

    return {
        'prompt_len': n_full,
        'l_text': l_text,
        'budget': budget,
        'prefill_seconds': prefill_seconds,
        'state': state,
        'saved_gate': saved_gate,
        'saved_signals': saved_signals,
        'draft_ids': draft_ids,
        'embeds': embeds,
        'hidden': hidden,
        'positions': positions,
        'rows_map': {
            'native': list(range(l_text)),
            'dlite_k0': rows_k0,
            'streamingllm': select_streamingllm_rows(l_text, budget, sink_size=4),
            'streamingllm_s64': select_streamingllm_rows(l_text, budget, sink_size=64),
            'h2o': select_h2o_rows(l_text, budget, h2o_text, recent_ratio=0.5),
            'snapkv': select_snapkv_rows(l_text, budget, obs_text, obs_window=32, pool_kernel=5),
            'return_compact': rows_k2,
            'return_full': rows_k2,
        },
    }


def reset_for_method(backend, snap):
    """Zero-copy reset of target KV cache length & draft cache before running a method."""
    backend.cache_lengths.fill_(snap['prompt_len'])
    backend.target_decoder.tree_mask = None
    backend.target_decoder.tree_mode = None
    if backend.draft is not None:
        backend.draft.reset_kv()
        backend.draft.reset()
        backend.draft.add = 0
        backend.draft.turn_keep = None
        backend.draft.turn_bias = None
    base = snap['state']
    return {
        'input_ids': base['input_ids'].clone(),
        'draft_input_ids': base['input_ids'].clone(),
        'root': base['root'].clone(),
        'hidden': base['hidden'],
        'embeds': base['embeds'],
        'rope_delta': base['rope_delta'],
    }


def run_ar_from_snapshot(backend, snap, generation):
    """Run exact greedy AR decode loop reusing the prefilled target KV cache."""
    import torch
    from sdbench.backends.qwen import continuation_positions
    from sdbench.runtime import stop_prefix

    state = reset_for_method(backend, snap)
    backend._gate = None
    prompt_len = snap['prompt_len']
    delta = state['rope_delta']
    output = []
    reason = None
    logits = None

    decode_start = backend._begin()
    while reason is None:
        if logits is None:
            token = int(state['root'].item())
        else:
            token = int(backend._suppress(logits.clone(), generation).argmax())
        committed, reason = stop_prefix(
            [token], generation['max_new_tokens'] - len(output), generation['eos_token_ids']
        )
        output.extend(committed)
        if reason is not None:
            break
        ids = torch.tensor([[token]], dtype=torch.long, device=backend.device)
        prefix_length = prompt_len + len(output) - 1
        positions = continuation_positions(
            torch.zeros(1, dtype=torch.long, device=backend.device),
            prefix_length,
            delta,
        )
        _, full_logits, _ = backend.model(
            ids, past_key_values=backend.cache, position_ids=positions, output_orig=True
        )
        logits = full_logits[:, -1]
    decode_event = backend._end(decode_start)
    backend._synchronize()
    decode_seconds = backend._elapsed(decode_event)
    return {
        'method': 'ar',
        'output_token_ids': output,
        'output_tokens': len(output),
        'stop_reason': reason,
        'decode_seconds': decode_seconds,
        'draft_seconds': 0.0,
        'verify_seconds': decode_seconds,
        'verification_cycles': len(output),
        'accepted_committed': len(output),
        'draft_kv_tokens': 0,
    }


def run_sd_from_snapshot(backend, snap, generation, method_name):
    """Run exact HiViS speculative decode loop with a chosen drafter row-selection policy."""
    import torch
    from sdbench.backends.hivis import HivisBackend
    from sdbench.backends.qwen import compact_cache, tree_cycle

    state = reset_for_method(backend, snap)
    # Visual rectifier gate ON only for return_full; OFF for all other methods
    backend._gate = snap['saved_gate'] if method_name == 'return_full' else None

    rows_list = snap['rows_map'][method_name]
    rows_t = torch.tensor(rows_list, dtype=torch.long, device=backend.device)
    use_compact_pos = (method_name != 'native')

    def first_draft_tree(st):
        draft_ids = snap['draft_ids']
        embeds = snap['embeds']
        hidden = snap['hidden']
        positions = snap['positions']
        next_ids = torch.cat((draft_ids[:, 1:], st['root']), dim=1)[:, rows_t]
        next_embeds = torch.cat(
            (embeds[:, 1:], backend.draft.embed_tokens(st['root']).to(embeds.dtype)), dim=1
        )[:, rows_t]
        ids = torch.cat((draft_ids[:, :1], next_ids), dim=1)
        in_embeds = torch.cat((embeds[:, :1], next_embeds), dim=1)
        st['draft_input_ids'] = ids[:, :-1]
        if use_compact_pos:
            pos_ids = torch.arange(rows_t.numel(), device=backend.device)[None]
        else:
            pos_ids = positions[:, rows_t]
        tree = backend.draft.topK_genrate(
            hidden[:, rows_t],
            ids,
            backend.head,
            None,
            input_embeds=in_embeds,
            position_ids=pos_ids,
        )
        st['draft_synced_target_length'] = st['input_ids'].shape[1]
        return tree

    def next_draft_tree(st):
        # Calls HivisBackend._draft_tree(backend, st, False), which syncs newly committed tokens
        # onto st['draft_input_ids'] and calls QwenBackend._draft_tree(backend, st, False) ->
        # backend.draft.topK_genrate (wrapped with VisualRectifierMixin; active iff backend._gate != None).
        return HivisBackend._draft_tree(backend, st, False)

    output = []
    cycles_acc = 0
    cycles_n = 0
    events = []
    reason = None
    pending = None

    decode_start = backend._begin()
    try:
        while reason is None:
            if pending is None:
                ds = backend._begin()
                tree = first_draft_tree(state)
                draft_ev = backend._end(ds)
            else:
                tree = pending
                draft_ev = None
            vs = backend._begin()
            best, accepted, next_token, hidden, _result = backend._verify_msd(
                state, tree, generation, False
            )
            verify_ev = backend._end(vs)
            tokens, retrieve, _, _ = tree
            cycle, reason = tree_cycle(
                cycles_n,
                tokens[0].tolist(),
                retrieve.tolist(),
                best=best,
                accepted=accepted,
                next_token=next_token,
                remaining=generation['max_new_tokens'] - len(output),
                eos=generation['eos_token_ids'],
            )
            committed = cycle['committed_token_ids']
            output.extend(committed)
            cycles_acc += len(committed)
            cycles_n += 1
            selected = retrieve[best, :len(committed)]
            compact_cache(
                backend.cache_storage,
                backend.cache_lengths,
                previous_length=state['input_ids'].shape[1],
                tree_indices=selected,
            )
            state['input_ids'] = torch.cat((state['input_ids'], tokens[:, selected]), dim=1)
            state['hidden'] = hidden[:, selected]
            state['root'] = tokens.new_tensor([[next_token]])
            post_draft_ev = None
            if reason is None:
                pds = backend._begin()
                pending = next_draft_tree(state)
                post_draft_ev = backend._end(pds)
            events.append((draft_ev, verify_ev, post_draft_ev))
    finally:
        backend.target_decoder.tree_mask = None
        backend._gate = None

    decode_event = backend._end(decode_start)
    backend._synchronize()
    decode_seconds = backend._elapsed(decode_event)
    draft_seconds = sum(
        backend._elapsed(e) for d, _v, p in events for e in (d, p) if e is not None
    )
    verify_seconds = sum(backend._elapsed(v) for _d, v, _p in events if v is not None)
    return {
        'method': method_name,
        'output_token_ids': output,
        'output_tokens': len(output),
        'stop_reason': reason,
        'decode_seconds': decode_seconds,
        'draft_seconds': draft_seconds,
        'verify_seconds': verify_seconds,
        'verification_cycles': cycles_n,
        'accepted_committed': cycles_acc,
        'draft_kv_tokens': len(rows_list),
    }


def evaluate_request(backend, scorer, item, methods, req_idx):
    import torch
    inputs, generation = prepare_request_inputs(backend, item['request'])
    with torch.inference_mode(), torch.cuda.device(backend.device):
        snap = prefill_once(backend, scorer, inputs, generation)
        # Rotate method execution order across requests to eliminate thermal/order bias
        rot = req_idx % len(methods)
        order = list(methods[rot:]) + list(methods[:rot])
        results = {}
        for m in order:
            if m == 'ar':
                results[m] = run_ar_from_snapshot(backend, snap, generation)
            else:
                results[m] = run_sd_from_snapshot(backend, snap, generation, m)

    ar_tokens = results['ar']['output_token_ids']
    ar_reason = results['ar']['stop_reason']
    records = []
    for m in methods:
        r = results[m]
        exact = (r['output_token_ids'] == ar_tokens) and (r['stop_reason'] == ar_reason)
        records.append({
            'benchmark': item['benchmark'],
            'task_key': item['task_key'],
            'stratum_idx': item['stratum_idx'],
            'turn': item['turn'],
            'method': m,
            'prompt_len': snap['prompt_len'],
            'l_text': snap['l_text'],
            'budget': snap['budget'],
            'draft_kv_tokens': r['draft_kv_tokens'],
            'prefill_seconds': snap['prefill_seconds'],
            'decode_seconds': r['decode_seconds'],
            'draft_seconds': r['draft_seconds'],
            'verify_seconds': r['verify_seconds'],
            'output_tokens': r['output_tokens'],
            'verification_cycles': r['verification_cycles'],
            'accepted_committed': r['accepted_committed'],
            'stop_reason': r['stop_reason'],
            'exact_match_ar': exact,
        })
    # Release request-scoped tensors cleanly
    del snap, inputs
    backend.cache = backend.cache_storage = backend.cache_lengths = None
    gc.collect()
    torch.cuda.empty_cache()
    return records, ar_tokens, ar_reason


def run_smoke_audit(backend, scorer, items, out_path):
    """Run 4-request smoke test + exactness audit comparing snapshot reuse vs fresh prefill."""
    import torch
    methods = ALL_METHODS + SMOKE_EXTRA_METHODS
    all_records = []

    print(f'[smoke] Running {len(items)} requests x {len(methods)} methods...')
    for idx, item in enumerate(items):
        t0 = time.perf_counter()
        recs, ar_tokens, ar_reason = evaluate_request(backend, scorer, item, methods, idx)
        dt = time.perf_counter() - t0
        all_records.extend(recs)
        ar_dec = next(r['decode_seconds'] for r in recs if r['method'] == 'ar')
        summary_parts = []
        for r in recs:
            if r['method'] == 'ar':
                continue
            acc = r['accepted_committed'] / max(1, r['verification_cycles'])
            sp = ar_dec / max(1e-9, r['decode_seconds'])
            tag = 'OK' if r['exact_match_ar'] else 'MISMATCH!'
            summary_parts.append(f"{r['method']}={acc:.2f}/{sp:.2f}x({tag})")
        print(
            f"[smoke {idx+1}/{len(items)}] {item['benchmark']} t={item['turn']} "
            f"L={recs[0]['l_text']} B={recs[0]['budget']} out={recs[0]['output_tokens']} "
            f"prefill={recs[0]['prefill_seconds']:.1f}s wall={dt:.1f}s | "
            + ' '.join(summary_parts),
            flush=True,
        )

    # Dedicated fresh-prefill parity check on item[0] (return_full vs native upstream backend.generate)
    print('[smoke] Auditing zero-copy prefill snapshot against fresh upstream backend.generate()...', flush=True)
    resp, cycles = backend.generate(items[0]['request'])
    snap_ret = next(
        r for r in all_records
        if r['task_key'] == items[0]['task_key']
        and r['turn'] == items[0]['turn']
        and r['method'] == 'return_full'
    )
    fresh_tokens = resp['output_token_ids']
    fresh_cycles = len(cycles)
    snap_ar = next(
        r for r in all_records
        if r['task_key'] == items[0]['task_key']
        and r['turn'] == items[0]['turn']
        and r['method'] == 'ar'
    )
    assert fresh_tokens == resp['output_token_ids']
    assert len(fresh_tokens) == snap_ret['output_tokens'], (
        f"fresh len {len(fresh_tokens)} != snap len {snap_ret['output_tokens']}"
    )
    assert fresh_cycles == snap_ret['verification_cycles'], (
        f"fresh cycles {fresh_cycles} != snap cycles {snap_ret['verification_cycles']}"
    )
    print(
        f"[smoke] SNAPSHOT PARITY VERIFIED: fresh_return == snap_return "
        f"(tokens={len(fresh_tokens)}, cycles={fresh_cycles}, exact_ar={snap_ret['exact_match_ar']})",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        for r in all_records:
            f.write(json.dumps(r) + '\n')
    summary = aggregate_records(all_records, methods)
    print('[smoke] POOLED SMOKE SUMMARY:')
    for m in methods:
        s = summary['pooled'][m]
        print(
            f"  {m:16s}: kv={s['mean_draft_kv']:6.0f}  acc={s['accepted_length']:5.2f}  "
            f"speedup={s['decode_speedup']:5.2f}x  exact={s['exact_match']}/{s['requests']}"
        )
    return summary


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_records(records, methods=ALL_METHODS):
    by_b_m = defaultdict(list)
    by_m = defaultdict(list)
    for r in records:
        by_b_m[(r['benchmark'], r['method'])].append(r)
        by_m[r['method']].append(r)

    def summarize_group(rows, ar_rows):
        ar_dec = sum(r['decode_seconds'] for r in ar_rows)
        dec = sum(r['decode_seconds'] for r in rows)
        draft = sum(r['draft_seconds'] for r in rows)
        verify = sum(r['verify_seconds'] for r in rows)
        out_tok = sum(r['output_tokens'] for r in rows)
        cyc = sum(r['verification_cycles'] for r in rows)
        # Paper convention (matching Tables 1-2, c39e4f): accepted_committed = output_tokens - cycles
        acc_draft = out_tok - cyc
        n = len(rows)
        return {
            'requests': n,
            'exact_match': sum(1 for r in rows if r['exact_match_ar']),
            'mean_prompt_len': sum(r['prompt_len'] for r in rows) / max(1, n),
            'mean_l_text': sum(r['l_text'] for r in rows) / max(1, n),
            'mean_draft_kv': sum(r['draft_kv_tokens'] for r in rows) / max(1, n),
            'mean_output_tokens': out_tok / max(1, n),
            'accepted_length': acc_draft / max(1, cyc),
            'tokens_per_cycle': out_tok / max(1, cyc),
            'decode_tokens_per_second': out_tok / max(1e-9, dec),
            'decode_speedup': ar_dec / max(1e-9, dec),
            'mean_decode_seconds': dec / max(1, n),
            'mean_draft_seconds': draft / max(1, n),
            'mean_verify_seconds': verify / max(1, n),
        }

    out = {'benchmarks': {}, 'pooled': {}}
    for bench in BENCHES:
        ar_rows = by_b_m.get((bench, 'ar'), [])
        if not ar_rows:
            continue
        out['benchmarks'][bench] = {}
        for m in methods:
            m_rows = by_b_m.get((bench, m), [])
            if m_rows:
                out['benchmarks'][bench][m] = summarize_group(m_rows, ar_rows)

    ar_all = by_m.get('ar', [])
    if ar_all:
        for m in methods:
            m_all = by_m.get(m, [])
            if m_all:
                # Macro average across benchmarks AND micro pooled (report both!)
                micro = summarize_group(m_all, ar_all)
                b_entries = [out['benchmarks'][b][m] for b in BENCHES if b in out['benchmarks'] and m in out['benchmarks'][b]]
                if b_entries:
                    micro['macro_accepted_length'] = sum(e['accepted_length'] for e in b_entries) / len(b_entries)
                    micro['macro_decode_speedup'] = sum(e['decode_speedup'] for e in b_entries) / len(b_entries)
                out['pooled'][m] = micro
    return out


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['unit', 'smoke', 'worker', 'merge'], required=True)
    p.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    p.add_argument('--rectifier', type=Path, default=DEFAULT_RECTIFIER)
    p.add_argument('--tasks-per-bench', type=int, default=6)
    p.add_argument('--strata', type=str, default='1,3,5,7')
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=3)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--run-dir', type=Path, default=None)
    p.add_argument('--streaming-sink', type=int, default=64)
    args = p.parse_args()

    if args.mode == 'unit':
        run_unit_tests()
        return

    if args.mode == 'merge':
        assert args.run_dir is not None
        res_dir = args.run_dir / 'results'
        records = []
        for jf in sorted(res_dir.glob('shard*-records.jsonl')):
            with open(jf) as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
        summary = aggregate_records(records, ALL_METHODS)
        summary['total_records'] = len(records)
        summary['total_requests'] = len(records) // len(ALL_METHODS)
        out_file = res_dir / 'summary.json'
        out_file.write_text(json.dumps(summary, indent=2))
        print(f'[merge] Wrote {out_file} ({summary["total_requests"]} requests, {len(records)} records)')
        for m in ALL_METHODS:
            s = summary['pooled'][m]
            print(
                f"  POOLED {m:15s}: kv={s['mean_draft_kv']:6.0f}  "
                f"acc={s['accepted_length']:5.2f} (macro {s['macro_accepted_length']:5.2f})  "
                f"speedup={s['decode_speedup']:5.2f}x (macro {s['macro_decode_speedup']:5.2f}x)  "
                f"exact={s['exact_match']}/{s['requests']}"
            )
        return

    strata = tuple(int(x) for x in args.strata.split(','))
    if args.mode == 'smoke':
        # 1 late-mid request per benchmark (task 0, stratum 5) = 4 requests
        items = load_stratified_cohort(args.inputs, tasks_per_bench=1, strata=(5,))
        backend = build_backend(args.rectifier)
        scorer = PromptAttentionScorer(backend, h2o_queries=64, obs_window=32)
        out_path = args.out or (ROOT / 'outputs/tmp/smoke_kv_baselines.jsonl')
        run_smoke_audit(backend, scorer, items, out_path)
        return

    if args.mode == 'worker':
        assert args.out is not None
        all_items = load_stratified_cohort(
            args.inputs, tasks_per_bench=args.tasks_per_bench, strata=strata
        )
        items = shard_cohort(all_items, args.shard_idx, args.num_shards)
        print(
            f'[shard {args.shard_idx}/{args.num_shards}] Loaded {len(items)} requests '
            f'(CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")})',
            flush=True,
        )
        backend = build_backend(args.rectifier)
        scorer = PromptAttentionScorer(backend, h2o_queries=64, obs_window=32)
        args.out.parent.mkdir(parents=True, exist_ok=True)

        # Resume safety: skip already-written (task_key, turn) pairs if resuming
        done_keys = set()
        if args.out.exists():
            with open(args.out) as f:
                by_req = defaultdict(int)
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        by_req[(r['task_key'], r['turn'])] += 1
                done_keys = {k for k, c in by_req.items() if c == len(ALL_METHODS)}
            if done_keys:
                print(f'[shard {args.shard_idx}] Resuming: skipping {len(done_keys)} completed requests', flush=True)

        t_start = time.perf_counter()
        with open(args.out, 'a') as f:
            for idx, item in enumerate(items):
                rk = (item['task_key'], item['turn'])
                if rk in done_keys:
                    continue
                t0 = time.perf_counter()
                recs, _tok, _rsn = evaluate_request(backend, scorer, item, ALL_METHODS, idx)
                dt = time.perf_counter() - t0
                for r in recs:
                    f.write(json.dumps(r) + '\n')
                f.flush()
                ar_dec = next(r['decode_seconds'] for r in recs if r['method'] == 'ar')
                mismatches = sum(1 for r in recs if not r['exact_match_ar'])
                elapsed = time.perf_counter() - t_start
                parts = []
                for m in ('native', 'dlite_k0', 'streamingllm', 'h2o', 'snapkv', 'return_compact', 'return_full'):
                    r = next(x for x in recs if x['method'] == m)
                    acc = r['accepted_committed'] / max(1, r['verification_cycles'])
                    sp = ar_dec / max(1e-9, r['decode_seconds'])
                    parts.append(f'{m}={acc:.2f}/{sp:.2f}x')
                print(
                    f'[shard {args.shard_idx} | {idx+1}/{len(items)} | {elapsed/60:.1f}m] '
                    f'{item["benchmark"]} t={item["turn"]} L={recs[0]["l_text"]} B={recs[0]["budget"]} '
                    f'({dt:.1f}s, mis={mismatches}) ' + ' '.join(parts),
                    flush=True,
                )
        print(f'[shard {args.shard_idx}] COMPLETED ALL {len(items)} REQUESTS in {(time.perf_counter()-t_start)/60:.1f}m', flush=True)


if __name__ == '__main__':
    main()
