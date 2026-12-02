"""Root-cause probes behind ReTurn C1 and C3 (paper 2.3.5-2.3.6; design and decision rules: experiments E1, E2, E3
and E5 in docs/research/agent-sd-cause-analysis.md, section 2.3.7).

prepare --run-type smoke|formal [--shards N] [--threads-per-shard N]
execute --run-dir DIR             start the shards, wait, summarize (called by the launcher)
shard --run-dir DIR --index K     one CPU shard (started by execute)

Qwen2.5-VL-7B target + HiViS drafter, teacher-forced on recorded outputs, no decoding. CPU, FP32, eager attention:
the same model classes and weights as the GPU backend (run_hidden_history_features.cpu_backend).

Requests. A trajectory's request at turn t followed by its output is a token prefix of every later request (checked
for every turn used), so one target prefill of the last request yields the target features of every earlier turn.
  BALROG   first 24 tasks with 64 turns of the draft-window cohort (run 047410); last request turn 63
  Sokoban  first 24 tasks of the draft-window cohort (run 268739); last request turn 31
  Crafter  rectifier validation items at turn >= 32 (E3 only, one prefill per request)
Evaluation turns are the midpoints of 8 equal segments (BALROG 4, 12, ..., 60; Sokoban 2, 6, ..., 30), as in the
main table. The output of turn t is the reply that the later requests carry (identical to the recorded replay
output where both exist).

E1  On every evaluation turn, full drafter context: the drafter's attention (its single layer, mean over heads) from
    each scored row to four groups of rows (system prompt, older turns, the two most recent whole turns, current
    turn), its entropy, and at clean-copy positions (2.3.5: the target's token follows the 4-token context in the two
    most recent turns and nothing else follows it anywhere) the mass on the rows of that source occurrence, split by
    the drafter's top-1 hit or miss. Also top-1 and chain length with the full context and with the recent-2 context.
E2  On the last two evaluation turns: the drafter sees the system prompt, the current turn, the two most recent turns
    and N older whole turns, either the N adjacent ones or N drawn at random (fixed seed per request and N),
    N = 0, 2, 4, 8, 16, 32, all; original positions; target features always from the full request.
E3  Sokoban on its last two evaluation turns, Crafter items; full drafter context:
      A   full-history features, original positions
      S1  A, with the reply rows' features taken from the request without past images
      S2  A, with every row's feature taken from the request without past images (token-aligned)
      C   past images replaced by gray images of the same size (same rows, length and positions)
      B   the request without past images itself (its own rows, features and positions)
    total = B - A, feature part = S2 - A, position/length part = B - S2.
E5  Per scored token of E3: own-row shift |h_A - h_S2| / |h_A|, the drafter's top-1 minus top-2 logit reading S2
    features, whether its top-1 differs under A, and whether its 4-token context + token occur in the prompt.
Metrics: teacher-forced top-1 on output tokens 2..n and greedy chain length over draft depths 1..6, as
train_visual_rectifier.hivis_chain but with the original drafter positions used in decoding.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, now, write

CAUSE = ROOT / 'outputs/experiments/formal/agent-sd-cause-analysis'
BALROG_MANIFEST = ROOT / 'outputs/data/balrog/20261029-091714-balrog-history-inputs-gemma100-523d14/manifest.json'
SOKOBAN_COHORT = CAUSE / '20261106-191248-draft-window-sokoban-268739'
SOKOBAN_EPISODES = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/episodes'
IM_END, CONTEXT, DEPTH = 151645, 4, 6
N_OLDER = [0, 2, 4, 8, 16, 32, 'all']
GROUPS = ('system', 'older', 'recent2', 'current')
PLAN = {
    'formal': dict(balrog_tasks=24, sokoban_tasks=24, crafter_min_turn=32, crafter_items=None,
                   turns=dict(balrog=[4, 12, 20, 28, 36, 44, 52, 60], sokoban=[2, 6, 10, 14, 18, 22, 26, 30]),
                   e2=dict(balrog=[52, 60], sokoban=[26, 30]), e3=dict(sokoban=[26, 30]), n_older=N_OLDER),
    'smoke': dict(balrog_tasks=1, sokoban_tasks=1, crafter_min_turn=0, crafter_items=1,
                  turns=dict(balrog=[4, 60], sokoban=[2, 30]), e2=dict(balrog=[60], sokoban=[30]), e3=dict(sokoban=[30]),
                  n_older=[0, 2, 'all']),
}
RULES = {
    'E1': 'Attention dilution is written as the root cause on a benchmark only if (i) the attention mass of the recent-2 '
          'and current rows falls by at least 30% (relative) from the first to the last evaluation turn and (ii) at '
          'clean-copy positions the mass on the source rows is lower at misses than at hits in at least 3/4 of the tasks '
          'that have both.',
    'E2': 'top-1 does not increase with N (adjacent and random); the two selections differ by less than 1 point at every N. '
          '(The design also asks that N = all versus N = 0 cover at least 80% of the full-versus-recent-2 gap of the E1 '
          'requests; here both are measured on the same requests with the same features, so it is reported, not tested.)',
    'E3': 'The feature shift is written as the C3 root cause only if the feature part S2 - A is at least one third of the '
          'total B - A and at least 2 points of top-1 on at least two environments (Sokoban, Crafter); otherwise reported as is.',
    'E5': 'Written as "the drafter errs when the shift exceeds its prediction margin" only if the flip rate in the top '
          'quintile of shift / margin is at least 3 times that of the bottom quintile and does not decrease across quintiles.',
}


# ---------------------------------------------------------------- requests

def balrog_units(n):
    manifest = json.loads(BALROG_MANIFEST.read_text())
    units = []
    for t in [t for t in manifest['tasks'] if t['turns'] >= 64][:n]:
        rows = {json.loads(l)['conditions']['full_history']['turn_id']: json.loads(l) for l in open(t['task_file'])}
        requests = {turn: r['conditions']['full_history'] for turn, r in rows.items()}
        units.append(dict(benchmark='balrog', task_id=t['task_id'], requests=requests, last=63,
                          last_output=rows[63]['source_output']['token_ids']))
    return units


def sokoban_units(n):
    outputs = {}
    for line in (SOKOBAN_COHORT / 'inputs.jsonl').open():
        x = json.loads(line)
        outputs[(x['task_id'], x['turn'])] = x['item']['source_output']['token_ids']
    units = []
    for t in json.loads((SOKOBAN_COHORT / 'tasks.json').read_text())[:n]:
        requests = {}
        for line in (SOKOBAN_EPISODES / t['task_id'] / 'requests.jsonl').open():
            r = json.loads(line)
            r = r.get('request', r)
            requests[r['turn_id']] = {k: v for k, v in r.items() if k != 'cache_namespace'}
        units.append(dict(benchmark='sokoban', task_id=t['task_id'], requests=requests, last=31,
                          last_output=outputs[(t['task_id'], 31)]))
    return units


def crafter_units(min_turn, limit):
    from scripts.method.extract_rectifier_data import all_items
    items = sorted((it for it in all_items() if it['split'] == 'val' and it['benchmark'] == 'crafter' and it['turn'] >= min_turn),
                   key=lambda it: (it['turn'], it['task_id']))
    if limit:
        items = sorted(items, key=lambda it: len(json.dumps(it['request'])))[:limit]
    return [dict(benchmark='crafter', task_id=it['task_id'], turn=it['turn'], request=it['request'], output=list(it['output']))
            for it in items]


def units_of(run):
    plan = PLAN[run['run_type']]
    return (balrog_units(plan['balrog_tasks']) + sokoban_units(plan['sokoban_tasks'])
            + crafter_units(plan['crafter_min_turn'], plan['crafter_items']))


# ---------------------------------------------------------------- model pieces

def prompt_ids(b, request):
    from sdbench.runtime import prepare_messages
    messages, _ = prepare_messages(request['messages'])
    text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
    return b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')


def prefill(b, request, output):
    """Pruned drafter rows of prompt + teacher-forced output: kept ids, embeddings, target features, original positions."""
    from sdbench.backends.hivis import HivisBackend
    from sdbench.runtime import resolve_generation
    torch = b.torch
    inputs = prompt_ids(b, request)
    prompt = inputs['input_ids'].shape[1]
    extra = torch.tensor([list(output)], dtype=inputs['input_ids'].dtype)
    inputs['input_ids'] = torch.cat((inputs['input_ids'], extra), dim=1)
    inputs['attention_mask'] = torch.cat((inputs['attention_mask'], torch.ones_like(extra)), dim=1)
    generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
    with torch.inference_mode():
        state = HivisBackend._prefill_custom(b, inputs, generation)
        ids = state['input_ids']
        kept, embeds, hidden, pos = b.utils.prune_image_tokens(ids, state['embeds'], state['hidden'],
            text_position_ids=torch.arange(ids.shape[1])[None], image_token_id=151655)
    for name in ('cache', 'cache_storage', 'cache_lengths'):
        if hasattr(b, name):
            delattr(b, name)
    return dict(full_ids=ids[0].tolist(), prompt=prompt, ids=kept[0].clone(), embeds=embeds[0].float().clone(),
                hidden=hidden[0].float().clone(), pos=pos[0].clone())


def view(f, length, prompt):
    """Drafter rows of the first `length` input positions (a turn's request + output) of a prefill."""
    m = int((f['pos'] < length).sum())
    start = int((f['pos'] < prompt).sum())
    ids = f['ids'][:m]
    n = m - 1
    target = ids.new_full((n,), -1)
    rows = ids.new_tensor(range(n))
    scored = (rows >= start - 1) & (rows <= m - 3)
    target[scored] = ids[rows[scored] + 2]
    return dict(ids=ids, h=f['hidden'][:n], e=f['embeds'][1:m], pos=f['pos'][:n], target=target, start=start, n=n)


class Drafter:
    """Teacher-forced HiViS drafter with original positions, an optional key-visibility mask over the base rows, and
    attention probabilities of chosen query rows recomputed from the cached keys (checked against the layer output)."""

    def __init__(self, b, chunk=1024):
        import importlib
        self.b, self.torch, self.chunk = b, b.torch, chunk
        self.d = b.draft
        self.cn = importlib.import_module('hivis.model.cnets_hivis')
        from scripts.method.rectifier_drafters import chain_allowed, chain_rows
        self.chain_allowed, self.chain_rows = chain_allowed, chain_rows
        self.keep = None
        original = self.d._prepare_decoder_attention_mask

        def masked(attention_mask, input_shape, inputs_embeds, past_key_values_length):
            mask = original(attention_mask, input_shape, inputs_embeds, past_key_values_length)
            if self.keep is not None:
                k = min(mask.shape[-1], self.keep.numel())
                mask = mask.clone()
                mask[..., :k] = mask[..., :k].masked_fill(~self.keep[:k].view(1, 1, 1, k), self.torch.finfo(mask.dtype).min)
            return mask
        self.d._prepare_decoder_attention_mask = masked
        self.attn_out = None
        self.d.layers[0].self_attn.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        if self.attn_out is not None:
            self.attn_out.append(output[0][0].detach())

    def run(self, v, h=None, pos=None, keep=None, attention_rows=None):
        """Chain results [(logits, target, valid)] for depths 1..DEPTH; optionally attention probs [heads, rows, n]."""
        torch, d = self.torch, self.d
        h = v['h'] if h is None else h
        pos = v['pos'] if pos is None else pos
        e, target, n = v['e'], v['target'], v['n']
        self.keep = keep
        d.tree_mask = None
        kv, outs = None, []
        self.attn_out = [] if attention_rows is not None else None
        try:
            with torch.inference_mode():
                for s in range(0, n, self.chunk):
                    t = min(n, s + self.chunk)
                    o, kv = type(d).forward(d, h[None, s:t], inputs_embeds=e[None, s:t], position_ids=pos[None, s:t],
                                            past_key_values=kv, use_cache=True)
                    outs.append(o[0])
                layer_attn = torch.cat(self.attn_out) if attention_rows is not None else None
                self.attn_out = None
                out = torch.cat(outs)
                r = (target >= 0).nonzero().ravel()
                feat = out[r]
                res = [(self.b.head(feat), target[r], torch.ones_like(r, dtype=torch.bool))]
                for k in range(2, DEPTH + 1 if r.numel() > 1 else 1):
                    idx, ok = self.chain_rows(torch, target, r, k, n)
                    d.tree_mask = self.chain_allowed(torch, n, r, k, h.device)[None, None].float()
                    try:
                        o, kv = type(d).forward(d, feat[None], inputs_embeds=e[idx][None], position_ids=pos[idx][None],
                                                past_key_values=kv, use_cache=True)
                    finally:
                        d.tree_mask = None
                    feat = o[0]
                    res.append((self.b.head(feat), target[idx], ok))
                probs = None
                if attention_rows is not None:
                    probs, err = self.attention(kv, h, e, pos, attention_rows, keep, n, layer_attn)
                    if err > 1e-3:
                        raise ValueError(f'Recomputed drafter attention does not reproduce the layer output (relative error {err:.2e})')
        finally:
            self.keep = None
            self.attn_out = None
        return res, probs

    def attention(self, kv, h, e, pos, rows, keep, n, layer_attn):
        torch, d = self.torch, self.d
        a = d.layers[0].self_attn
        x = d.fc(torch.cat((e[rows], h[rows], d.residual[0].reshape(1, -1).expand(rows.numel(), -1).to(h.dtype)), dim=-1))
        q = a.q_proj(x).view(1, rows.numel(), a.num_heads, a.head_dim).transpose(1, 2)
        cos, sin = a.rotary_emb(q, seq_len=int(pos.max()) + 1)
        q, _ = self.cn.apply_rotary_pos_emb(q, q, cos, sin, pos[rows][None])
        keys, values = kv[0][0][:, :, :n], kv[0][1][:, :, :n]
        keys, values = self.cn.repeat_kv(keys, a.num_key_value_groups), self.cn.repeat_kv(values, a.num_key_value_groups)
        scores = (q @ keys.transpose(-1, -2)) / math.sqrt(a.head_dim)
        allowed = torch.arange(n)[None] <= rows[:, None]
        if keep is not None:
            allowed = allowed & keep[:n][None]
        scores = scores.masked_fill(~allowed[None, None], torch.finfo(scores.dtype).min)
        probs = scores.softmax(-1)
        rebuilt = a.o_proj((probs @ values).transpose(1, 2).reshape(1, rows.numel(), -1))[0]
        ref = layer_attn[rows]
        err = float((rebuilt - ref).norm() / ref.norm())
        return probs[0], err


def score(res):
    """Per scored row: top-1 hit (depth 1) and greedy chain length over depths."""
    torch = __import__('torch')
    hit1 = (res[0][0].argmax(-1) == res[0][1])
    alive = torch.ones_like(hit1)
    length = torch.zeros(hit1.shape, dtype=torch.long)
    for logits, target, valid in res:
        alive = alive & (logits.argmax(-1) == target) & valid
        length += alive.long()
    return hit1, length


# ---------------------------------------------------------------- turn structure

def turn_groups(ids):
    """Row group per kept row (by its own token) and the older whole turns as lists of (start, end) row spans."""
    from sdbench.backends.hivis import turn_segments
    seg = turn_segments(ids)
    users = [i for i, (r, _, _) in enumerate(seg) if r == 'user']
    current = users[-1]
    past = [i for i in range(len(seg)) if seg[i][0] in ('user', 'assistant') and i < current]
    if len(past) % 2 or any(seg[i][0] != ('user', 'assistant')[k % 2] for k, i in enumerate(past)):
        raise ValueError('Expected alternating user/assistant turns before the current user turn')
    turns = [past[k:k + 2] for k in range(0, len(past), 2)]
    group = ['system'] * len(ids)
    spans = []
    for k, pair in enumerate(turns):
        name = 'recent2' if k >= len(turns) - 2 else 'older'
        span = []
        for i in pair:
            _, s, e = seg[i]
            group[s:e] = [name] * (e - s)
            span.append((s, e))
        if name == 'older':
            spans.append(span)
    s0 = seg[current][1]
    group[s0:] = ['current'] * (len(ids) - s0)
    return group, spans, seg, turns, current


def followers(ids, spans):
    d = defaultdict(set)
    for s, e in spans:
        for i in range(s, e - CONTEXT):
            d[tuple(ids[i:i + CONTEXT])].add(ids[i + CONTEXT])
    return d


def copy_classes(ids, start, rows, seg, turns, current):
    """For scored rows (predicting token row + 2): 'clean' with its source rows, or another class (2.3.5 definitions)."""
    recent_spans = [(s, e) for (r, s, e) in seg[:current] if r not in ('user', 'assistant')]
    recent_spans += [seg[i][1:] for pair in turns[-2:] for i in pair] + [seg[current][1:]]
    older_spans = [seg[i][1:] for pair in turns[:-2] for i in pair]
    recent, older = followers(ids, recent_spans), followers(ids, older_spans)
    out = []
    for r in rows:
        p = r + 2
        i = p - start
        if i < CONTEXT:
            out.append(('short', None))
            continue
        ctx, t = tuple(ids[p - CONTEXT:p]), ids[p]
        rr, aa = recent.get(ctx, set()), older.get(ctx, set())
        if t in rr:
            kind = 'recent_conflict' if rr - {t} else 'stale_conflict' if aa - {t} else 'clean'
        else:
            kind = 'old_only' if t in aa else 'novel'
        src = None
        if kind == 'clean':
            src = set()
            for s, e in recent_spans:
                for q in range(s + CONTEXT, min(e, r + 1)):
                    if ids[q] == t and tuple(ids[q - CONTEXT:q]) == ctx:
                        src.update(range(q - CONTEXT, q + 1))
            src = sorted(x for x in src if x <= r)
        out.append((kind, src))
    return out


def keep_mask(torch, group, spans, chosen, n):
    keep = torch.tensor([g != 'older' for g in group[:n]], dtype=torch.bool)
    for k in chosen:
        for s, e in spans[k]:
            keep[s:min(e, n)] = True
    return keep


# ---------------------------------------------------------------- per unit

def evaluate(drafter, v, **kw):
    res, probs = drafter.run(v, **kw)
    hit, length = score(res)
    return hit, length, res, probs


def trajectory_unit(b, drafter, unit, plan, rec, toks):
    torch = b.torch
    bench = unit['benchmark']
    turns = plan['turns'][bench]
    needed = sorted(set(turns) | set(plan['e2'].get(bench, [])) | set(plan['e3'].get(bench, [])))
    t0 = time.perf_counter()
    f = prefill(b, unit['requests'][unit['last']], unit['last_output'])
    prefill_s = time.perf_counter() - t0
    full = f['full_ids']
    rec(dict(kind='prefill', benchmark=bench, task_id=unit['task_id'], turn=unit['last'], tokens=len(full), drafter_rows=int(f['ids'].numel()),
             seconds=prefill_s))
    gray_dir = Path(os.environ['PROBE_GRAY_DIR'])
    for turn in needed:
        req = unit['requests'][turn]
        p_ids = prompt_ids(b, req)['input_ids'][0].tolist()
        if full[:len(p_ids)] != p_ids:
            raise ValueError(f'Turn {turn} request is not a prefix of the last request: {unit["task_id"]}')
        rest = full[len(p_ids):]
        output = rest[:rest.index(IM_END) + 1] if turn != unit['last'] else list(unit['last_output'])
        length = len(p_ids) + len(output)
        v = view(f, length, len(p_ids))
        ids = v['ids'].tolist()
        group, spans, seg, tturns, current = turn_groups(ids)
        rows = (v['target'] >= 0).nonzero().ravel()
        base = dict(benchmark=bench, task_id=unit['task_id'], turn=turn, scored=int(rows.numel()), drafter_rows=v['n'],
                    older_turns=len(spans), tokens=length)
        recent_keep = keep_mask(torch, group, spans, [], v['n'])
        if turn in turns:
            hit, length_, _, probs = evaluate(drafter, v, attention_rows=rows)
            hit_r, length_r, _, _ = evaluate(drafter, v, keep=recent_keep)
            gid = torch.tensor([GROUPS.index(g) for g in group[:v['n']]])
            mass = {g: float(probs[:, :, gid == k].sum(-1).mean()) for k, g in enumerate(GROUPS)}
            entropy = float(-(probs.clamp_min(1e-12).log() * probs).sum(-1).mean())
            classes = copy_classes(ids, v['start'], rows.tolist(), seg, tturns, current)
            clean = defaultdict(float)
            for k, (kind, src) in enumerate(classes):
                clean[f'n_{kind}'] += 1
                clean[f'miss_{kind}'] += float(not hit[k])
                if kind == 'clean':
                    m = float(probs[:, k, src].sum(-1).mean()) if src else 0.0
                    key = 'hit' if hit[k] else 'miss'
                    clean[f'source_mass_{key}'] += m
                    clean[f'n_clean_{key}'] += 1
            rec(dict(base, kind='e1', hits_full=int(hit.sum()), chain_full=int(length_.sum()), hits_recent2=int(hit_r.sum()),
                     chain_recent2=int(length_r.sum()), mass=mass, entropy=entropy, copy=dict(clean)))
        if turn in plan['e2'].get(bench, []):
            older = len(spans)
            for n_old in plan['n_older']:
                if n_old == 'all' or n_old == 0:
                    k = older if n_old == 'all' else 0
                    choices = [('any', list(range(older - k, older)))]
                elif n_old < older:  # N >= the number of older turns would repeat N = all
                    choices = [('adjacent', list(range(older - n_old, older))),
                               ('random', sorted(random.Random(f'{unit["task_id"]}|{turn}|{n_old}').sample(range(older), n_old)))]
                else:
                    continue
                for mode, chosen in choices:
                    hit, length_, _, _ = evaluate(drafter, v, keep=keep_mask(torch, group, spans, chosen, v['n']))
                    rec(dict(base, kind='e2', n_older=n_old, k=len(chosen), mode=mode, hits=int(hit.sum()), chain=int(length_.sum())))
        if turn in plan['e3'].get(bench, []):
            e3(b, drafter, dict(benchmark=bench, task_id=unit['task_id'], turn=turn, request=req, output=output), v, gray_dir, rec, toks)


def align(a_ids, b_ids):
    """Rows of b matching each row of a in order (b has extra rows where a pruned the token after an image)."""
    out, j = [], 0
    for t in a_ids:
        while j < len(b_ids) and b_ids[j] != t:
            j += 1
        if j == len(b_ids):
            return None
        out.append(j)
        j += 1
    return out


def e3(b, drafter, item, v_a, gray_dir, rec, toks):
    import torch
    from scripts.method.analyze_blank_control import blank_past_images, past_image_count
    from scripts.method.calibrate_feature_offset import strip_past_images
    req, output = item['request'], item['output']
    t0 = time.perf_counter()
    if v_a is None:
        f_a = prefill(b, req, output)
        v_a = view(f_a, len(f_a['full_ids']), f_a['prompt'])
    f_b = prefill(b, strip_past_images(req), output)
    v_b = view(f_b, len(f_b['full_ids']), f_b['prompt'])
    f_c = prefill(b, blank_past_images(req, gray_dir), output)
    v_c = view(f_c, len(f_c['full_ids']), f_c['prompt'])
    seconds = time.perf_counter() - t0
    if not torch.equal(v_c['ids'], v_a['ids']) or not torch.equal(v_c['pos'], v_a['pos']):
        raise ValueError(f'Gray-image request changed the drafter rows: {item["task_id"]} turn {item["turn"]}')
    a_ids, b_ids = v_a['ids'].tolist(), v_b['ids'].tolist()
    m = align(a_ids, b_ids)
    images = past_image_count(req)
    if m is None or len(b_ids) - len(a_ids) != images or m[-len(output):] != list(range(len(b_ids) - len(output), len(b_ids))):
        raise ValueError(f'Rows of the request without past images do not align: {item["task_id"]} turn {item["turn"]} '
                         f'(extra rows {len(b_ids) - len(a_ids)}, past images {images})')
    rows_b = torch.tensor(m[:v_a['n']])
    hb = f_b['hidden'][rows_b]
    if float((f_b['embeds'][torch.tensor(m[1:v_a['n'] + 1])] - v_a['e']).abs().max()) > 1e-4:
        raise ValueError('Input embeddings differ between the aligned rows')
    gen = torch.arange(v_a['n']) >= v_a['start']
    h_s1 = v_a['h'].clone()
    h_s1[gen] = hb[gen]
    if not torch.equal(v_a['target'], v_b['target'][rows_b]):
        raise ValueError('Scored targets differ between the aligned rows')
    out = {}
    res = {}
    for name, kw, vv in (('A', {}, v_a), ('S1', dict(h=h_s1), v_a), ('S2', dict(h=hb), v_a), ('C', {}, v_c), ('B', {}, v_b)):
        hit, length_, r, _ = evaluate(drafter, vv, **kw)
        out[f'hits_{name}'], out[f'chain_{name}'] = int(hit.sum()), int(length_.sum())
        res[name] = r[0][0]
    rows = (v_a['target'] >= 0).nonzero().ravel()
    shift = ((v_a['h'][rows] - hb[rows]).norm(dim=-1) / v_a['h'][rows].norm(dim=-1)).tolist()
    top2 = res['S2'].topk(2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).tolist()
    pred_a, pred_s2 = res['A'].argmax(-1), res['S2'].argmax(-1)
    target = v_a['target'][rows]
    ids = v_a['ids'].tolist()
    group, spans, seg, tturns, current = turn_groups(ids)
    classes = copy_classes(ids, v_a['start'], rows.tolist(), seg, tturns, current)
    for k in range(rows.numel()):
        toks(dict(benchmark=item['benchmark'], task_id=item['task_id'], turn=item['turn'], shift=shift[k], margin=margin[k],
                  flip=bool(pred_a[k] != pred_s2[k]), hit_A=bool(pred_a[k] == target[k]), hit_S2=bool(pred_s2[k] == target[k]),
                  copy_class=classes[k][0]))
    rec(dict(kind='e3', benchmark=item['benchmark'], task_id=item['task_id'], turn=item['turn'], scored=int(rows.numel()),
             past_images=images, tokens_A=len(f_c['full_ids']), tokens_B=len(f_b['full_ids']), prefill_seconds=seconds,
             mean_relative_shift_reply=float(((v_a['h'][gen] - hb[gen]).norm(dim=-1) / v_a['h'][gen].norm(dim=-1)).mean()),
             mean_relative_shift_prompt=float(((v_a['h'][~gen] - hb[~gen]).norm(dim=-1) / v_a['h'][~gen].norm(dim=-1)).mean()), **out))


# ---------------------------------------------------------------- shards, summary

def shard_plan(units, shards):
    cost = []
    for u in units:
        if u['benchmark'] == 'crafter':
            c = 3 * len(json.dumps(u['request']['messages']))
        else:
            c = len(json.dumps(u['requests'][u['last']]['messages'])) * (1 + 2 * len(PLAN_E3.get(u['benchmark'], [])))
        cost.append(c)
    load, assign = [0] * shards, [[] for _ in range(shards)]
    for i in sorted(range(len(units)), key=lambda i: -cost[i]):
        k = min(range(shards), key=lambda k: load[k])
        load[k] += cost[i]
        assign[k].append(i)
    return assign


PLAN_E3 = {}


def run_shard(out, index):
    import torch
    run = json.loads((out / 'run.json').read_text())
    cores = run['shard_cores'][index]
    os.sched_setaffinity(0, cores)
    torch.set_num_threads(len(cores))
    os.environ['PROBE_GRAY_DIR'] = str(out / 'results' / 'gray-images')
    from scripts.cause_analysis.run_hidden_history_features import cpu_backend
    b = cpu_backend()
    for p in list(b.draft.parameters()) + list(b.head.parameters()):
        p.requires_grad_(False)
    drafter = Drafter(b)
    plan = PLAN[run['run_type']]
    units = units_of(run)
    mine = [units[i] for i in run['shard_units'][index]]
    with (out / 'results' / f'shard{index}-records.jsonl').open('x') as rf, (out / 'results' / f'shard{index}-tokens.jsonl').open('x') as tf:
        def rec(x):
            rf.write(json.dumps(x) + '\n')
            rf.flush()

        def toks(x):
            tf.write(json.dumps(x) + '\n')
        for k, u in enumerate(mine):
            started = time.perf_counter()
            if u['benchmark'] == 'crafter':
                e3(b, drafter, u, None, Path(os.environ['PROBE_GRAY_DIR']), rec, toks)
            else:
                trajectory_unit(b, drafter, u, plan, rec, toks)
            tf.flush()
            rec(dict(kind='unit_done', benchmark=u['benchmark'], task_id=u['task_id'], seconds=time.perf_counter() - started))
            write(out / 'results' / f'shard{index}-live.json', dict(at=now(), done=k + 1, units=len(mine), last=u['task_id']))
    return 0


def frac(a, b):
    return a / b if b else None


def summarize(out, run):
    recs = [json.loads(l) for p in sorted((out / 'results').glob('shard*-records.jsonl')) for l in p.open()]
    toks = [json.loads(l) for p in sorted((out / 'results').glob('shard*-tokens.jsonl')) for l in p.open()]
    plan = PLAN[run['run_type']]
    s = dict(rules=RULES)
    # E1
    e1 = {}
    for bench in ('balrog', 'sokoban'):
        rows = [r for r in recs if r['kind'] == 'e1' and r['benchmark'] == bench]
        if not rows:
            continue
        by_turn = []
        for t in plan['turns'][bench]:
            rr = [r for r in rows if r['turn'] == t]
            sc = sum(r['scored'] for r in rr)
            w = lambda f: sum(f(r) * r['scored'] for r in rr) / sc
            cp = defaultdict(float)
            for r in rr:
                for k, x in r['copy'].items():
                    cp[k] += x
            by_turn.append(dict(turn=t, requests=len(rr), scored=sc, mean_tokens=sum(r['tokens'] for r in rr) / len(rr),
                                top1_full=100 * sum(r['hits_full'] for r in rr) / sc, top1_recent2=100 * sum(r['hits_recent2'] for r in rr) / sc,
                                chain_full=sum(r['chain_full'] for r in rr) / sc, chain_recent2=sum(r['chain_recent2'] for r in rr) / sc,
                                mass={g: w(lambda r: r['mass'][g]) for g in GROUPS}, entropy=w(lambda r: r['entropy']),
                                clean_share=frac(cp['n_clean'], sum(cp[f'n_{k}'] for k in ('clean', 'stale_conflict', 'recent_conflict', 'old_only', 'novel'))),
                                clean_miss_rate=frac(cp['miss_clean'], cp['n_clean']),
                                source_mass_hit=frac(cp['source_mass_hit'], cp['n_clean_hit']), source_mass_miss=frac(cp['source_mass_miss'], cp['n_clean_miss'])))
        first, last = by_turn[0], by_turn[-1]
        near = lambda x: x['mass']['recent2'] + x['mass']['current']
        drop = 1 - near(last) / near(first)
        tasks = defaultdict(lambda: defaultdict(float))
        for r in rows:
            for k in ('source_mass_hit', 'source_mass_miss', 'n_clean_hit', 'n_clean_miss'):
                tasks[r['task_id']][k] += r['copy'].get(k, 0.0)
        both = [t for t in tasks.values() if t['n_clean_hit'] and t['n_clean_miss']]
        lower = sum(t['source_mass_miss'] / t['n_clean_miss'] < t['source_mass_hit'] / t['n_clean_hit'] for t in both)
        e1[bench] = dict(by_turn=by_turn, near_mass_relative_drop=drop, tasks_with_hits_and_misses=len(both),
                         tasks_miss_source_mass_lower=lower,
                         verdict=bool(drop >= 0.30 and both and lower >= 0.75 * len(both)))
    s['E1'] = e1
    # E2
    e2 = {}
    for bench in ('balrog', 'sokoban'):
        rows = [r for r in recs if r['kind'] == 'e2' and r['benchmark'] == bench]
        if not rows:
            continue
        cells = defaultdict(lambda: [0, 0, 0, 0])
        for r in rows:
            key = (str(r['n_older']), r['mode'])
            c = cells[key]
            c[0] += r['hits']; c[1] += r['chain']; c[2] += r['scored']; c[3] += 1
        table = {f'{n}/{m}': dict(requests=c[3], scored=c[2], top1=100 * c[0] / c[2], chain=c[1] / c[2]) for (n, m), c in cells.items()}
        # requests must share the same N set to compare; N values missing for some requests (k > older turns) are reported with their counts
        curve = {}
        for mode in ('adjacent', 'random'):
            pts = []
            for n in plan['n_older']:
                key = f'{n}/any' if n in (0, 'all') else f'{n}/{mode}'
                if key in table:
                    pts.append((n, table[key]['top1'], table[key]['requests']))
            curve[mode] = pts
        complete = {mode: [p for p in pts if p[2] == max(q[2] for q in pts)] for mode, pts in curve.items()}
        mono = {mode: all(b_[1] <= a_[1] for a_, b_ in zip(pts, pts[1:])) for mode, pts in complete.items()}
        rise = {mode: max([b_[1] - a_[1] for a_, b_ in zip(pts, pts[1:])] or [0.0]) for mode, pts in complete.items()}
        gaps = [abs(table[f'{n}/adjacent']['top1'] - table[f'{n}/random']['top1']) for n in plan['n_older']
                if f'{n}/adjacent' in table and f'{n}/random' in table]
        e2[bench] = dict(cells=table, curves=curve, monotone_on_requests_with_every_n=mono, largest_rise=rise,
                         largest_mode_gap=max(gaps) if gaps else None,
                         verdict=bool(all(mono.values()) and (not gaps or max(gaps) < 1.0)))
    s['E2'] = e2
    # E3
    e3s = {}
    for bench in ('sokoban', 'crafter'):
        rows = [r for r in recs if r['kind'] == 'e3' and r['benchmark'] == bench]
        if not rows:
            continue
        sc = sum(r['scored'] for r in rows)
        top = {c: 100 * sum(r[f'hits_{c}'] for r in rows) / sc for c in ('A', 'S1', 'S2', 'C', 'B')}
        chain = {c: sum(r[f'chain_{c}'] for r in rows) / sc for c in ('A', 'S1', 'S2', 'C', 'B')}
        total, feature = top['B'] - top['A'], top['S2'] - top['A']
        per_task = defaultdict(lambda: defaultdict(int))
        for r in rows:
            for c in ('A', 'S2', 'B'):
                per_task[r['task_id']][c] += r[f'hits_{c}']
        e3s[bench] = dict(requests=len(rows), scored=sc, top1=top, chain_length=chain, total_B_minus_A=total, feature_S2_minus_A=feature,
                          position_length_B_minus_S2=top['B'] - top['S2'], reply_rows_S1_minus_A=top['S1'] - top['A'],
                          content_A_minus_C=top['A'] - top['C'], feature_share_of_total=frac(feature, total),
                          tasks=len(per_task), tasks_feature_part_positive=sum(t['S2'] > t['A'] for t in per_task.values()),
                          mean_relative_shift_reply=sum(r['mean_relative_shift_reply'] for r in rows) / len(rows),
                          mean_past_images=sum(r['past_images'] for r in rows) / len(rows))
    ok = [b_ for b_, x in e3s.items() if x['feature_S2_minus_A'] >= 2.0 and x['total_B_minus_A'] > 0 and x['feature_S2_minus_A'] >= x['total_B_minus_A'] / 3]
    s['E3'] = dict(benchmarks=e3s, environments_passing=ok, verdict=len(ok) >= 2)
    # E5
    e5 = {}
    for bench in sorted({t['benchmark'] for t in toks}):
        tt = sorted((t for t in toks if t['benchmark'] == bench), key=lambda t: t['shift'] / max(t['margin'], 1e-6))
        q = []
        for k in range(5):
            part = tt[k * len(tt) // 5:(k + 1) * len(tt) // 5]
            q.append(dict(tokens=len(part), ratio_max=part[-1]['shift'] / max(part[-1]['margin'], 1e-6) if part else None,
                          flip_rate=frac(sum(t['flip'] for t in part), len(part)),
                          harmful_flip_rate=frac(sum(t['flip'] and t['hit_S2'] and not t['hit_A'] for t in part), len(part))))
        kinds = defaultdict(lambda: [0, 0])
        for t in tt:
            key = 'copyable' if t['copy_class'] in ('clean', 'stale_conflict', 'recent_conflict', 'old_only') else t['copy_class']
            kinds[key][0] += t['flip']; kinds[key][1] += 1
        rates = [x['flip_rate'] for x in q]
        e5[bench] = dict(tokens=len(tt), quintiles=q, flip_rate_by_class={k: dict(tokens=v[1], flip_rate=v[0] / v[1]) for k, v in kinds.items()},
                         verdict=bool(None not in rates and rates[-1] > 0 and rates[-1] >= 3 * rates[0]
                                      and all(b_ >= a_ for a_, b_ in zip(rates, rates[1:]))))
    s['E5'] = e5
    pre = [r for r in recs if r['kind'] == 'prefill']
    s['workload'] = dict(trajectory_prefills=len(pre), e1_requests=sum(r['kind'] == 'e1' for r in recs), e2_cells=sum(r['kind'] == 'e2' for r in recs),
                         e3_requests=sum(r['kind'] == 'e3' for r in recs), e5_tokens=len(toks),
                         prefill_seconds_per_1k_tokens=frac(sum(r['seconds'] for r in pre), sum(r['tokens'] for r in pre) / 1000))
    write(out / 'results' / 'root-cause.json', s, exclusive=True)
    return s


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, summary = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        procs = []
        for k in range(len(run['shard_units'])):
            log = open(out / 'results' / f'shard{k}.log', 'x')
            threads = str(len(run['shard_cores'][k]))
            env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads, CUDA_VISIBLE_DEVICES='')
            procs.append((subprocess.Popen([sys.executable, '-B', '-u', __file__, 'shard', '--run-dir', str(out), '--index', str(k)],
                                           stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env), log))
        codes = [p.wait() for p, _ in procs]
        for _, log in procs:
            log.close()
        if any(codes):
            raise RuntimeError(f'Shard exit codes {codes}; see results/shard*.log')
        summary = summarize(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
          workload=summary.get('workload'), verdicts={k: (v.get('verdict') if k == 'E3' else {b_: x['verdict'] for b_, x in v.items()})
                                                      for k, v in summary.items() if k in ('E1', 'E2', 'E3', 'E5')},
          root_cause=str(out / 'results' / 'root-cause.json') if code == 0 else None, raw_results=str(out / 'results')))
    print(json.dumps(summary.get('workload'), indent=1))
    return code


def prepare(run_type, shards, threads):
    out, run = archive(run_type, 'root-cause-probes', 'profile')
    directory(out / 'results', '# results\n\n[root-cause.json](root-cause.json): E1, E2, E3 and E5 per benchmark with their decision rules and '
              'verdicts. shardK-records.jsonl: one record per request and probe (kind prefill, e1, e2, e3, unit_done); shardK-tokens.jsonl: '
              'the E5 per-token rows; shardK.log and shardK-live.json: shard logs and progress; [gray-images/](gray-images/README.md): '
              'the gray images of condition C.')
    directory(out / 'results' / 'gray-images', '# gray-images\n\nUniform gray PNGs (RGB 128,128,128), one per past-image size, used in '
              'condition C of E3. No subdirectories.')
    plan = PLAN[run_type]
    run.update(run_type=run_type)
    units = units_of(run)
    PLAN_E3.update(plan['e3'])
    assign = shard_plan(units, shards)
    physical = [list(range(0, 26)), list(range(26, 52))]  # NUMA node 0 / 1 physical cores
    cores = []
    for k in range(shards):
        node = physical[k % 2]
        per = len(node) // ((shards + 1) // 2)
        part = k // 2
        cores.append(node[part * per:(part + 1) * per][:threads])
    paths = [Path(__file__), ROOT / 'scripts/cause_analysis/runs.py', ROOT / 'scripts/cause_analysis/run_hidden_history_features.py',
             ROOT / 'scripts/method/analyze_blank_control.py', ROOT / 'scripts/method/calibrate_feature_offset.py',
             ROOT / 'scripts/method/rectifier_drafters.py', ROOT / 'scripts/method/extract_rectifier_data.py',
             ROOT / 'scripts/method/analyze_feature_drift.py', ROOT / 'sdbench/backends/hivis.py', ROOT / 'sdbench/backends/qwen.py',
             ROOT / 'sdbench/runtime.py', ROOT / 'third_party/HiViS/hivis/model/cnets_hivis.py', ROOT / 'third_party/HiViS/hivis/model/utils_hivis.py']
    inputs = [BALROG_MANIFEST, SOKOBAN_COHORT / 'inputs.jsonl', SOKOBAN_COHORT / 'tasks.json']
    run.update(purpose='Root-cause probes E1, E2, E3 and E5 (paper 2.3.5-2.3.6; Qwen2.5-VL-7B + HiViS, teacher-forced, CPU FP32): drafter '
               'attention by turn group and at clean-copy positions, accuracy as older turns are added back, the feature part of the '
               'past-image effect and when the shift flips the drafter. No decoding.',
               question='Why does the drafter lose accuracy in long multimodal histories: attention dilution (C1) and target-feature shift (C3)?',
               design='docs/research/agent-sd-cause-analysis.md section 2.3.7 (E1, E2, E3, E5)', plan=plan, decision_rules=RULES,
               units=[dict(benchmark=u['benchmark'], task_id=u['task_id'], turn=u.get('turn', u.get('last'))) for u in units],
               shard_units=assign, shard_cores=cores, seed='E2 random selection: random.Random(f"{task_id}|{turn}|{N}")',
               models=dict(target='models/Qwen2.5-VL-7B-Instruct', worker=str(SOKOBAN_COHORT / 'workers/hivis.json')),
               device='cpu', dtype='float32',
               budget=dict(gpu_count=0, cpu_cores=sum(len(c) for c in cores), shards=shards,
                           model_calls='one target prefill per trajectory, plus two per E3 request (no past images, gray images)',
                           wall_clock_limit=None, retries=0),
               acceptance='Every unit processed by its shard with exit 0; every used turn is a token prefix of the last request; gray-image '
                          'rows identical to the full request; rows without past images align with one extra row per past image; '
                          'recomputed drafter attention reproduces the layer output (relative error <= 1e-3); root-cause.json written.',
               input_hashes={str(p.relative_to(ROOT)): digest(p) for p in inputs},
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, [str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], shard_units=[len(a) for a in assign])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute', 'shard'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--threads-per-shard', type=int, default=13)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.shards, args.threads_per_shard))
    if args.action == 'shard':
        PLAN_E3.update(PLAN[json.loads((args.run_dir / 'run.json').read_text())['run_type']]['e3'])
        raise SystemExit(run_shard(args.run_dir, args.index))
    raise SystemExit(execute(args.run_dir))
