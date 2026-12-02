"""Qwen3.5-9B feasibility, stage A (docs/research/qwen35-feasibility.md): accepted length and losslessness of the two
training-free, non-EAGLE drafters of Qwen3.5 on long agent histories.

prepare --run-type debug --gpus 0,1   select the 24 requests, archive the run, reserve the GPUs for the 50-task queue, launch
recheck --source DIR --gpus 0,1       settle rule 1 of a run: FP32 target on BF16 mismatches, BF16 rerun of failed requests
execute --run-dir DIR                  (launcher) one lane per GPU, then summarize
lane    --run-dir DIR --lane I --gpu G (subprocess) AR, MTP chain and DFlash block decoding of the lane's requests
summarize --run-dir DIR                apply the decision rules written before the run

Requests come from the Qwen3-VL frozen data (images and history text); Qwen3.5 writes its own replies, non-thinking,
greedy, at most MAX_NEW tokens. Hugging Face forward in BF16 (transformers 5.15, envs/qwen35); nothing is timed for
speed claims.

Methods (greedy, chain verification; every output is compared with AR token by token):
- ar: one token per target step.
- mtp: Qwen3.5's own MTP layer (weights `mtp.*`, ignored by transformers, loaded here). Forward as in vLLM
  qwen3_next_mtp: norm(embedding) and norm(target final hidden) are concatenated, projected by fc, passed through
  one full-attention decoder layer and the final norm; lm_head is the target's. Entry i takes token x_{i+1}, the
  target hidden of position i and position i; further chain steps feed back the MTP output. MTP_K drafts per cycle.
- dflash: z-lab DFlash draft (dflash 0.1.0 DFlashDraftModel), loop as in dflash.model.dflash_generate: features of
  target layers target_layer_ids, block of BLOCK tokens (last accepted token, then mask tokens).

Target state rollback: transformers 5.15 crops the KV of full-attention layers and the conv state of the Gated
DeltaNet layers, but not their recurrent state (update_recurrent_state only copies the new state in). Before each
verification the recurrent states are copied; when fewer than all block tokens are committed, the cache is cropped
back, the copies are restored and the committed tokens are forwarded again. Without this the next verification
would start from a state that has absorbed rejected tokens.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import now, write
from scripts.method import runs

MODEL = ROOT / 'models/Qwen3.5-9B'
DFLASH = ROOT / 'models/Qwen3.5-9B-DFlash'
PYTHON = ROOT / 'envs/qwen35/bin/python'
RESERVE = ROOT / 'outputs/tmp/formal/20261113-114500-main-tables-50-queue/reserve.json'
PENDING = 'pending-qwen35-feasibility'  # reservation written by hand while GPUs are being freed
DATA = {  # Qwen3-VL frozen data; the first two full-length (64-turn) tasks are screening tasks of the method design
    'balrog': 'outputs/data/balrog-qwen3vl/20261108-125608-rollout-qwen3vl-balrog-b8dd1f',
    'sokoban': 'outputs/data/sokoban-qwen3vl/20261108-125609-rollout-qwen3vl-sokoban-da0fca.20261112-172358-5768d3',
    'crafter': 'outputs/data/crafter-qwen3vl/20261108-214924-rollout-qwen3vl-crafter-d1327c.20261112-215227-2ef521',
}
TURNS = {'early': (3, 5), 'late': (56, 60)}  # turn_id (0-based)
MAX_NEW = 1024
MTP_K = 3
METHODS = ('ar', 'mtp', 'dflash')
RULES = {  # written before the run (docs/research/qwen35-feasibility.md §4)
    'lossless': 'every drafter output equals AR token by token (BF16; mismatches are rechecked in FP32)',
    'usable': 'some drafter has late-turn mean accepted length >= 2.0, bonus token excluded',
    'degradation': 'some drafter has late-turn mean accepted length more than 10% below its early-turn mean',
}
# Stage A2 (docs/research/qwen35-feasibility.md §7): only replies that are new text, not copies of earlier replies
NOVEL_DATA = {  # benchmark: (frozen data, first late turn)
    'crafter': (DATA['crafter'], 40),
    'osworld': ('outputs/data/osworld-qwen25/20261110-153128-rollout-qwen25-osworld-cd4c2e', 30),
}
NOVEL_JACCARD = 0.5  # a reply is new when its word-trigram Jaccard with every earlier reply of the history is below this
OSWORLD_PIXELS = (3136, 262144)  # min/max pixels of the Qwen2.5 OSWorld rollout
RULES_NOVEL = {
    'lossless': RULES['lossless'],
    'degradation': 'on requests whose Qwen3.5 AR reply is new text, some drafter has late mean accepted length more than '
                   '10% below its early mean (Crafter and OSWorld pooled); fewer than 8 late requests: insufficient',
}


def message_text(m):
    c = m['content']
    return (c if isinstance(c, str) else ''.join(b.get('text', '') for b in c if b['type'] == 'text')).strip()


def trigrams(text):
    w = text.split()
    return {tuple(w[i:i + 3]) for i in range(max(1, len(w) - 2))}


def max_jaccard(text, earlier):
    g = trigrams(text)
    return max((len(g & h) / max(1, len(g | h)) for h in map(trigrams, earlier)), default=0.0)


def novel_turns(bench):
    """Per task: the late turns whose reply (in the final history) is new text against all earlier replies."""
    rel, first = NOVEL_DATA[bench]
    out = []
    for task in json.loads((ROOT / rel / 'manifest.json').read_text())['tasks']:
        lines = Path(task['task_file']).read_text().splitlines()
        if len(lines) < first + 2:
            continue
        replies = [message_text(m) for m in json.loads(lines[-1])['conditions']['full_history']['messages'] if m['role'] == 'assistant']
        novel = [i for i in range(first, len(replies)) if max_jaccard(replies[i], replies[:i]) < NOVEL_JACCARD]
        out.append(dict(task=task, novel=novel))
    return out


def select_novel():
    rows = []
    for bench in NOVEL_DATA:
        for item in novel_turns(bench):
            if not item['novel']:
                continue
            task = item['task']
            lines = Path(task['task_file']).read_text().splitlines()
            for phase, turn in [('early', 3)] + [('late', t) for t in item['novel'][-2:]]:
                request = json.loads(lines[turn])['conditions']['full_history']
                assert request['turn_id'] == turn, (task['task_file'], turn)
                rows.append(dict(id=request['request_id'], benchmark=bench, task_id=task['task_id'], rank=task['rank'],
                                 turn=turn, phase=phase, task_file=task['task_file'], line=turn))
    return rows


def select():
    rows = []
    for bench, rel in DATA.items():
        manifest = json.loads((ROOT / rel / 'manifest.json').read_text())
        for task in [t for t in manifest['tasks'] if t['turns'] == 64][:2]:
            lines = Path(task['task_file']).read_text().splitlines()
            for phase, turns in TURNS.items():
                for turn in turns:
                    request = json.loads(lines[turn])['conditions']['full_history']
                    assert request['turn_id'] == turn, (task['task_file'], turn)
                    rows.append(dict(id=request['request_id'], benchmark=bench, task_id=task['task_id'], rank=task['rank'],
                                     turn=turn, phase=phase, task_file=task['task_file'], line=turn))
    return rows


# ---------------------------------------------------------------- models

def load(dtype_name, draft_dtype_name=None):
    import torch
    from torch import nn
    from safetensors import safe_open
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
    from dflash import DFlashDraftModel
    dtype = getattr(torch, dtype_name)
    ddtype = getattr(torch, draft_dtype_name or dtype_name)  # drafter precision never affects losslessness
    processor = AutoProcessor.from_pretrained(MODEL)
    # loaded on CPU, then moved (device_map needs accelerate, which envs/qwen35 does not have)
    target = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=dtype, attn_implementation='sdpa').to('cuda').eval()
    draft = DFlashDraftModel.from_pretrained(DFLASH, dtype=ddtype).to('cuda').eval()
    cfg = target.config.text_config

    class MTP(nn.Module):
        def __init__(self):
            super().__init__()
            h = cfg.hidden_size
            self.fc = nn.Linear(2 * h, h, bias=False)
            self.pre_fc_norm_embedding = Qwen3_5RMSNorm(h, eps=cfg.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen3_5RMSNorm(h, eps=cfg.rms_norm_eps)
            self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, cfg.layer_types.index('full_attention'))])
            self.layers[0].self_attn.layer_idx = 0  # its own one-layer cache
            self.norm = Qwen3_5RMSNorm(h, eps=cfg.rms_norm_eps)

    mtp = MTP()
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    state = {}
    for shard in sorted({v for k, v in index.items() if k.startswith('mtp.')}):
        with safe_open(MODEL / shard, framework='pt') as f:
            state.update({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith('mtp.')})
    mtp.load_state_dict(state, strict=True)
    mtp = mtp.to(device='cuda', dtype=ddtype).eval()
    return processor, target, draft, mtp


class Runner:
    def __init__(self, processor, target, draft, mtp):
        import torch
        self.torch, self.processor, self.target, self.draft, self.mtp = torch, processor, target, draft, mtp
        self.lm = target.model.language_model
        self.linear = [i for i, t in enumerate(self.lm.config.layer_types) if t == 'linear_attention']
        self.capture, self.captured = False, {}
        for i in draft.target_layer_ids:
            self.lm.layers[i].register_forward_hook(self._hook(i))
        # The ModelScope copy has no generation_config.json: stop at <|im_end|> (tokenizer eos) and <|endoftext|>
        tok = processor.tokenizer
        self.stop = {tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')}
        self.scale = float(getattr(draft.config, 'dflash_config', {}).get('input_embedding_scale', 1.0))
        self.tdtype, self.ddtype = target.dtype, draft.dtype

    def _hook(self, i):
        def hook(module, args, output):
            if self.capture:
                self.captured[i] = output if not isinstance(output, tuple) else output[0]
        return hook

    def encode(self, request, benchmark=None):
        from sdbench.runtime import prepare_messages
        messages, _ = prepare_messages(request['messages'])
        extra = {}
        if benchmark == 'osworld':
            extra['size'] = {'shortest_edge': OSWORLD_PIXELS[0], 'longest_edge': OSWORLD_PIXELS[1]}
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        images = [b['image'] for m in messages for b in m['content'] if b['type'] == 'image']
        inputs = self.processor(text=[text], images=images or None, return_tensors='pt', **extra)
        return inputs.to('cuda')

    def cache(self, record):
        from transformers import DynamicCache
        cache = DynamicCache(config=self.target.config)
        if record:
            cache.activate_past_recording()
        return cache

    def forward(self, cache, capture=False, **inputs):
        """Target forward; returns the final normed hidden states (all positions) and the context features."""
        self.capture, self.captured = capture, {}
        out = self.target.model(**inputs, past_key_values=cache, use_cache=True)
        self.capture = False
        feats = self.torch.cat([self.captured[i] for i in self.draft.target_layer_ids], -1) if capture else None
        return out.last_hidden_state, feats

    def logits(self, hidden):
        return self.target.lm_head(hidden.to(self.tdtype)).float()

    @staticmethod
    def crop_to(cache, length):
        cache.crop(-(cache.get_seq_length() - length))

    def snapshot(self, cache):
        return [cache.layers[i].recurrent_states[0].clone() for i in self.linear]

    def commit(self, cache, start, block, produced, snap):
        """Keep the first `produced` tokens of the verified block in the target cache (see module docstring)."""
        size = block.shape[1]
        if produced < size:
            self.crop_to(cache, start)
            for i, s in zip(self.linear, snap):
                cache.layers[i].recurrent_states[0].copy_(s)
            self.forward(cache, input_ids=block[:, :produced])
        self.crop_to(cache, start + produced)  # also trims recorded conv states to the kernel size

    def prefill(self, inputs, record, capture):
        self.target.model.rope_deltas = None
        cache = self.cache(False)
        hidden, feats = self.forward(cache, capture=capture, **inputs)
        if record:  # the prompt is never cropped; recording it would keep full conv states (OOM on a 41K prompt, f51c0b)
            cache.activate_past_recording()
        return cache, hidden, feats

    def finish(self, tokens, new):
        """Append new tokens; returns True when a stop token or the length limit is reached."""
        for t in new:
            tokens.append(t)
            if t in self.stop or len(tokens) >= MAX_NEW:
                return True
        return False

    def ar(self, inputs):
        torch = self.torch
        cache, hidden, _ = self.prefill(inputs, record=False, capture=False)
        tokens = []
        token = int(self.logits(hidden[:, -1:]).argmax(-1))
        while not self.finish(tokens, [token]):
            hidden, _ = self.forward(cache, input_ids=torch.tensor([[token]], device='cuda'))
            token = int(self.logits(hidden).argmax(-1))
        return tokens, []

    def dflash(self, inputs):
        torch, draft = self.torch, self.draft
        n = inputs['input_ids'].shape[1]
        cache, hidden, ctx = self.prefill(inputs, record=True, capture=True)
        dcache = DynamicCacheFor(draft.config)
        tokens, accepted = [], []
        last = int(self.logits(hidden[:, -1:]).argmax(-1))
        done = self.finish(tokens, [last])
        start, embed = n, self.target.get_input_embeddings().weight
        while not done:
            size = draft.block_size
            block = torch.full((1, size), draft.mask_token_id, dtype=torch.long, device='cuda')
            block[0, 0] = last
            noise = (torch.nn.functional.embedding(block, embed) * self.scale).to(self.ddtype)
            pos = torch.arange(start - ctx.shape[1], start + size, device='cuda')[None]
            dh = draft(target_hidden=ctx.to(self.ddtype), noise_embedding=noise, position_ids=pos, past_key_values=dcache,
                       use_cache=True)[:, 1 - size:, :]
            self.crop_to(dcache, start)
            block[:, 1:] = draft.compute_logits(dh.to(self.tdtype), self.target.lm_head).argmax(-1)
            snap = self.snapshot(cache)
            hidden, feats = self.forward(cache, capture=True, input_ids=block)
            post = self.logits(hidden).argmax(-1)
            acc = int((block[:, 1:] == post[:, :-1]).cumprod(1).sum())
            accepted.append(acc)
            last = int(post[0, acc])
            done = self.finish(tokens, block[0, 1:acc + 1].tolist() + [last])
            produced = acc + 1
            if not done:
                self.commit(cache, start, block, produced, snap)
            start += produced
            ctx = feats[:, :produced]
        return tokens, accepted

    def mtp_step(self, cache, ids, hidden, pos, mask=None):
        m, torch = self.mtp, self.torch
        e = m.pre_fc_norm_embedding(self.target.get_input_embeddings()(ids).to(self.ddtype))
        x = m.fc(torch.cat([e, m.pre_fc_norm_hidden(hidden.to(self.ddtype))], -1))
        pe = self.lm.rotary_emb(x, pos)
        x = m.layers[0](x, position_embeddings=pe, attention_mask=mask, past_key_values=cache)
        return m.norm(x)

    def text_pos(self, first, count, delta):
        torch = self.torch
        p = torch.arange(first, first + count, device='cuda') + delta
        return p.view(1, 1, -1).expand(3, 1, -1)

    def mtp_chain(self, cache, out, last, start, delta):
        """Feed the MTP output back for MTP_K - 1 further drafts; the entries they add are cropped afterwards."""
        drafts = [int(self.logits(out[:, -1:]).argmax(-1))]
        hidden = out[:, -1:]
        for j in range(1, MTP_K):
            ids = self.torch.tensor([[drafts[-1]]], device='cuda')
            hidden = self.mtp_step(cache, ids, hidden, self.text_pos(start + j - 1, 1, delta))
            drafts.append(int(self.logits(hidden).argmax(-1)))
        self.crop_to(cache, start)
        return drafts

    def mtp_run(self, inputs):
        torch = self.torch
        from transformers import DynamicCache
        ids = inputs['input_ids']
        n = ids.shape[1]
        pos3d, delta = self.target.model.get_rope_index(
            ids, image_grid_thw=inputs.get('image_grid_thw'), attention_mask=inputs.get('attention_mask'),
            mm_token_type_ids=inputs.get('mm_token_type_ids'))
        delta = int(delta.view(-1)[0])
        cache, hidden, _ = self.prefill(inputs, record=True, capture=False)
        tokens, accepted = [], []
        last = int(self.logits(hidden[:, -1:]).argmax(-1))
        done = self.finish(tokens, [last])
        mcache = DynamicCache()
        shifted = torch.cat([ids[:, 1:], torch.tensor([[last]], device='cuda')], 1)
        out = self.mtp_step(mcache, shifted, hidden, pos3d)
        start = n  # index of `last`, the next target input
        while not done:
            drafts = self.mtp_chain(mcache, out, last, start, delta)
            block = torch.tensor([[last] + drafts], device='cuda')
            snap = self.snapshot(cache)
            hidden, _ = self.forward(cache, input_ids=block)
            post = self.logits(hidden).argmax(-1)
            acc = int((block[:, 1:] == post[:, :-1]).cumprod(1).sum())
            accepted.append(acc)
            last = int(post[0, acc])
            done = self.finish(tokens, block[0, 1:acc + 1].tolist() + [last])
            produced = acc + 1
            if done:
                break
            self.commit(cache, start, block, produced, snap)
            # MTP entries for the committed positions start..start+acc: tokens x_{i+1}, target hidden of i
            q = produced
            kv = start + q
            mask = (torch.arange(kv, device='cuda')[None, :] <= (start + torch.arange(q, device='cuda'))[:, None])[None, None]
            nxt = torch.tensor([block[0, 1:produced].tolist() + [last]], device='cuda')
            out = self.mtp_step(mcache, nxt, hidden[:, :q], self.text_pos(start, q, delta), mask=mask if q > 1 else None)
            start += produced
        return tokens, accepted


def DynamicCacheFor(config):
    from transformers import DynamicCache
    cache = DynamicCache(config=config)
    cache.activate_past_recording()
    return cache


# ---------------------------------------------------------------- run steps

def lane(out, index, gpu, dtype):
    import torch
    plan = json.loads((out / 'run.json').read_text())
    lane_plan = plan.get('lane_plan', [{}] * plan['lanes'])[index]
    rows = [r for k, r in enumerate(plan['requests'])
            if (r['id'] in lane_plan['ids'] if 'ids' in lane_plan else k % plan['lanes'] == index)]
    dtype, draft_dtype = lane_plan.get('dtype', dtype), lane_plan.get('draft_dtype')
    path = out / 'results' / f'lane{index}.jsonl'
    done = {json.loads(l)['id'] for l in path.read_text().splitlines()} if path.exists() else set()
    print(now(), 'lane', index, 'gpu', gpu, 'requests', len(rows), 'done', len(done), flush=True)
    runner = Runner(*load(dtype, draft_dtype))
    with torch.inference_mode():
        for row in rows:
            if row['id'] in done:
                continue
            request = json.loads(Path(row['task_file']).read_text().splitlines()[row['line']])['conditions']['full_history']
            inputs = runner.encode(request, row['benchmark'])
            record = dict(row, dtype=dtype, draft_dtype=draft_dtype or dtype, prompt_tokens=int(inputs['input_ids'].shape[1]),
                          images=int(inputs['image_grid_thw'].shape[0]) if 'image_grid_thw' in inputs else 0)
            for method in METHODS:
                fn = {'ar': runner.ar, 'mtp': runner.mtp_run, 'dflash': runner.dflash}[method]
                for attempt in range(2):  # at most one retry per request (budget)
                    try:
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        tokens, acc = fn(inputs)
                        torch.cuda.synchronize()
                        record[method] = dict(tokens=tokens, accepted=acc, seconds=round(time.perf_counter() - t, 2))
                        break
                    except torch.OutOfMemoryError as e:
                        torch.cuda.empty_cache()
                        record[method] = dict(error=f'OOM: {e}'[:300], attempt=attempt)
            if 'tokens' in record['ar']:  # is the AR reply new text or a copy of an earlier reply? (stage A2)
                reply = runner.processor.tokenizer.decode(record['ar']['tokens'], skip_special_tokens=True).strip()
                record['ar_max_jaccard'] = round(max_jaccard(reply, [message_text(m) for m in request['messages']
                                                                      if m['role'] == 'assistant']), 4)
            for method in ('mtp', 'dflash'):
                if 'tokens' in record[method] and 'tokens' in record['ar']:
                    a, b = record['ar']['tokens'], record[method]['tokens']
                    record[method]['equal'] = a == b
                    record[method]['first_diff'] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                                                        None if len(a) == len(b) else min(len(a), len(b)))
            with path.open('a') as f:
                f.write(json.dumps(record) + '\n')
            brief = {m: (len(record[m].get('tokens', [])), record[m].get('equal'),
                         round(sum(record[m]['accepted']) / max(1, len(record[m]['accepted'])), 2) if record[m].get('accepted') else None)
                     for m in METHODS}
            print(now(), row['id'], record['prompt_tokens'], brief, flush=True)
            torch.cuda.empty_cache()


def load_records(out):
    return [json.loads(l) for p in sorted((out / 'results').glob('lane*.jsonl')) for l in p.read_text().splitlines()]


def summarize(out):
    plan = json.loads((out / 'run.json').read_text())
    if 'source_run' in plan:
        return summarize_recheck(out, plan)
    return judge(load_records(out), len(plan['requests']), novel=plan.get('sample') == 'novel')


def summarize_recheck(out, plan):
    """Stage A after the recheck: BF16 reruns replace failed records; BF16 mismatches are judged by the FP32 rerun."""
    base = {r['id']: r for r in load_records(ROOT / plan['source_run'])}
    new = load_records(out)
    base.update({r['id']: r for r in new if r['dtype'] == 'bfloat16'})
    fp32 = {r['id']: r for r in new if r['dtype'] == 'float32'}
    result = judge(list(base.values()), len(base), fp32, novel=plan.get('sample') == 'novel')
    result.update(source_run=plan['source_run'], recheck=dict(
        fp32={i: {m: dict(equal=r[m].get('equal'), first_diff=r[m].get('first_diff'), tokens=len(r[m].get('tokens', [])),
                          error=r[m].get('error')) for m in METHODS} for i, r in fp32.items()},
        bf16_rerun=[r['id'] for r in new if r['dtype'] == 'bfloat16']))
    return result


def judge(records, planned, fp32=None, novel=False):
    fp32 = fp32 or {}
    all_records = records
    if novel:  # analysis set: the target's own reply is new text (independent of the drafters)
        records = [r for r in records if r.get('ar_max_jaccard', 1.0) < NOVEL_JACCARD]
    benches = sorted({r['benchmark'] for r in records})
    stats = {}
    for method in ('mtp', 'dflash'):
        for phase in TURNS:
            ok = [r[method] for r in records if r['phase'] == phase and 'accepted' in r.get(method, {})]
            cycles = sum(len(m['accepted']) for m in ok)
            per_request = [sum(m['accepted']) / len(m['accepted']) for m in ok if m['accepted']]
            stats[f'{method}/{phase}'] = dict(requests=len(ok), cycles=cycles,
                mean_accepted_pooled=round(sum(sum(m['accepted']) for m in ok) / cycles, 3) if cycles else None,
                mean_accepted_per_request=round(sum(per_request) / len(per_request), 3) if per_request else None)
        for bench in benches:
            for phase in TURNS:
                ok = [r[method] for r in records if r['phase'] == phase and r['benchmark'] == bench and 'accepted' in r.get(method, {})]
                cycles = sum(len(m['accepted']) for m in ok)
                stats[f'{method}/{bench}/{phase}'] = round(sum(sum(m['accepted']) for m in ok) / cycles, 3) if cycles else None
    mismatches = [dict(id=r['id'], method=m, first_diff=r[m].get('first_diff'),
                       fp32_equal=fp32[r['id']][m].get('equal') if r['id'] in fp32 else None)
                  for r in all_records for m in ('mtp', 'dflash') if r.get(m, {}).get('equal') is False]
    unresolved = [x for x in mismatches if x['fp32_equal'] is not True]
    errors = [dict(id=r['id'], method=m, error=r[m]['error']) for r in all_records for m in METHODS if 'error' in r.get(m, {})]
    late = {m: stats[f'{m}/late']['mean_accepted_pooled'] for m in ('mtp', 'dflash')}
    early = {m: stats[f'{m}/early']['mean_accepted_pooled'] for m in ('mtp', 'dflash')}
    verdict = dict(
        lossless=not unresolved and not errors,
        usable=any(v is not None and v >= 2.0 for v in late.values()),
        degradation=any(late[m] is not None and early[m] and late[m] < 0.9 * early[m] for m in late))
    complete = len(all_records) == planned and not errors
    if novel:
        n_late = sum(r['phase'] == 'late' for r in records)
        verdict = dict(lossless=verdict['lossless'],
                       degradation=verdict['degradation'] if n_late >= 8 else 'insufficient')
    return dict(records=len(all_records), planned=planned, complete=complete, rules=RULES_NOVEL if novel else RULES,
                verdict=verdict, analysis_set=dict(novel_only=novel, requests=len(records),
                    late=sum(r['phase'] == 'late' for r in records), early=sum(r['phase'] == 'early' for r in records)),
                stats=stats, mismatches=mismatches, errors=errors,
                note='Pooled mean = accepted draft tokens / verification cycles in the phase, bonus token excluded; '
                     f'MTP drafts {MTP_K} tokens per cycle, DFlash 15 (block 16). BF16; lossless rule rechecks mismatches in FP32.')


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    procs = []
    for i, gpu in enumerate(run['gpus']):  # lane_plan (recheck) lists the same GPUs in lane order
        log = Path(run['logs']['launcher']).with_name(f'{out.name}.{run["launch_id"]}.lane{i}.log')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        procs.append(subprocess.Popen([str(PYTHON), __file__, 'lane', '--run-dir', str(out), '--lane', str(i),
                                       '--gpu', str(gpu), '--dtype', run['dtype']], env=env,
                                      stdout=open(log, 'x'), stderr=subprocess.STDOUT))
        print(now(), 'lane', i, 'gpu', gpu, 'pid', procs[-1].pid, 'log', log, flush=True)
    codes = [p.wait() for p in procs]
    summary = json.loads((out / 'summary.json').read_text())
    result = summarize(out)
    summary.update(result, state='finished' if all(c == 0 for c in codes) else 'failed', lane_exit_codes=codes,
                   exit_code=max(codes), check_passed=all(c == 0 for c in codes) and result['complete'], finished_at=now())
    write(out / 'summary.json', summary)  # the reservation stays until the results are read (FP32 recheck may need it)
    print(now(), json.dumps(result['verdict']), json.dumps(result['stats']), flush=True)
    return max(codes)


def prepare(run_type, gpus, dtype, sample='stage-a'):
    held = json.loads(RESERVE.read_text()) if RESERVE.exists() else None
    if held and not (held.get('run_tag') == PENDING and set(gpus) <= set(held['gpus'])):
        raise RuntimeError('reservation already exists: ' + RESERVE.read_text())
    rows = select() if sample == 'stage-a' else select_novel()
    out, run = runs.archive(run_type, 'qwen35-feasibility' + ('-novel' if sample == 'novel' else ''), purpose='eval')
    (out / 'results').mkdir()
    run.update(purpose=('Qwen3.5-9B feasibility stage A: MTP and DFlash accepted length and losslessness on 24 borrowed '
                        'Qwen3-VL agent requests (early vs late turns)' if sample == 'stage-a' else
                        f'Qwen3.5-9B feasibility stage A2: the same check on {len(rows)} Crafter/OSWorld requests whose late '
                        'reply is new text, not a copy of an earlier reply') + '; docs/research/qwen35-feasibility.md.',
               plan='docs/research/qwen35-feasibility.md', rules=RULES if sample == 'stage-a' else RULES_NOVEL, sample=sample,
               novel_jaccard=NOVEL_JACCARD, osworld_pixels=OSWORLD_PIXELS, gpus=gpus, lanes=len(gpus), dtype=dtype,
               max_new_tokens=MAX_NEW, mtp_k=MTP_K, enable_thinking=False, requests=rows,
               models={'target': str(MODEL.relative_to(ROOT)), 'dflash': str(DFLASH.relative_to(ROOT))},
               receipt='outputs/tmp/debug/20261113-121500-qwen35-download/receipt.json',
               environment=dict(python=str(PYTHON.relative_to(ROOT)), torch='2.9.1+cu128 (shared from envs/gemma)',
                                transformers='5.15.0', fla='0.6.0', dflash='0.1.0', safetensors='0.8.0'),
               budget='1-2 GPUs, at most 6 GPU-hours, at most one retry per request' if sample == 'stage-a' else
                      '1 GPU, at most 2 GPU-hours, at most one retry per request')
    write(RESERVE, dict(gpus=gpus, run_tag=out.name, created_at=now(), previous=held,
                        note=f'Qwen3.5 feasibility ({sample}); the 50-task queue leaves these GPUs alone (user 2026-11-13)'),
          exclusive=held is None)
    runs.seal(out, run, [PYTHON, 'scripts/method/qwen35_feasibility.py', 'execute', '--run-dir', out])
    runs.launch(out, run)
    print('run', out, '\ntmux', run['tmux_session'], '\nlog', run['logs']['launcher'], '\nstatus', run['logs']['status'])


def recheck(source, gpus):
    """Settle rule 1 of a stage-A run: FP32 target (BF16 drafters, which never affect losslessness) on the requests whose
    BF16 drafter output differed from AR, and a BF16 rerun of requests that failed (OOM fixed in prefill)."""
    held = json.loads(RESERVE.read_text()) if RESERVE.exists() else None
    if not held or held.get('run_tag') != source.name or not set(gpus) <= set(held['gpus']):
        raise RuntimeError('GPUs must be reserved by the source run: ' + (RESERVE.read_text() if held else 'no reservation'))
    summary = json.loads((source / 'summary.json').read_text())
    rows = {r['id']: r for r in json.loads((source / 'run.json').read_text())['requests']}
    mismatched = sorted({m['id'] for m in summary['mismatches']})
    failed = sorted({e['id'] for e in summary['errors']})
    lane_plan = [dict(gpu=gpus[0], dtype='float32', draft_dtype='bfloat16', ids=mismatched),
                 dict(gpu=gpus[1 % len(gpus)], dtype='bfloat16', ids=failed)]
    lane_plan = [l for l in lane_plan if l['ids']]
    out, run = runs.archive('debug', 'qwen35-feasibility-recheck', purpose='eval')
    (out / 'results').mkdir()
    run.update(purpose='Qwen3.5 stage A recheck of ' + source.name + ': FP32 target on BF16 mismatches, BF16 rerun of failed '
                       'requests; docs/research/qwen35-feasibility.md.',
               plan='docs/research/qwen35-feasibility.md', source_run=str(source.relative_to(ROOT)), rules=RULES,
               sample=json.loads((source / 'run.json').read_text()).get('sample', 'stage-a'),
               gpus=[l['gpu'] for l in lane_plan], lanes=len(lane_plan), lane_plan=lane_plan, dtype='bfloat16',
               max_new_tokens=MAX_NEW, mtp_k=MTP_K, enable_thinking=False,
               requests=[rows[i] for l in lane_plan for i in l['ids']],
               code_change='prefill no longer records conv states (OOM fix); drafter inputs cast to the drafter dtype',
               budget='within the stage-A budget of the source run')
    held.update(run_tag=out.name, previous_run=source.name)
    write(RESERVE, held)
    runs.seal(out, run, [PYTHON, 'scripts/method/qwen35_feasibility.py', 'execute', '--run-dir', out])
    runs.launch(out, run)
    print('run', out, '\ntmux', run['tmux_session'], '\nlog', run['logs']['launcher'], '\nstatus', run['logs']['status'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['prepare', 'recheck', 'execute', 'lane', 'summarize'])
    p.add_argument('--source', type=Path, help='recheck: the stage-A run to settle')
    p.add_argument('--sample', choices=['stage-a', 'novel'], default='stage-a',
                   help='novel: stage A2, late turns whose reply is new text (Crafter, OSWorld)')
    p.add_argument('--run-type', choices=['smoke', 'debug'], default='debug')
    p.add_argument('--gpus', default='0')
    p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--lane', type=int)
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.run_type, [int(g) for g in a.gpus.split(',')], a.dtype, a.sample)
    elif a.action == 'recheck':
        recheck(a.source.resolve(), [int(g) for g in a.gpus.split(',')])
    elif a.action == 'execute':
        sys.exit(execute(a.run_dir.resolve()))
    elif a.action == 'lane':
        lane(a.run_dir.resolve(), a.lane, a.gpu, a.dtype)
    else:
        print(json.dumps(summarize(a.run_dir.resolve()), indent=1))


if __name__ == '__main__':
    main()
