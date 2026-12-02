"""C3 visual-gated rectifier for the Gemma 4 EAGLE-3 / DFlash drafters (docs/research/gemma-agent-sd-check.md section 9).

prepare-extract --run-type smoke|debug --gpu 4     training data: Gemma's own greedy replies (DFlash + ReTurn C1+C2,
                                                   max 512 tokens) on 240 borrowed requests disjoint from the check
prepare-train --run-type smoke|debug --gpu 4 --draft eagle3|dflash --data DATA_DIR [--epochs 20] [--limit N]
execute --run-dir DIR                              (launcher) extraction or training, from run.json
release                                            remove this script's GPU reservation from the queue's reserve.json

Extraction saves per request, for the drafter context of ReTurn (recent 2 turns, compacted positions):
  e3       EAGLE-3 fc output of every kept prompt row and every generated row with a verified feature (BF16)
  df       DFlash hidden_norm(fc(.)) of the same rows (BF16)
  seq      kept prompt ids followed by the output ids (row i of e3 / df is the feature of seq[i])
  n_prompt kept prompt rows; rows >= n_prompt are generated (the rectifier acts on these only)
  signals  attention mass of the last prompt row on dropped image / dropped text keys, 8 full-attention layers
Generated-row features are those of the verification forwards, as the drafter reads them in decoding.

Training: the drafter is frozen (FP32 layers, BF16 shared vocabulary); loss = cross entropy of the target tokens over
EAGLE-3 teacher-forced chain depths 1..7 (one branch of decoding) or DFlash block positions 1..7 for every generated
anchor; selection by validation macro accepted length (EAGLE-3 greedy chain length, DFlash consecutive in-block hits).
"""
import argparse
import json
import os
import random
import sys
import traceback
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/DeepSpec'))
from scripts.common.alfworld_runs import now, write
from scripts.method import runs
from scripts.method.gemma_sd_check import BASE, DRAFTS, OSWORLD, PYTHON, RETURN, config as check_config
from scripts.method.qwen35_feasibility import DATA as QWEN3VL_DATA, RESERVE

OWNER = 'gemma-rectifier'
DATA = ROOT / 'outputs/data/rectifier-train/gemma-recent2'
TRAIN_TURNS = {64: (8, 18, 28, 38, 48, 58), 50: (6, 14, 22, 30, 38, 46)}
TASK_RANKS = range(2, 12)  # 0-based among full-length tasks; 0 and 1 are the check's evaluation tasks
VAL_RANKS = (10, 11)
MAX_NEW = 512
DEPTH = 7
RULES = {  # written before the run (docs/research/gemma-agent-sd-check.md section 9)
    'metric': 'validation, per benchmark token-weighted, macro mean over benchmarks: accepted length (EAGLE-3 greedy '
              'chain length over depths 1..7; DFlash consecutive in-block hits over positions 1..7)',
    'keep': 'rectified macro accepted length > uncorrected, and no benchmark lower than uncorrected',
    'then': 'decoding check on the 32 requests of section 8: C1+C2 vs C1+C2+C3, per-token decode ratio >= 1.05 '
            'improved, <= 0.95 worse',
}


# ---------------------------------------------------------------- selection

def select():
    sources = dict(QWEN3VL_DATA, osworld=OSWORLD[0])
    rows = []
    for bench, rel in sources.items():
        manifest = json.loads((ROOT / rel / 'manifest.json').read_text())
        full = max(t['turns'] for t in manifest['tasks'])
        tasks = [t for t in manifest['tasks'] if t['turns'] == full]
        for rank in TASK_RANKS:
            task = tasks[rank]
            lines = Path(task['task_file']).read_text().splitlines()
            for turn in TRAIN_TURNS[full]:
                request = json.loads(lines[turn])['conditions']['full_history']
                assert request['turn_id'] == turn, (task['task_file'], turn)
                rows.append(dict(id=request['request_id'], benchmark=bench, task_id=task['task_id'], rank=rank, turn=turn,
                                 split='val' if rank in VAL_RANKS else 'train', task_file=task['task_file'], line=turn))
    return rows


def request_for(row, max_new):
    request = json.loads(Path(row['task_file']).read_text().splitlines()[row['line']])['conditions']['full_history']
    return dict(request, generation={'max_new_tokens': max_new, 'temperature': 0.0, 'repetition_penalty': 1.0})


def reserve(gpu, tag):
    held = json.loads(RESERVE.read_text()) if RESERVE.exists() else None
    if held and not (held.get('owner') in (OWNER, 'gemma-sd-check') and held['gpus'] == [gpu]):
        raise RuntimeError('reservation already exists: ' + RESERVE.read_text())
    write(RESERVE, dict(gpus=[gpu], run_tag=tag, owner=OWNER, created_at=now(), previous=held,
                        note='Gemma C3 rectifier; the 50-task queue leaves this GPU alone'), exclusive=held is None)


def release():
    held = json.loads(RESERVE.read_text()) if RESERVE.exists() else None
    if not held or held.get('owner') != OWNER:
        raise RuntimeError(f'no {OWNER} reservation: ' + (RESERVE.read_text() if held else 'none'))
    RESERVE.unlink()
    print('released', held)


# ---------------------------------------------------------------- extraction

def prepare_extract(run_type, gpu):
    rows = select()
    if run_type == 'smoke':  # an early BALROG turn (train split) and a late Sokoban turn (val split, the longest kind)
        rows = ([r for r in rows if r['benchmark'] == 'balrog'][:1]
                + [r for r in rows if r['benchmark'] == 'sokoban' and r['split'] == 'val'][5:6])
    out, run = runs.archive(run_type, 'gemma-rectifier-data', purpose='data')
    data = DATA / out.name
    run.update(stage='extract', purpose='Training data of the Gemma 4 C3 rectifier (EAGLE-3 and DFlash): Gemma greedy '
               f'replies and drafter features on {len(rows)} borrowed requests disjoint from the check. '
               'docs/research/gemma-agent-sd-check.md section 9.',
               plan='docs/research/gemma-agent-sd-check.md', rules=RULES, gpu=gpu, requests=rows, max_new_tokens=MAX_NEW,
               generator=check_config('dflash_return'), eagle3=check_config('eagle3_return'),
               data_dir=str(data.relative_to(ROOT)), environment=dict(python=str(PYTHON.relative_to(ROOT))),
               budget='1 GPU, at most 5 GPU-hours, one retry per request on OOM; no wall-clock limit')
    reserve(gpu, out.name)
    runs.seal(out, run, [PYTHON, '-B', 'scripts/method/gemma_rectifier.py', 'execute', '--run-dir', out])
    runs.launch(out, run)
    print('run', out, '\ntmux', run['tmux_session'], '\nlog', run['logs']['launcher'], '\nstatus', run['logs']['status'])


class Recorder:
    """Wraps the DFlash + ReTurn proposer of a backend: records the projected features of the kept prompt rows and
    of every verified generated row, and arms the signal hook for the prefill."""

    def __init__(self, backend, eagle3, mass):
        from deepspec.modeling.dspark.common import extract_context_feature
        from sdbench.backends.gemma_return import signal_groups
        self.p, self.e3, self.mass, self.torch = backend.proposer, eagle3, mass, backend.torch
        p, df, torch = self.p, backend.proposer.draft_model, backend.torch
        original = dict(set_keep=p.set_keep, init=p._init_context, update=p._update)

        def project(feature):
            with torch.no_grad():
                return self.e3.project_hidden_states(feature)[0], df.hidden_norm(df.fc(feature))[0]

        def set_keep(keep, torch_, device, ids=None):
            self.reset()
            info = original['set_keep'](keep, torch_, device)
            self.keep, self.ids = list(keep), list(map(int, ids))
            mass.arm(len(keep), signal_groups(torch, torch.as_tensor(ids, device=device), keep))
            return info

        def init(**kwargs):
            context = original['init'](**kwargs)
            feature = extract_context_feature(kwargs['initial_output'].hidden_states, df.target_layer_ids)[:, p.rows]
            self.prompt = project(feature)
            self.signals, self.layers = mass.collect()
            mass.disarm()
            return context

        def update(context, verification):
            feature = extract_context_feature(verification.target_output.hidden_states, df.target_layer_ids)[
                :, :verification.accepted_draft_tokens + 1]
            self.generated.append(project(feature))
            self.committed.append(verification.committed_tokens)
            return original['update'](context, verification)
        p.set_keep, p._init_context, p._update = set_keep, init, update

    def reset(self):
        self.prompt, self.generated, self.committed, self.signals, self.layers = None, [], [], None, None
        self.mass.disarm()

    def item(self, tokens):
        torch = self.torch
        if self.prompt is None:
            raise ValueError('no draft cycle ran (empty reply)')
        kept = [t for t, k in zip(self.ids, self.keep) if k]
        e3 = torch.cat([self.prompt[0]] + [g[0] for g in self.generated]).to(torch.bfloat16).cpu()
        df = torch.cat([self.prompt[1]] + [g[1] for g in self.generated]).to(torch.bfloat16).cpu()
        n_prompt = len(kept)
        rows = e3.shape[0] - n_prompt
        if rows > max(len(tokens) - 1, 0):
            raise ValueError(f'{rows} generated features for {len(tokens)} output tokens')
        # verification row j of the reply is the feature of output token j (committed = tokens 1.., root first)
        committed = [int(t) for c in self.committed for t in c[0].tolist()]
        if committed != tokens[1:1 + len(committed)]:
            raise ValueError('recorded cycles disagree with the output tokens')
        # EAGLE-3 pairs the feature of absolute row i with token i + 1, also where i + 1 was dropped (C1 boundary)
        full = self.ids + list(tokens)
        tok = [full[int(r) + 1] for r in self.p.rows.tolist()] + list(tokens[1:rows + 1])
        return dict(e3=e3, df=df, seq=torch.tensor(kept + list(tokens)), tok=torch.tensor(tok), n_prompt=n_prompt,
                    signals=self.signals, signal_layers=self.layers)


def execute_extract(out, run):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(run['gpu'])
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from sdbench.backends.gemma import GemmaBackend
    from sdbench.backends.gemma_return import GemmaHiddenAttentionMass
    data = ROOT / run['data_dir']
    (data / 'items').mkdir(parents=True, exist_ok=True)
    index = data / 'index.jsonl'
    done = {json.loads(l)['id'] for l in index.open()} if index.exists() else set()
    errors = out / 'results/errors.jsonl'
    errors.parent.mkdir(exist_ok=True)
    print(now(), 'loading', flush=True)
    backend = GemmaBackend(run['generator'])
    eagle3 = backend.sibling(run['eagle3']).proposer.draft_model
    mass = GemmaHiddenAttentionMass(torch).install()
    recorder = Recorder(backend, eagle3, mass)
    for i, row in enumerate(run['requests']):
        if row['id'] in done:
            continue
        entry = None
        for attempt in (1, 2):
            try:
                response, _ = backend.generate(request_for(row, run['max_new_tokens']))
                item = recorder.item(response['output_token_ids'])
                name = f'{i:04d}.pt'
                torch.save(item, data / 'items' / name)
                ctx = response['metadata']['comparison']['draft_context']
                entry = dict({k: row[k] for k in ('id', 'benchmark', 'task_id', 'rank', 'turn', 'split')}, file='items/' + name,
                             n_prompt=item['n_prompt'], rows=int(item['e3'].shape[0]), out_tokens=len(response['output_token_ids']),
                             stop_reason=response['stop_reason'], prompt_tokens=ctx['prompt_rows'], dropped_rows=ctx['dropped_rows'],
                             mean_accepted_length=response['metrics']['mean_accepted_length'],
                             signal_layers=item['signal_layers'], attempts=attempt,
                             prefill_seconds=response['timings']['prefill_seconds'],
                             decode_seconds=response['timings']['decode_seconds'])
                break
            except Exception as error:
                tb = traceback.format_exc()
                oom = isinstance(error, torch.cuda.OutOfMemoryError) or isinstance(error.__cause__, torch.cuda.OutOfMemoryError)
                with errors.open('a') as f:
                    f.write(json.dumps(dict(id=row['id'], attempt=attempt, oom=oom,
                                            traceback=tb if len(tb) <= 8000 else tb[:6000] + '\n...\n' + tb[-2000:])) + '\n')
                print(now(), row['id'], 'error', type(error).__name__, str(error)[:300], flush=True)
                if not oom:
                    break
            finally:
                recorder.reset()
                backend.release_idle_resources()
        if entry is not None:
            with index.open('a') as f:
                f.write(json.dumps(entry) + '\n')
            print(now(), i, row['id'], f"{entry['out_tokens']} tok, {entry['rows']} rows, prefill "
                  f"{entry['prefill_seconds']:.1f}s, acc {entry['mean_accepted_length']}", flush=True)
    entries = [json.loads(l) for l in index.open()] if index.exists() else []
    by = defaultdict(lambda: defaultdict(int))
    for e in entries:
        by[e['benchmark']][e['split']] += 1
    complete = len(entries) == len(run['requests'])
    return dict(requests=len(run['requests']), extracted=len(entries), complete=complete,
                per_benchmark={b: dict(v) for b, v in by.items()}, data_dir=run['data_dir'],
                index=str(index.relative_to(ROOT)), errors=str(errors.relative_to(ROOT)) if errors.exists() else None)


# ---------------------------------------------------------------- drafter pieces (training and tests)

def load_drafter(torch, draft, device):
    """Frozen drafter for training: layers in FP32, the shared vocabulary (embedding / head) kept in BF16."""
    if draft == 'eagle3':
        from deepspec.modeling.eagle3.gemma4 import Gemma4Eagle3Model as cls
    else:
        from deepspec.modeling.dspark.gemma4 import Gemma4DSparkModel as cls
    model = cls.from_pretrained(str(ROOT / DRAFTS[draft]), dtype=torch.bfloat16, attn_implementation='sdpa',
                                local_files_only=True)
    for name, module in model.named_children():
        if name not in ('embed_tokens', 'lm_head'):
            module.float()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


def logits_of(model, h):
    """compute_logits with FP32 layers and a BF16 head: softcap(lm_head(norm(h)))."""
    import torch
    x = model.norm(h)
    out = torch.nn.functional.linear(x.to(model.lm_head.weight.dtype), model.lm_head.weight).float()
    cap = getattr(model.config, 'final_logit_softcapping', None)
    return torch.tanh(out / cap) * cap if cap else out


def embed(model, ids, dtype):
    return model.embed_tokens(ids).to(dtype)


def eagle3_chain(model, h, seq, n_prompt, tok, depth=DEPTH):
    """[(logits, target, valid)] for depths 1..depth of every anchor row r (n_prompt - 1 <= r, target in range):
    row i reads (h_i, tok[i]) at position i, tok[i] the token after row i in the full request (= seq[i+1] except at
    a crop boundary); depth k of anchor r reads the depth k-1 output, token seq[r+k] at position r+k-1 and sees rows
    <= r and its own chain (EAGLE-3 proposal, one branch)."""
    import torch
    from transformers import DynamicCache
    from scripts.method.rectifier_drafters import chain_allowed, chain_rows
    device, n = h.device, h.shape[0]
    L = seq.numel()
    tok = tok.to(device)
    if tok.numel() != n or not torch.equal(tok[n_prompt - 1:], seq[n_prompt:n + 1].to(device)):
        raise ValueError('EAGLE-3 pair tokens disagree with the generated sequence')
    pos = torch.arange(n, device=device)
    rows = torch.arange(n, device=device)
    target = torch.where((rows >= n_prompt - 1) & (rows + 2 < L), seq.to(device)[(rows + 2).clamp_max(L - 1)], -1)
    cache = DynamicCache()
    out = model(hidden_states=h[None], input_embeds=embed(model, tok, h.dtype)[None], position_ids=pos[None],
                past_key_values=cache, use_cache=True)[0]
    r = (target >= 0).nonzero().ravel()
    feat = out[r]
    res = [(logits_of(model, feat), target[r], torch.ones_like(r, dtype=torch.bool))]
    for k in range(2, depth + 1 if r.numel() > 0 else 1):
        idx, ok = chain_rows(torch, target, r, k, n)
        mask = chain_allowed(torch, n, r, k, device)
        feat = model(hidden_states=feat[None], input_embeds=embed(model, tok[idx], h.dtype)[None],
                     position_ids=pos[idx][None], past_key_values=cache, use_cache=True,
                     attention_mask=mask[None, None])[0]
        res.append((logits_of(model, feat), target[idx], ok))
    return res


def dflash_anchors(seq, n_prompt, rows):
    """Generated anchors a (the block root seq[a], context rows < a) with at least one target token."""
    return list(range(n_prompt, min(rows, seq.numel() - 2) + 1))


def dflash_blocks(model, ctx, seq, anchors):
    """[(logits, target, valid)] for block positions 1..B of the given anchors in one pass: block j = [seq[a],
    mask x (B-1)] at positions a..a+B-1, attending to context rows < a and to its own block (non-causal)."""
    import torch
    from sdbench.backends.gemma_return import dflash_backbone
    device, n = ctx.device, ctx.shape[0]
    B, L = int(model.block_size), seq.numel()
    a = torch.tensor(anchors, device=device)
    m = a.numel()
    s = seq.to(device)
    ids = torch.full((m, B), int(model.mask_token_id), dtype=torch.long, device=device)
    ids[:, 0] = s[a]
    offsets = torch.arange(B, device=device)
    pos = torch.cat([torch.arange(n, device=device), (a[:, None] + offsets).ravel()])
    q_anchor = a.repeat_interleave(B)
    mask = torch.zeros(m * B, n + m * B, dtype=torch.bool, device=device)
    mask[:, :n] = torch.arange(n, device=device)[None] < q_anchor[:, None]
    block = torch.arange(m, device=device).repeat_interleave(B)
    mask[:, n:] = block[:, None] == block[None]
    out = dflash_backbone(model, noise_embedding=embed(model, ids.ravel(), ctx.dtype)[None], context=ctx[None],
                          position_ids=pos[None], attention_mask=mask[None, None], is_causal=False)[0]
    logits = logits_of(model, out).view(m, B, -1)
    t_idx = a[:, None] + 1 + offsets
    valid = t_idx < L
    target = torch.where(valid, s[t_idx.clamp_max(L - 1)], -1)
    return [(logits[:, k], target[:, k], valid[:, k]) for k in range(B)]


# ---------------------------------------------------------------- training

def prepare_train(run_type, gpu, draft, data, epochs, limit, rank, lr, batch, seed):
    data = data.resolve()
    entries = [json.loads(l) for l in (data / 'index.jsonl').open()]
    out, run = runs.archive(run_type, f'gemma-rectifier-{draft}', purpose='train')
    run.update(stage='train', draft=draft, purpose=f'Train the C3 visual-gated rectifier of the Gemma 4 {draft} drafter '
               '(frozen drafter, multi-depth loss) and apply the offline rule. docs/research/gemma-agent-sd-check.md '
               'section 9.', plan='docs/research/gemma-agent-sd-check.md', rules=RULES, gpu=gpu,
               data=str(data.relative_to(ROOT)), items=len(entries), limit=limit, epochs=epochs, rank=rank, lr=lr,
               batch=batch, seed=seed, depth=DEPTH, draft_path=DRAFTS[draft],
               environment=dict(python=str(PYTHON.relative_to(ROOT))),
               budget='1 GPU, the two drafters together at most 4 GPU-hours; no wall-clock limit')
    reserve(gpu, out.name)
    (out / 'results').mkdir()
    runs.seal(out, run, [PYTHON, '-B', 'scripts/method/gemma_rectifier.py', 'execute', '--run-dir', out])
    runs.launch(out, run)
    print('run', out, '\ntmux', run['tmux_session'], '\nlog', run['logs']['launcher'], '\nstatus', run['logs']['status'])


def load_items(torch, data, draft, limit):
    from sdbench.backends.gemma_return import signal_vector
    entries = [json.loads(l) for l in (data / 'index.jsonl').open()]
    if limit:
        entries = [e for e in entries if e['split'] == 'train'][:limit] + [e for e in entries if e['split'] == 'val'][:limit]
    items = []
    for e in entries:
        t = torch.load(data / e['file'], map_location='cpu')
        items.append(dict(e, h=t['e3' if draft == 'eagle3' else 'df'], seq=t['seq'], tok=t['tok'], n_prompt=t['n_prompt'],
                          s=signal_vector(torch, t['signals']), signal_layers=t['signal_layers']))
    return items


def predictions(model, draft, it, h):
    if draft == 'eagle3':
        return [eagle3_chain(model, h, it['seq'], it['n_prompt'], it['tok'])]
    anchors = dflash_anchors(it['seq'], it['n_prompt'], h.shape[0])
    return [dflash_blocks(model, h, it['seq'], anchors[i:i + 64]) for i in range(0, len(anchors), 64)]


def accept_stats(res, cc):
    import torch
    alive = torch.ones_like(res[0][2])
    length = torch.zeros(alive.shape, dtype=torch.long, device=alive.device)
    for k, (l, t, v) in enumerate(res, 1):
        hit = (l.argmax(-1) == t) & v
        cc[f'rows{k}'] += int((v & alive).sum())
        cc[f'hits{k}'] += int((hit & alive).sum())
        alive = alive & hit
        length += alive.long()
    cc['anchors'] += int(alive.numel())
    cc['length'] += int(length.sum())


def evaluate(model, draft, items, device, correct=None):
    import torch
    c = defaultdict(lambda: defaultdict(int))
    with torch.no_grad():
        for it in items:
            h = it['h'].to(device).float()
            if correct is not None:
                h = correct(it, h)
            for res in predictions(model, draft, it, h):
                accept_stats(res, c[it['benchmark']])
    per = {b: dict({f'depth{k}': 100 * cc[f'hits{k}'] / max(cc[f'rows{k}'], 1) for k in range(1, DEPTH + 1)},
                   accepted_length=cc['length'] / max(cc['anchors'], 1), anchors=cc['anchors']) for b, cc in sorted(c.items())}
    macro = sum(v['accepted_length'] for v in per.values()) / len(per)
    return dict(per_benchmark=per, macro_accepted_length=macro)


def execute_train(out, run):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(run['gpu'])
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from sdbench.backends.gemma_return import build_rectifier
    device = torch.device('cuda:0')
    draft = run['draft']
    items = load_items(torch, ROOT / run['data'], draft, run.get('limit'))
    train = [it for it in items if it['split'] == 'train']
    val = [it for it in items if it['split'] == 'val']
    layers = items[0]['signal_layers']
    assert all(it['signal_layers'] == layers for it in items)
    model = load_drafter(torch, draft, device)
    print(now(), 'loaded', len(train), 'train', len(val), 'val', flush=True)
    base = evaluate(model, draft, val, device)
    print(now(), 'uncorrected', json.dumps(base), flush=True)
    torch.manual_seed(run['seed'])
    rng = random.Random(run['seed'])
    hidden, signals = items[0]['h'].shape[1], items[0]['s'].numel()
    net = build_rectifier(torch, hidden, signals, run['rank']).to(device)
    s = torch.stack([it['s'] for it in train])
    net.mean.copy_(s.mean(0).to(device))
    std = s.std(0) if s.shape[0] > 1 else torch.ones_like(s[0])  # a single item (smoke) has no spread
    net.std.copy_(std.clamp_min(1e-3).to(device))
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=run['lr'], weight_decay=1e-4)

    def correct(it, h):
        n = it['n_prompt']
        return torch.cat([h[:n], h[n:] - net(h[n:], it['s'].to(device)[None])])

    def count(it):
        res_rows = it['h'].shape[0] - it['n_prompt']
        return max(res_rows, 1) * DEPTH  # normaliser: same scale for both drafters (all anchors x depths)
    history, best = [], None
    for epoch in range(run['epochs']):
        order = list(range(len(train)))
        rng.shuffle(order)
        total, n_pred = 0.0, 0
        net.train()
        for start in range(0, len(order), run['batch']):
            opt.zero_grad()
            chunk = [train[i] for i in order[start:start + run['batch']]]
            norm = sum(count(it) for it in chunk)
            for it in chunk:
                h0 = it['h'].to(device).float()
                if draft == 'eagle3':
                    groups = [None]
                else:
                    anchors = dflash_anchors(it['seq'], it['n_prompt'], h0.shape[0])
                    groups = [anchors[i:i + 64] for i in range(0, len(anchors), 64)]
                for g in groups:  # one backward per anchor group bounds the activation memory
                    h = correct(it, h0)
                    res = eagle3_chain(model, h, it['seq'], it['n_prompt'], it['tok']) if g is None else dflash_blocks(model, h, it['seq'], g)
                    loss = sum(torch.nn.functional.cross_entropy(l, torch.where(v, t, -100), reduction='sum',
                                                                 ignore_index=-100) for l, t, v in res) / norm
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'non-finite loss on {it["id"]} at epoch {epoch + 1}')
                    if loss.requires_grad:
                        loss.backward()
                    total += float(loss.detach()) * norm
                    n_pred += sum(int(v.sum()) for _, _, v in res)
            opt.step()
        net.eval()
        v = evaluate(model, draft, val, device, correct)
        history.append(dict(epoch=epoch + 1, train_loss=total / max(n_pred, 1), val=v))
        print(now(), json.dumps(history[-1]), flush=True)
        if best is None or v['macro_accepted_length'] > best['val']['macro_accepted_length']:
            best = dict(epoch=epoch + 1, val=v, state={k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
    torch.save(dict(state=best['state'], hidden=hidden, signals=signals, rank=run['rank'], method=draft,
                    signal_layers=layers, epoch=best['epoch'], run_tag=out.name, data=run['data']),
               out / 'results/visual-rectifier.pt')
    write(out / 'results/history.json', dict(uncorrected=base, history=history))
    per_b, per_u = best['val']['per_benchmark'], base['per_benchmark']
    deltas = {b: per_b[b]['accepted_length'] - per_u[b]['accepted_length'] for b in per_u}
    keep = best['val']['macro_accepted_length'] > base['macro_accepted_length'] and all(d >= 0 for d in deltas.values())
    return dict(draft=draft, best_epoch=best['epoch'], uncorrected=base, rectified=best['val'], delta_per_benchmark=deltas,
                delta_macro=best['val']['macro_accepted_length'] - base['macro_accepted_length'],
                verdict='keep' if keep else 'drop', rectifier=str((out / 'results/visual-rectifier.pt').relative_to(ROOT)),
                history=str((out / 'results/history.json').relative_to(ROOT)))


# ---------------------------------------------------------------- entry

def execute(out):
    run = json.loads((out / 'run.json').read_text())
    result = (execute_extract if run['stage'] == 'extract' else execute_train)(out, run)
    summary = json.loads((out / 'summary.json').read_text())
    passed = result.get('complete', True) if run['stage'] == 'extract' else True
    summary.update(result, state='finished', exit_code=0, check_passed=passed, finished_at=now())
    write(out / 'summary.json', summary)
    print(now(), json.dumps({k: v for k, v in result.items() if k not in ('uncorrected', 'rectified')}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare-extract', 'prepare-train', 'execute', 'release'])
    parser.add_argument('--run-type', choices=['smoke', 'debug'], default='smoke')
    parser.add_argument('--gpu', type=int, default=4)
    parser.add_argument('--draft', choices=['eagle3', 'dflash'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--limit', type=int, help='first N train and N val items (smoke)')
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--run-dir', type=Path)
    a = parser.parse_args()
    if a.action == 'prepare-extract':
        prepare_extract(a.run_type, a.gpu)
    elif a.action == 'prepare-train':
        prepare_train(a.run_type, a.gpu, a.draft, a.data, a.epochs, a.limit, a.rank, a.lr, a.batch, a.seed)
    elif a.action == 'release':
        release()
    else:
        sys.exit(execute(a.run_dir.resolve()))


if __name__ == '__main__':
    main()
