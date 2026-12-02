"""Train the visually conditioned rectifier through the frozen HiViS drafter (component C3).

prepare --run-type smoke|formal --data DATA_DIR [--drafter hivis|msd|eagle3-qwen3vl] [--positions compact|orig]
        [--epochs E] [--rank R] [--gpus 4]
execute --run-dir DIR

--drafter msd / eagle3-qwen3vl (data of extract_rectifier_data.py --drafter ...; drafter pieces in rectifier_drafters.py):
the same recipe through the frozen MSD or Qwen3-VL EAGLE-3 drafter, visual variant only (the constant gate is not
trained again: user decision 2026-11-11), compared with the uncorrected drafter and that model's earlier rectifier
(68f179 for MSD, 7b2d8c for EAGLE-3). --positions follows the C2 decision for that drafter. The default (hivis) is
unchanged.

The earlier rectifier regressed the drafter's input features towards those obtained with past images removed, with a
per-benchmark offset. That target is wrong wherever past images help the drafter (Qwen3-VL), and the benchmark offset
needs the benchmark name at inference. Here one parameter set per target model is trained on the quantity decoding
needs: the frozen drafter's prediction of the target's next token, under the method's drafter context (recent 2 turns,
rows cropped, positions compacted), with the correction applied to generated rows only, as in decoding:
    s      = standardized log attention mass of the target's last prompt row on the hidden past image keys and on the
             hidden text keys, per layer (2L numbers, computed once per request before the first draft)
    g      = sigmoid(W s + b)                       per-rank gate, r numbers
    delta  = U (g * (V LayerNorm(h))) + sigmoid(w0 . s + b0) c
    h'     = h - delta
U starts at zero and c at zero, so training starts from the uncorrected drafter. Variants trained in one run:
  visual    as above
  constant  W = 0, w0 = 0 (gate independent of the visual signal): the ablation that tells whether conditioning matters
--depth K > 1 (HiViS): the loss covers draft depths 1..K along the teacher-forced chain (hivis_chain_logits), since the
depth-1 rectifier lowered deeper agreement in decoding; compared with the uncorrected drafter and --earlier-c3.
Loss: cross entropy of the drafter head on the scored output tokens, mean over tokens of a batch of requests. Selection:
best validation epoch by the mean over benchmarks of token-weighted top-1. Validation also reports the uncorrected
drafter and the earlier rectifier 68f179 with compacted positions. Decision rule in run.json, fixed before running.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_rectifier_headroom import SETUPS, Q25, delta as old_delta, rectifier as old_rectifier

SIGNAL_GROUPS = ('hidden_image', 'hidden_text')
DECISION = ('Validation (the 15 held-out calibration tasks, recent-2 context with compacted positions), token-weighted top-1 '
            'per benchmark, macro mean over benchmarks. The visual variant is adopted as component C3 if it beats the '
            'uncorrected drafter by >= 1.0 point in the macro mean with no benchmark below -0.3 point. Conditioning on the '
            'visual signal is claimed only if the visual variant also beats the constant variant by >= 0.3 point in the macro '
            'mean; otherwise the paper reports the constant gate and the attention signal only as analysis.')


DECISION_PROBE = ('Validation (held-out tasks of the earlier rectifier of this target model), drafter context of the method '
                  '(recent 2 turns, positions as given), token-weighted top-1 per benchmark, macro mean over benchmarks. The '
                  'visual rectifier is adopted as C3 for this drafter if it beats the uncorrected drafter by >= 1.0 point in the '
                  'macro mean with no benchmark below -0.3 point. Its comparison with the earlier rectifier is reported either way.')


DECISION_CHAIN = ('Validation split of the rectifier data, token-weighted per benchmark, macro mean, corrected history as in '
                  'decoding. Offline: the multi-depth rectifier is kept if its greedy-chain length (depths 1..D, chain_eval) beats both '
                  'the uncorrected drafter and the depth-1 rectifier of the same drafter, with conditional top-1 at every depth 2..D no '
                  'lower than the uncorrected drafter by more than 0.3 point. Then decoding check in the main tables, lossless output '
                  'required: HiViS full method adopted if its accepted length beats C1+C2 (return_compact) in the same table; MSD '
                  'and Qwen3-VL main tables have no C1+C2 row, so their full method is adopted if it beats the full method with '
                  'the depth-1 rectifier of the same drafter on the same tasks (MSD: msd_return with d02b6b; Qwen3-VL: '
                  'eagle3_mnn_return of bee47d with b0a805). (HiViS run 070f36 applied the same offline rule through '
                  'diagnose_rectifier_depth.py.)')


def load(data):
    import torch
    index = [json.loads(l) for l in (data / 'index.jsonl').open()]
    items = []
    for row in index:
        t = torch.load(data / row['file'], map_location='cpu')
        s = torch.cat([t['signals'][g] for g in SIGNAL_GROUPS]).double()
        items.append(dict(row, **{k: v for k, v in t.items() if k != 'signals'}, s=torch.log(s + 1e-4).float()))
    return items


class VisualRectifier:
    @staticmethod
    def build(hidden, signals, rank, conditioned):
        import torch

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
                    m.weight.requires_grad_(conditioned)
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


def drafter_logits(b, h, e, pos):
    """Drafter outputs of rows (h_r, e_{r+1}) in one causal pass; h is FP32 (rectified), cast to the drafter dtype."""
    dtype = b.draft.fc.weight.dtype
    # the backend wraps draft.forward with cached chunked prefill (inference only); call the drafter's own forward
    out = type(b.draft).forward(b.draft, h[None].to(dtype), inputs_embeds=e[None].to(dtype), position_ids=pos[None], use_cache=False)
    return out[0]


def hivis_logits(b, device):
    """(item, h) -> logits of the scored rows and their target ids, HiViS drafter with compacted positions."""
    import torch

    def logits(it, h):
        sel = (it['target'] >= 0).to(device)
        out = drafter_logits(b, h, it['e'].to(device), torch.arange(h.shape[0], device=device))[sel]
        return b.head(out), it['target'][it['target'] >= 0].to(device)
    return logits


def hivis_chain(b, device, depth):
    """(item, h) -> [(logits, target, valid)] of draft depths 1..depth along the teacher-forced chain, HiViS drafter.

    Depth 1 is hivis_logits. Depth k >= 2 from scored row r reads the drafter output of depth k - 1 (not a target
    feature, so the rectifier does not touch it, as in decoding), the embedding of token r + k, sits at compacted
    position r + k - 1 and attends to rows <= r, its own chain and itself, as one branch of the draft tree."""
    import torch
    from scripts.method.rectifier_drafters import chain_allowed, chain_rows

    def chain(it, h):
        n = h.shape[0]
        dtype = b.draft.fc.weight.dtype
        e, target = it['e'].to(device), it['target'].to(device)
        b.draft.tree_mask = None
        out, kv = type(b.draft).forward(b.draft, h[None].to(dtype), inputs_embeds=e[None].to(dtype),
                                        position_ids=torch.arange(n, device=device)[None], use_cache=True)
        r = (target >= 0).nonzero().ravel()
        feat = out[0][r]
        res = [(b.head(feat), target[r], torch.ones_like(r, dtype=torch.bool))]
        for k in range(2, depth + 1 if r.numel() > 1 else 1):  # the drafter builds a causal mask only for more than one new row
            idx, ok = chain_rows(torch, target, r, k, n)
            b.draft.tree_mask = chain_allowed(torch, n, r, k, device)[None, None].float()
            try:
                o, kv = type(b.draft).forward(b.draft, feat[None], inputs_embeds=e[idx][None].to(dtype),
                                              position_ids=idx[None], past_key_values=kv, use_cache=True)
            finally:
                b.draft.tree_mask = None
            feat = o[0]
            res.append((b.head(feat), target[idx], ok))
        return res
    return chain


def flat(chain):
    """Chain -> (logits, targets) of the valid rows of every depth, for the loss and teacher-forced top-1."""
    import torch

    def logits(it, h):
        res = chain(it, h)
        return torch.cat([l[v] for l, _, v in res]), torch.cat([t[v] for _, t, v in res])
    return logits


def hivis_chain_logits(b, device, depth):
    return flat(hivis_chain(b, device, depth))


def chain_eval(chain, items, device, correct=None):
    """Per benchmark: conditional top-1 at each depth (anchors whose chain hit at every earlier depth, as decoding's
    per-depth acceptance) and mean greedy-chain length per scored row; macro means over benchmarks."""
    import torch
    from collections import defaultdict
    c = defaultdict(lambda: defaultdict(int))
    with torch.no_grad(), torch.cuda.device(device):
        for it in items:
            h = it['h'].to(device)
            if correct is not None:
                h = correct(it, h)
            res = chain(it, h)
            cc = c[it['benchmark']]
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
    depths = max(int(k[4:]) for cc in c.values() for k in cc if k.startswith('rows'))
    per = {bb: dict({f'depth{k}': 100 * cc[f'hits{k}'] / max(cc[f'rows{k}'], 1) for k in range(1, depths + 1)},
                    chain_length=cc['length'] / max(cc['anchors'], 1)) for bb, cc in sorted(c.items())}
    macro = {m: sum(per[bb][m] for bb in per) / len(per) for m in next(iter(per.values()))}
    return dict(per_benchmark=per, macro=macro, counts={bb: dict(cc) for bb, cc in c.items()})


def evaluate(logits, items, device, correct=None):
    """Token-weighted top-1 per benchmark; correct(item, h) returns the rectified features or None."""
    import torch
    from collections import defaultdict
    hits, counts = defaultdict(int), defaultdict(int)
    with torch.no_grad(), torch.cuda.device(device):
        for it in items:
            h = it['h'].to(device)
            if correct is not None:
                h = correct(it, h)
            out, target = logits(it, h)
            hits[it['benchmark']] += int((out.argmax(-1) == target).sum())
            counts[it['benchmark']] += int(target.numel())
    per = {k: 100 * hits[k] / counts[k] for k in sorted(counts)}
    return dict(per_benchmark=per, macro=sum(per.values()) / len(per), tokens=dict(counts))


def train_variant(logits_fn, train, val, device, rank, epochs, conditioned, seed, lr, batch):
    import torch
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = VisualRectifier.build(train[0]['h'].shape[1], train[0]['s'].numel(), rank, conditioned).to(device)
    s = torch.stack([it['s'] for it in train])
    net.mean.copy_(s.mean(0).to(device))
    net.std.copy_(s.std(0).clamp_min(1e-3).to(device))
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)

    def correct(it, h):
        gen = it['gen'].to(device)
        h = h.clone()
        h[gen] = h[gen] - net(h[gen], it['s'].to(device)[None])
        return h
    history, best = [], None
    for epoch in range(epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        total, n = 0.0, 0
        with torch.cuda.device(device):
            for start in range(0, len(order), batch):
                opt.zero_grad()
                chunk = [train[i] for i in order[start:start + batch]]
                tokens = sum(int((it['target'] >= 0).sum()) for it in chunk)
                for it in chunk:
                    h = correct(it, it['h'].to(device))
                    logits, target = logits_fn(it, h)
                    loss = torch.nn.functional.cross_entropy(logits.float(), target, reduction='sum', ignore_index=-100) / tokens
                    loss.backward()
                    total += float(loss) * tokens
                    n += int(target.numel())
                opt.step()
        v = evaluate(logits_fn, val, device, correct)
        history.append(dict(epoch=epoch + 1, train_loss=total / max(n, 1), val=v))
        print(json.dumps(dict(conditioned=conditioned, **history[-1])), flush=True)
        if best is None or v['macro'] > best['val']['macro']:
            best = dict(epoch=epoch + 1, val=v, state={k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
    return best, history


def analyze_probe(out, run):
    """MSD or Qwen3-VL EAGLE-3: visual variant only, against the uncorrected drafter and the earlier rectifier."""
    import torch
    from scripts.method.rectifier_drafters import PROBES
    probe = PROBES[run['drafter']]()
    device = probe.backend.device
    compact = run['positions'] == 'compact'
    logits = lambda it, h: probe.logits(it, h, device, compact)
    items = load(Path(run['data']))
    train = [it for it in items if it['split'] == 'train']
    val = [it for it in items if it['split'] == 'val']
    if not train or not val:
        raise ValueError('Data need both train and val items')
    results = dict(uncorrected=evaluate(logits, val, device))
    old = old_rectifier(probe.model, device)

    def old_correct(it, h):
        if not it['past_images']:
            return h
        gen = it['gen'].to(device)
        h = h.clone()
        h[gen] = h[gen] - old_delta(old, h[gen], it['benchmark'], it['past_images'])
        return h
    old_name = 'rectifier_' + Path(SETUPS[probe.model]['rectifier']).parent.parent.name[-6:]
    results[old_name] = evaluate(logits, val, device, old_correct)
    print(json.dumps(results), flush=True)
    best, history = train_variant(logits, train, val, device, run['rank'], run['epochs'], True, run['seed'], run['lr'], run['batch'])
    results['visual'] = dict(best_epoch=best['epoch'], **best['val'])
    base = results['uncorrected']
    gain = {k: results[k]['macro'] - base['macro'] for k in (old_name, 'visual')}
    worst = min(results['visual']['per_benchmark'][bb] - base['per_benchmark'][bb] for bb in base['per_benchmark'])
    decision = dict(adopt_visual=gain['visual'] >= 1.0 and worst >= -0.3, macro_gain_points=gain,
                    visual_minus_old_points=results['visual']['macro'] - results[old_name]['macro'],
                    worst_benchmark_change_visual=worst, rule=DECISION_PROBE)
    torch.save(dict(states=dict(visual=best['state']), rank=run['rank'], signal_groups=list(SIGNAL_GROUPS), drafter=run['drafter'],
                    hidden=int(train[0]['h'].shape[1]), signals=int(train[0]['s'].numel()), data=run['data'],
                    train_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in train}),
                    val_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in val}), positions=run['positions'], scope='generated'),
               out / 'results' / 'visual-rectifier.pt')
    write(out / 'results' / 'history.json', dict(visual=history), exclusive=True)
    summary = dict(validation=results, decision=decision)
    write(out / 'results' / 'validation.json', summary, exclusive=True)
    return summary


def analyze_chain(out, run):
    """Multi-depth objective (HiViS, MSD or Qwen3-VL EAGLE-3): visual variant only, against the uncorrected drafter and
    the depth-1 rectifier of the same drafter; per-depth conditional top-1 and greedy-chain length decide (DECISION_CHAIN)."""
    import torch
    drafter = run.get('drafter', 'hivis')
    if drafter == 'hivis':
        probe = Q25(True)
        b, device = probe.backend, probe.backend.device
        for p in list(b.draft.parameters()) + list(b.head.parameters()):
            p.requires_grad_(False)
        b.draft.reset_kv()
        b.draft.reset()
        one, chain = hivis_logits(b, device), hivis_chain(b, device, run['depth'])
    else:
        from scripts.method.rectifier_drafters import TRAIN_PROBES
        probe = TRAIN_PROBES[drafter]()
        device = probe.backend.device
        compact = run['positions'] == 'compact'
        one = lambda it, h: probe.logits(it, h, device, compact)
        chain = lambda it, h: probe.chain(it, h, device, compact, run['depth'])
    chained = flat(chain)
    items = load(Path(run['data']))
    train = [it for it in items if it['split'] == 'train']
    val = [it for it in items if it['split'] == 'val']
    if not train or not val:
        raise ValueError('Data need both train and val items')
    earlier = torch.load(run['earlier_c3'], map_location='cpu')
    if earlier.get('drafter', 'hivis') != drafter or earlier['positions'] != run['positions']:
        raise ValueError('The earlier rectifier belongs to another drafter or position scheme')

    def corrector(saved_state, rank):
        net = VisualRectifier.build(earlier['hidden'], earlier['signals'], rank, True)
        net.load_state_dict(saved_state)
        net = net.to(device).eval()

        def correct(it, h):
            gen = it['gen'].to(device)
            h = h.clone()
            h[gen] = h[gen] - net(h[gen], it['s'].to(device)[None])
            return h
        return correct
    old_correct = corrector(earlier['states']['visual'], earlier['rank'])
    results = dict(uncorrected=evaluate(one, val, device), uncorrected_chain=evaluate(chained, val, device),
                   uncorrected_depths=chain_eval(chain, val, device),
                   earlier_c3=evaluate(one, val, device, old_correct), earlier_c3_chain=evaluate(chained, val, device, old_correct),
                   earlier_c3_depths=chain_eval(chain, val, device, old_correct))
    print(json.dumps({k: v['macro'] for k, v in results.items()}), flush=True)
    best, history = train_variant(chained, train, val, device, run['rank'], run['epochs'], True, run['seed'], run['lr'], run['batch'])
    correct = corrector(best['state'], run['rank'])
    results['visual'] = dict(best_epoch=best['epoch'], **evaluate(one, val, device, correct))
    results['visual_chain'] = dict(best_epoch=best['epoch'], **best['val'])
    results['visual_depths'] = dict(best_epoch=best['epoch'], **chain_eval(chain, val, device, correct))
    torch.save(dict(states=dict(visual=best['state']), rank=run['rank'], signal_groups=list(SIGNAL_GROUPS), hidden=earlier['hidden'],
                    signals=earlier['signals'], data=run['data'], depth=run['depth'], objective='chain', drafter=drafter,
                    train_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in train}),
                    val_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in val}), positions=run['positions'], scope='generated'),
               out / 'results' / 'visual-rectifier.pt')
    write(out / 'results' / 'history.json', dict(visual=history), exclusive=True)
    new, base, old = (results[k + '_depths']['macro'] for k in ('visual', 'uncorrected', 'earlier_c3'))
    depths = [k for k in new if k.startswith('depth') and k != 'depth1']
    worst = min(new[k] - base[k] for k in depths)
    decision = dict(adopt_offline=new['chain_length'] > base['chain_length'] and new['chain_length'] > old['chain_length'] and worst >= -0.3,
                    chain_length=dict(uncorrected=base['chain_length'], earlier_c3=old['chain_length'], visual=new['chain_length']),
                    worst_depth_change_vs_uncorrected=worst,
                    chain_top1_gain_vs_uncorrected=results['visual_chain']['macro'] - results['uncorrected_chain']['macro'],
                    depth1_gain_vs_uncorrected=results['visual']['macro'] - results['uncorrected']['macro'], rule=run['decision_rule'])
    summary = dict(validation=results, decision=decision)
    write(out / 'results' / 'validation.json', summary, exclusive=True)
    return summary


def analyze(out, run):
    import torch
    if run.get('depth', 1) > 1:
        return analyze_chain(out, run)
    if run.get('drafter', 'hivis') != 'hivis':
        return analyze_probe(out, run)
    probe = Q25(True)
    b, device = probe.backend, probe.backend.device
    for p in list(b.draft.parameters()) + list(b.head.parameters()):
        p.requires_grad_(False)
    b.draft.reset_kv()
    b.draft.reset()  # no tree mask: plain causal attention over the rows
    items = load(Path(run['data']))
    if not any(it['split'] == 'val' for it in items) or not any(it['split'] == 'train' for it in items):
        raise ValueError('Data need both train and val items')
    train = [it for it in items if it['split'] == 'train']
    val = [it for it in items if it['split'] == 'val']
    logits = hivis_logits(b, device)
    results = dict(uncorrected=evaluate(logits, val, device))
    old = old_rectifier('qwen25', device)

    def old_correct(it, h):
        if not it['past_images']:
            return h
        gen = it['gen'].to(device)
        h = h.clone()
        h[gen] = h[gen] - old_delta(old, h[gen], it['benchmark'], it['past_images'])
        return h
    results['rectifier_68f179'] = evaluate(logits, val, device, old_correct)
    print(json.dumps(results), flush=True)
    histories, saved = {}, {}
    for name, conditioned in (('visual', True), ('constant', False)):
        best, history = train_variant(logits, train, val, device, run['rank'], run['epochs'], conditioned, run['seed'], run['lr'], run['batch'])
        results[name] = dict(best_epoch=best['epoch'], **best['val'])
        histories[name] = history
        saved[name] = best['state']
    base = results['uncorrected']
    gain = {k: results[k]['macro'] - base['macro'] for k in ('rectifier_68f179', 'visual', 'constant')}
    worst = min(results['visual']['per_benchmark'][bb] - base['per_benchmark'][bb] for bb in base['per_benchmark'])
    adopt = gain['visual'] >= 1.0 and worst >= -0.3
    conditioning = adopt and results['visual']['macro'] - results['constant']['macro'] >= 0.3
    decision = dict(adopt_visual=adopt, claim_conditioning=conditioning, macro_gain_points=gain, worst_benchmark_change_visual=worst,
                    rule=DECISION)
    torch.save(dict(states=saved, rank=run['rank'], signal_groups=list(SIGNAL_GROUPS), hidden=int(train[0]['h'].shape[1]),
                    signals=int(train[0]['s'].numel()), data=run['data'], train_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in train}),
                    val_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in val}), positions='compact', scope='generated'),
               out / 'results' / 'visual-rectifier.pt')
    write(out / 'results' / 'history.json', histories, exclusive=True)
    summary = dict(validation=results, decision=decision)
    write(out / 'results' / 'validation.json', summary, exclusive=True)
    return summary


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, summary = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        summary = analyze(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
          decision=summary.get('decision'), raw_results=str(out / 'results')))
    print(json.dumps(summary.get('decision'), indent=1))
    return code


def prepare(run_type, data, epochs, rank, gpus, seed, lr, batch, drafter='hivis', positions='compact', depth=1, earlier_c3=None):
    model = {'hivis': 'qwen25', 'msd': 'qwen25', 'eagle3-qwen3vl': 'qwen3vl'}[drafter]
    if drafter == 'hivis' and positions != 'compact':
        raise ValueError('The HiViS recipe trains with compacted positions')
    if drafter == 'eagle3-qwen3vl' and len(gpus) != 2 and depth == 1:  # the multi-depth path loads the drafter only (one GPU)
        raise ValueError('The Qwen3-VL probe loads the target split over a GPU pair: pass two GPUs')
    if depth > 1 and earlier_c3 is None:
        raise ValueError('--depth > 1 needs --earlier-c3 (the depth-1 rectifier of the same drafter)')
    label = 'visual-rectifier-qwen25' if drafter == 'hivis' else f'visual-rectifier-{drafter}'
    out, run = archive(run_type, label + (f'-chain{depth}' if depth > 1 else ''), 'train')
    directory(out / 'results', '# results\n\n[validation.json](validation.json): validation top-1 of every variant and the decision; '
              '[history.json](history.json): per-epoch loss and validation; [visual-rectifier.pt](visual-rectifier.pt): best states.')
    paths = [Path(__file__), ROOT / 'scripts/method/analyze_rectifier_headroom.py', ROOT / 'scripts/method/runs.py',
             ROOT / 'scripts/method/rectifier_drafters.py', ROOT / 'scripts/method/run_method_screen.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    index = data / 'index.jsonl'
    if depth > 1:
        name = {'hivis': 'HiViS', 'msd': 'MSD', 'eagle3-qwen3vl': 'Qwen3-VL EAGLE-3'}[drafter]
        run.update(purpose=f'Retrain the {name} visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..{depth} '
                   'along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, '
                   'because the depth-1 HiViS rectifier 415752 lowered depth >= 3 agreement (debug 941b8e) and Crafter accepted '
                   'length (e28c5d); multi-depth HiViS 070f36 fixed it offline. User 2026-11-12: adapt every drafter the same way.',
                   question='Does training the rectifier through the draft chain keep the depth-1 gain without lowering deeper depths?',
                   drafter=drafter, model=model, positions=positions, data=str(data), epochs=epochs, rank=rank, seed=seed, lr=lr,
                   batch=batch, gpus=gpus, depth=depth, earlier_c3=str(earlier_c3), diagnostic='20261112-083934-rectifier-depth6-hivis-941b8e',
                   decision_rule=DECISION_CHAIN, budget=dict(gpu_count=len(gpus), epochs=epochs, variants=1, wall_clock_limit=None, retries=0),
                   acceptance='Visual variant trained; validation.json and visual-rectifier.pt written.',
                   source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
                   input_hashes={str(index): digest(index), str(earlier_c3): digest(earlier_c3)})
        seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                        str(ROOT / SETUPS[model]['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
        launch(out, run)
        print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
        return 0
    if drafter != 'hivis':
        made = json.loads((ROOT / 'outputs/experiments' / run_type / 'agent-sd-method' / data.name / 'run.json').read_text()) \
            if (ROOT / 'outputs/experiments' / run_type / 'agent-sd-method' / data.name).exists() else None
        if made is not None and made.get('drafter') != drafter:
            raise ValueError(f'Data were extracted for {made.get("drafter")}, not {drafter}')
        old = SETUPS[model]['rectifier']
        run.update(purpose=f'Train the visually conditioned rectifier through the frozen {drafter} drafter (recent-2 context, '
                   f'{positions} positions), visual variant only, and compare with the uncorrected drafter and the earlier rectifier.',
                   question='Does the visually conditioned rectifier, trained with the same recipe as for HiViS, raise drafter top-1 '
                            'on held-out tasks for this drafter, and how does it compare with the earlier rectifier?',
                   drafter=drafter, model=model, positions=positions, data=str(data), epochs=epochs, rank=rank, seed=seed, lr=lr,
                   batch=batch, gpus=gpus, decision_rule=DECISION_PROBE, earlier_rectifier=str(old),
                   budget=dict(gpu_count=len(gpus), epochs=epochs, variants=1, wall_clock_limit=None, retries=0),
                   acceptance='Visual variant trained; validation.json and visual-rectifier.pt written.',
                   source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths}, input_hashes={str(index): digest(index), str(old): digest(old)})
        seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                        str(ROOT / SETUPS[model]['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
        launch(out, run)
        print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
        return 0
    run.update(purpose='Train the visually conditioned rectifier through the frozen HiViS drafter (recent-2 context, compacted '
               'positions), with a constant-gate ablation, and compare with the uncorrected drafter and rectifier 68f179.',
               question='Does a rectifier trained on drafter accuracy and conditioned on the target attention to hidden past '
                        'images raise drafter top-1 on held-out tasks, and does the conditioning matter?',
               data=str(data), epochs=epochs, rank=rank, seed=seed, lr=lr, batch=batch, gpus=gpus, decision_rule=DECISION,
               budget=dict(gpu_count=len(gpus), epochs=epochs, variants=2, wall_clock_limit=None, retries=0),
               acceptance='Both variants trained; validation.json and visual-rectifier.pt written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths}, input_hashes={str(index): digest(index)})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                    str(ROOT / SETUPS['qwen25']['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--drafter', choices=['hivis', 'msd', 'eagle3-qwen3vl'], default='hivis')
    parser.add_argument('--positions', choices=['compact', 'orig'], default='compact')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--gpus', default='4')
    parser.add_argument('--depth', type=int, default=1, help='draft depths in the loss (> 1: multi-depth objective, HiViS only)')
    parser.add_argument('--earlier-c3', type=Path, help='visual-rectifier.pt of the depth-1 rectifier to compare with (--depth > 1)')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.data.resolve() if args.data else None, args.epochs, args.rank, args.gpus.split(','),
                             args.seed, args.lr, args.batch, args.drafter, args.positions,
                             args.depth, args.earlier_c3.resolve() if args.earlier_c3 else None) if args.action == 'prepare' else execute(args.run_dir))
