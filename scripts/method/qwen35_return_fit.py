"""Qwen3.5 C3 development features and frozen-drafter multi-depth supervision."""
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import DynamicCache
from sdbench.backends.gemma_return import build_rectifier
from scripts.method.qwen35_return_data import METHODS


def fitting_backend(matrix, method):
    """Load only the frozen vocabulary weights and the chosen drafter onto one GPU."""
    from dflash import DFlashDraftModel
    from safetensors import safe_open
    from scripts.method.qwen35_baselines import EagleChain

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    target = Path(matrix['target'])
    config = json.loads((target / 'config.json').read_text())['text_config']
    index = json.loads((target / 'model.safetensors.index.json').read_text())['weight_map']

    def weight(key):
        with safe_open(target / index[key], framework='pt', device='cpu') as file:
            return file.get_tensor(key).to(device='cuda:0', dtype=torch.float32)

    embed = torch.nn.Embedding.from_pretrained(weight('model.language_model.embed_tokens.weight'), freeze=True)
    path = Path(matrix['methods'][method])
    if method == 'eagle3':
        draft = EagleChain(path)
        head = torch.nn.Identity()
    else:
        head = torch.nn.Linear(config['hidden_size'], config['vocab_size'], bias=False, device='meta')
        head.weight = torch.nn.Parameter(weight('lm_head.weight'), requires_grad=False)
        draft, info = DFlashDraftModel.from_pretrained(path, dtype=torch.float32, attn_implementation='sdpa',
                                                       local_files_only=True, output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')):
            raise ValueError(f'Incomplete draft weights for {method}: {info}')
    return SimpleNamespace(matrix=matrix, embed=embed, head=head, lm=SimpleNamespace(config=SimpleNamespace(**config)),
                           drafts={method: draft.to(device='cuda:0', dtype=torch.float32).eval()},
                           full_layers=[i for i,t in enumerate(config['layer_types']) if t=='full_attention'])


def request_at(row, limit):
    with Path(row['task_file']).open() as handle:
        for turn, line in enumerate(handle):
            if turn == row['turn']:
                req = json.loads(line)['conditions']['full_history']
                if (req['task_id'], req['turn_id']) != (row['task_id'], row['turn']):
                    raise ValueError('Request identity mismatch')
                return dict(req, generation=dict(req['generation'], max_new_tokens=limit))
    raise ValueError(f'Missing turn in {row["task_file"]}')


@torch.inference_mode()
def extract(backend, row, limit, destination):
    request = request_at(row, limit)
    tokens = backend.generate('dflash', request, row['benchmark'])['tokens']
    inputs = backend.encode(request, row['benchmark'])
    ids = inputs.input_ids
    keep, groups = backend.layout(ids[0])
    union = sorted({i for draft in backend.drafts.values() for i in draft.target_layer_ids})
    backend.active = tuple(union)
    hidden_size = backend.lm.config.hidden_size
    columns = {m: [union.index(i) for i in d.target_layer_ids] for m, d in backend.drafts.items()}
    features = defaultdict(list)
    offset = 0
    original = backend.forward

    def collect(cache, embeds, position):
        nonlocal offset
        hidden, raw = original(cache, embeds, position)
        if offset < ids.numel():
            raw = raw[:, keep[offset:offset+raw.shape[1]]]
        offset += embeds.shape[1]
        if raw.shape[1]:
            pieces = raw.split(hidden_size, dim=-1)
            for method, draft in backend.drafts.items():
                h = draft.fc(torch.cat([pieces[i] for i in columns[method]], dim=-1))
                if method != 'eagle3':
                    h = draft.hidden_norm(h)
                features[method].append(h[0].cpu())
        return hidden, None

    cache = DynamicCache(config=backend.target.config)
    backend.forward = collect
    try:
        with backend.measure_mass(groups):
            root, _, delta = backend.prefill(inputs, cache)
            signal = backend.signal(ids.device)[0].cpu()
        if root != tokens[0]:
            raise ValueError('Teacher and feature prefill disagree on root')
        sequence = ids.new_tensor(tokens)
        for i in range(0, len(tokens)-1, 128):
            chosen = sequence[i:min(i+128, len(tokens)-1)][None]
            pos = torch.arange(offset+delta, offset+delta+chosen.numel(), device=ids.device)[None,None].expand(3,1,-1)
            collect(cache, backend.embed(chosen), pos)
    finally:
        del backend.forward
    n = int(keep.sum())
    shifted = torch.cat([torch.cat([ids[0, 1:], sequence[:1]])[keep], sequence[1:]]).cpu()
    values = {m: torch.cat(parts) for m, parts in features.items()}
    if set(values) != set(METHODS) or any(h.shape[0] != n+len(tokens)-1 for h in values.values()):
        raise ValueError('Misaligned extracted rows')
    torch.save(dict(h=values, signal=signal, n_prompt=n, shifted=shifted, tokens=sequence.cpu(),
                    benchmark=row['benchmark'], task_id=row['task_id'], turn=row['turn']), destination)


def anchors(tokens, count):
    # Each anchor has a generated feature to correct and at least one token to predict.
    size = len(tokens)-2
    return [1+(2*j+1)*size//(2*min(count,size)) for j in range(min(count,max(0,size)))]


def predictions(backend, method, item, anchor, net):
    draft = backend.drafts[method]
    device = backend.embed.weight.device
    n = item['n_prompt']
    start = n + anchor
    h = item['h'][method][:start].to(device)
    if net is not None:
        tail = h[n:]
        h = torch.cat([h[:n], tail-net(tail, item['signal'].to(device)[None])])
    tail_ids = item['tokens'].to(device)
    if method == 'eagle3':
        a = draft.midlayer.self_attn
        depth = min(backend.matrix['eagle3_draft_tokens'], len(tail_ids)-anchor-1)
        cache = h.new_zeros((2,1,a.kv_heads,start+depth,a.head_dim))
        shifted = item['shifted'][:start].to(device)
        with torch.no_grad():
            for p in range(0,n,256):
                end = min(n,p+256)
                draft.step(backend.embed(shifted[p:end][None]), h[p:end][None], cache, p)
        for p in range(n,start,256):
            end = min(start,p+256)
            cache = cache.clone()
            hidden = draft.step(backend.embed(shifted[p:end][None]), h[p:end][None], cache, p)[:, -1:]
        rows = []
        for k in range(depth):
            logits = draft.lm_head(draft.norm(hidden))[0,0]
            true = tail_ids[anchor+k+1]
            ix = int(true)
            pred = logits.detach().argmax()
            matches = bool(pred + draft.d2t[pred] == true)
            rows.append((logits, backend.reduced[ix], matches))
            if k+1 < depth:
                cache = cache.clone()
                hidden = draft.step(backend.embed(true.view(1,1)), hidden, cache, start+k)
        return rows
    block = torch.full((1,draft.block_size), draft.mask_token_id, dtype=torch.long, device=device)
    block[0,0] = tail_ids[anchor]
    noise = backend.embed(block)
    pos = torch.arange(start+draft.block_size, device=device)[None]
    rotary = draft.rotary_emb(noise,pos)
    hidden = noise
    for layer in draft.layers:
        hidden = layer(hidden_states=hidden, target_hidden=h[None], attention_mask=None, position_ids=pos,
                       past_key_value=None, use_cache=False, position_embeddings=rotary)
    depth = min(draft.block_size-1,len(tail_ids)-anchor-1)
    logits = draft.compute_logits(draft.norm(hidden)[:,1:depth+1], backend.head)[0]
    truth = tail_ids[anchor+1:anchor+depth+1]
    hits = (logits.detach().argmax(-1) == truth).tolist()
    return list(zip(logits, truth, hits))


def train(backend, method, rows, options, destination, history_path=None):
    from scripts.common.alfworld_runs import write
    seed = options['seed']
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = backend.embed.weight.device
    backend.embed.requires_grad_(False)
    backend.head.requires_grad_(False)
    draft = backend.drafts[method].requires_grad_(False)
    if method == 'eagle3':
        token_map = torch.arange(len(draft.d2t),device=device)+draft.d2t
        if len(token_map.unique()) != len(token_map) or not draft.t2d[token_map].all():
            raise ValueError('Invalid EAGLE reduced-vocabulary map')
        backend.reduced = torch.full((len(draft.t2d),), -100, dtype=torch.long, device=device)
        backend.reduced[token_map] = torch.arange(len(token_map),device=device)
    training = [r for r in rows if r['split']=='train']
    valid = [r for r in rows if r['split']=='val']

    def load(row):
        return torch.load(row['features'], map_location='cpu', mmap=True)

    signals = torch.stack([load(r)['signal'] for r in training])
    net = build_rectifier(torch, backend.lm.config.hidden_size, signals.shape[1], options['rank']).to(device)
    net.mean.copy_(signals.mean(0))
    net.std.copy_(signals.std(0,unbiased=False).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=options['lr'], weight_decay=1e-4)

    @torch.no_grad()
    def evaluate(model):
        counts = defaultdict(lambda:[0,0])
        for row in valid:
            item = load(row)
            for a in anchors(item['tokens'],options['anchors']):
                results = predictions(backend,method,item,a,model)
                count = next((i for i,(_,_,hit) in enumerate(results) if not hit),len(results))
                c = counts[row['benchmark']]
                c[0] += count
                c[1] += 1
        if set(counts) != {r['benchmark'] for r in valid}:
            raise ValueError('No usable validation anchors for a benchmark')
        scores = {b:h/n for b,(h,n) in counts.items()}
        return dict(macro=sum(scores.values())/len(scores), per_benchmark=scores)

    history = [dict(epoch=0,validation=evaluate(None))]
    best = -math.inf
    for epoch in range(1,options['epochs']+1):
        rng.shuffle(training)
        total, positions = 0., 0
        for row in training:
            item = load(row)
            aa = anchors(item['tokens'],options['anchors'])
            opt.zero_grad()
            usable = 0
            for a in aa:
                results = predictions(backend,method,item,a,net)
                logits = torch.stack([v[0] for v in results])
                labels = torch.stack([v[1] for v in results])
                valid_count = int((labels != -100).sum())
                if valid_count:
                    loss = torch.nn.functional.cross_entropy(logits,labels,ignore_index=-100,reduction='sum')
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite development cross entropy')
                    loss.backward()
                    total += float(loss.detach())
                    usable += valid_count
            if usable:
                for parameter in net.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(usable)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                positions += usable
        if not positions:
            raise ValueError('Empty training supervision')
        score = evaluate(net)
        history.append(dict(epoch=epoch, loss=total/positions, validation=score))
        write(history_path or destination.with_suffix('.json'),history)
        if score['macro'] > best:
            best = score['macro']
            torch.save(dict(state=net.state_dict(),hidden=backend.lm.config.hidden_size,signals=signals.shape[1],
                            rank=options['rank'],method=method,target=backend.matrix['target'],epoch=epoch,
                            signal_layers=backend.full_layers,draft_layers=list(draft.target_layer_ids)),destination)
