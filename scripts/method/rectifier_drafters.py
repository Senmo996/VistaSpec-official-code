"""Drafter-specific pieces of the visually conditioned rectifier (ReTurn C3) for MSD (Qwen2.5-VL) and EAGLE-3
(Qwen3-VL taobao-mnn head); the HiViS pieces stay in extract_rectifier_data.py / train_visual_rectifier.py.

Each probe gives, for one calibration request teacher-forced on its recorded output:
  extract(request, output)  the tensors one training item needs (drafter rows of the recent-2 crop, original and
                            compacted positions, the target attention signals of the last prompt row)
  logits(item, h, device)   the frozen drafter's logits over the scored rows, differentiable in h (the rectified
                            features), and the target token ids they are scored against
Where the rectifier acts, as in decoding (generated rows only):
  MSD      the target last-layer features before the drafter's fc fusion (same place as HiViS and rectifier 68f179);
           image rows bypass the fusion in MSD, so their features are unused
  EAGLE-3  the drafter's fc output over the three target layers (same place as rectifier 7b2d8c)
"""
import ast
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.method.analyze_rectifier_headroom import POLICY, SETUPS

IMAGE_PAD, VISION_START = 151655, 151652
SIGNAL_GROUPS = ('hidden_image', 'hidden_text')
BENCHMARKS = {'qwen25': ['balrog', 'sokoban', 'crafter', 'osworld'], 'qwen3vl': ['balrog', 'sokoban', 'crafter']}


def all_items(model):
    """Every calibration request of the model's earlier rectifier, split by that rectifier's validation tasks."""
    import torch
    from scripts.method.calibrate_feature_offset import calibration_items, source_items
    saved = torch.load(SETUPS[model]['rectifier'], map_location='cpu')
    runs = saved['calibration']
    runs = ast.literal_eval(runs) if isinstance(runs, str) and runs.startswith('[') else runs
    runs = (runs if isinstance(runs, list) else [runs]) + list(saved.get('adaptation_calibration') or [])
    val = set(saved['val_tasks'])
    items = []
    for run_dir in runs:
        run_dir = ROOT / run_dir
        run = json.loads((run_dir / 'run.json').read_text())
        built = source_items(run['sources'], run['tasks'], run['skip']) if run.get('sources') else calibration_items(run['tasks'])
        recorded = {(r['benchmark'], r['task_id'], r['turn']) for r in map(json.loads, (run_dir / 'results' / 'per-request.jsonl').open())}
        for it in built:
            if it['benchmark'] in BENCHMARKS[model] and it['output'] is not None:
                if (it['benchmark'], it['task_id'], it['turn']) not in recorded:
                    raise ValueError(f'Rebuilt item not in calibration run {run_dir.name}: {it["task_id"]} turn {it["turn"]}')
                split = 'val' if f'{it["benchmark"]}/{it["task_id"]}' in val else 'train'
                items.append(dict(it, split=split, source_run=str(run_dir.relative_to(ROOT))))
    return items


def _inputs(b, request, output, qwen3):
    """Processor inputs of the request with the recorded output appended (teacher forcing)."""
    from sdbench.runtime import prepare_messages
    torch = b.torch
    messages, _ = prepare_messages(request['messages'])
    text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
    inputs = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')
    extra = torch.tensor([output], dtype=inputs['input_ids'].dtype)
    pairs = [('input_ids', extra), ('attention_mask', torch.ones_like(extra))]
    if qwen3:
        pairs.append(('mm_token_type_ids', torch.zeros_like(extra)))
    for key, value in pairs:
        inputs[key] = torch.cat((inputs[key], value.to(inputs[key].dtype)), dim=1)
    return inputs.to(b.device)


def _groups(torch, ids, keep):
    image = ids == IMAGE_PAD
    return dict(hidden_image=image & ~keep, hidden_text=~image & ~keep)


def _rows(torch, ids_list, start, device):
    """Kept drafter rows (recent-2 crop) that predict a next-next token, and their scored targets."""
    from sdbench.backends.hivis import turn_keep_mask
    L = len(ids_list)
    keep = torch.tensor(turn_keep_mask(ids_list, **POLICY), device=device)
    rows = keep.nonzero().flatten()
    rows = rows[rows <= L - 2]
    target = torch.full((rows.numel(),), -1, dtype=torch.long, device=device)
    scored = (rows >= start - 1) & (rows <= L - 3)
    ids = torch.tensor(ids_list, device=device)
    target[scored] = ids[rows[scored] + 2]
    return keep, rows, target, scored


def chain_allowed(torch, n, r, k, device):
    """[M, n + (k - 1) M] bool: the depth-k row of anchor r[i] sees rows <= r[i], its own rows of depths 2..k-1 and
    itself (the depth-j rows of all anchors are stored as block j - 2 after the n base rows)."""
    M = r.numel()
    allowed = torch.zeros(M, n + (k - 1) * M, dtype=torch.bool, device=device)
    allowed[:, :n] = torch.arange(n, device=device)[None] <= r[:, None]
    eye = torch.arange(M, device=device)
    for j in range(k - 1):
        allowed[eye, n + j * M + eye] = True
    return allowed


def chain_rows(torch, target, r, k, n):
    """Indices (clamped) and validity of the depth-k rows of anchors r: token r + k as input, target_{r+k-1}."""
    idx = r + k - 1
    ok = idx < n
    idx = idx.clamp_max(n - 1)
    return idx, ok & (target[idx] >= 0)


class MsdProbe:
    """MSD drafter on Qwen2.5-VL (pinned MSD weights, agent long-context backend, same worker config as the screen)."""
    model, positions = 'qwen25', 'row'

    def __init__(self):
        from sdbench.backends.agent_msd import AgentMsdBackend
        from sdbench.backends.agent_return import HiddenAttentionMass
        from scripts.method.run_method_screen import BALROG_RUN, MSD_DRAFT
        base = json.loads((BALROG_RUN / 'run.json').read_text())
        config = dict({k: v for k, v in base['workers']['hivis'].items() if k != 'visual_probe_interval'},
                      **MSD_DRAFT, backend='qwen-agent-msd', method='msd')
        if len(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')) == 1:
            # one 46 GB card (as Q25 in analyze_rectifier_headroom.py): no layer split, smaller causal prefill chunks
            config.update(target_split_layer=None, prefill_chunk_size=256)
        self.backend = AgentMsdBackend(config)
        self.torch = self.backend.torch
        self.mass = HiddenAttentionMass(self.backend)
        for p in list(self.backend.draft.parameters()) + list(self.backend.head.parameters()):
            p.requires_grad_(False)

    def extract(self, request, output):
        from sdbench.backends.hivis import turn_keep_mask
        from sdbench.runtime import resolve_generation
        b, torch = self.backend, self.torch
        inputs = _inputs(b, request, output, qwen3=False)
        ids = inputs['input_ids'][0]
        ids_list, L = ids.tolist(), ids.shape[0]
        P = L - len(output)
        keep, rows, target, scored = _rows(torch, ids_list, P, b.device)
        if turn_keep_mask(ids_list[:P], **POLICY) != keep[:P].tolist():
            raise ValueError('Turn mask of the prompt changed with the output appended')
        self.mass.arm(P - 1, _groups(torch, ids, keep))
        generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
        try:
            with torch.inference_mode(), torch.cuda.device(b.device):
                state = b._prefill_custom(inputs, generation)
            signals = self.mass.collect()
        finally:
            self.mass.disarm()
        tok = ids[rows + 1]
        item = dict(h=state['hidden'][0, rows].float().cpu().clone(), e=state['embeds'][0, rows + 1].float().cpu().clone(),
                    tok=tok.cpu(), target=target.cpu(), gen=(rows >= P).cpu(), pos=rows.cpu(),
                    pos_compact=torch.arange(rows.numel()), signals={g: torch.tensor(signals[g]) for g in SIGNAL_GROUPS})
        b.release_idle_resources()
        del state
        torch.cuda.empty_cache()
        return item, dict(tokens=L, kept_rows=int(rows.numel()), scored=int(scored.sum()), image_rows=int((tok == IMAGE_PAD).sum()))

    def logits(self, item, h, device, compact):
        """Drafter rows (h_r, e_{r+1}, token r+1) in one causal pass, as MSD's first proposal over the cropped prompt."""
        torch, d = self.torch, self.backend.draft
        dtype = d.fc.weight.dtype
        tok = item['tok'].to(device)
        pos = (item['pos_compact'] if compact else item['pos']).to(device)
        image = [int((tok == IMAGE_PAD).sum())] if bool((tok == VISION_START).any()) else []
        d.reset()
        out = type(d).forward(d, h[None].to(dtype), input_ids=tok[None], inputs_embeds=item['e'].to(device)[None].to(dtype),
                              position_ids=pos[None], use_cache=False, image_tokens_num=image)
        sel = (item['target'] >= 0).to(device)
        return self.backend.head(out[0, sel]).float(), item['target'][item['target'] >= 0].to(device)

    def chain(self, item, h, device, compact, depth):
        """[(logits, target, valid)] for draft depths 1..depth of every scored row r, as one branch of MSD's tree:
        depth k reads the drafter output of depth k - 1 (uncorrected), token r + k, slot position of row r + k - 1."""
        torch, d = self.torch, self.backend.draft
        dtype = d.fc.weight.dtype
        tok, e = item['tok'].to(device), item['e'].to(device)
        pos = (item['pos_compact'] if compact else item['pos']).to(device)
        target = item['target'].to(device)
        n = h.shape[0]
        image = [int((tok == IMAGE_PAD).sum())] if bool((tok == VISION_START).any()) else []
        d.reset()
        out, kv = type(d).forward(d, h[None].to(dtype), input_ids=tok[None], inputs_embeds=e[None].to(dtype),
                                  position_ids=pos[None], use_cache=True, image_tokens_num=image)
        r = (target >= 0).nonzero().ravel()
        feat = out[0][r]
        res = [(self.backend.head(feat).float(), target[r], torch.ones_like(r, dtype=torch.bool))]
        for k in range(2, depth + 1 if r.numel() > 1 else 1):  # the tree mask needs more than one new row
            idx, ok = chain_rows(torch, target, r, k, n)
            d.tree_mask = chain_allowed(torch, n, r, k, device)[None, None].float()
            try:
                o, kv = type(d).forward(d, feat[None], input_ids=tok[idx][None], inputs_embeds=e[idx][None].to(dtype),
                                        position_ids=pos[idx][None], past_key_values=kv, use_cache=True, image_tokens_num=[])
            finally:
                d.reset()
            feat = o[0]
            res.append((self.backend.head(feat).float(), target[idx], ok))
        return res


class Qwen3Probe:
    """EAGLE-3 taobao-mnn head on Qwen3-VL (fc over three target layers; every row incl. image rows)."""
    model, positions = 'qwen3vl', 'mrope'

    def __init__(self):
        from scripts.method.analyze_rectifier_headroom import Q3
        from sdbench.backends.qwen3vl_return import Qwen3HiddenAttentionMass
        self.q3 = Q3(False)
        self.backend, self.torch = self.q3.backend, self.q3.torch
        self.mass = Qwen3HiddenAttentionMass(self.backend)
        d = self.backend.draft
        for p in d.parameters():
            p.requires_grad_(False)
        torch = self.torch
        target_ids = torch.arange(d.d2t.numel(), device=d.d2t.device) + d.d2t
        self.t2d = torch.full((int(target_ids.max()) + 2,), -1, dtype=torch.long, device=d.d2t.device)
        self.t2d[target_ids] = torch.arange(d.d2t.numel(), device=d.d2t.device)

    def extract(self, request, output):
        from sdbench.backends.hivis import turn_keep_mask
        from sdbench.backends.qwen3vl_return import compact_positions
        b, torch = self.backend, self.torch
        inputs = _inputs(b, request, output, qwen3=True)
        ids = inputs['input_ids'][0]
        ids_list, L = ids.tolist(), ids.shape[0]
        P = L - len(output)
        keep, rows, target, scored = _rows(torch, ids_list, P, b.device)
        if turn_keep_mask(ids_list[:P], **POLICY) != keep[:P].tolist():
            raise ValueError('Turn mask of the prompt changed with the output appended')
        self.mass.arm(P - 1, _groups(torch, ids, keep))
        try:
            f = self.q3.features(request, output)
            signals = self.mass.collect()
        finally:
            self.mass.disarm()
        if f['ids_list'] != ids_list or f['start'] != P:
            raise ValueError('Probe prefill and extraction inputs disagree')
        d = b.draft
        positions = f['positions'].to(b.device)
        compact, _ = compact_positions(positions, keep)
        with torch.inference_mode(), torch.cuda.device(b.device):
            h = d.fc(f['hidden'][rows]).float().cpu().clone()
        n = rows.numel()
        item = dict(h=h, tok=ids[rows + 1].cpu(), target=target.cpu(), gen=(rows >= P).cpu(), pos=positions[:, rows].cpu(),
                    pos_compact=compact[:, :n].cpu(), signals={g: torch.tensor(signals[g]) for g in SIGNAL_GROUPS})
        del f
        torch.cuda.empty_cache()
        return item, dict(tokens=L, kept_rows=int(n), scored=int(scored.sum()), image_rows=int((ids[rows + 1] == IMAGE_PAD).sum()))

    def logits(self, item, h, device, compact):
        """One causal pass of the EAGLE-3 layer over the rows (single block: the cache is written once), draft vocabulary.
        Targets outside the draft vocabulary get index -100 (ignored by the loss, counted as misses in top-1)."""
        torch, d = self.torch, self.backend.draft
        dtype = d.fc.weight.dtype
        tok = item['tok'].to(device)
        pos = (item['pos_compact'] if compact else item['pos']).to(device)
        n = h.shape[0]
        d.begin(n + 8, pos, 0)
        try:
            out = d.layer(d.embed(tok).to(dtype), h.to(dtype), pos, 0, d.causal(n, 0))
        finally:
            d.release()
        sel = (item['target'] >= 0).to(device)
        target = item['target'][item['target'] >= 0].to(device)
        return d.lm_head(d.norm(out[sel])).float(), self.to_draft(target)

    def to_draft(self, target):
        """Target token ids -> draft vocabulary ids; -100 outside it (ignored by the loss, a miss in top-1)."""
        torch = self.torch
        mapped = torch.where(target < self.t2d.numel(), self.t2d[target.clamp(min=0, max=self.t2d.numel() - 1)], -1)
        return torch.where(mapped >= 0, mapped, -100)

    def chain(self, item, h, device, compact, depth):
        """[(logits, target, valid)] for draft depths 1..depth of every scored row r, as one branch of the EAGLE-3 tree
        (Eagle3Draft.propose): depth k reads the layer output of depth k - 1 (not the fc output the rectifier corrects),
        token r + k, the generated-row position of slot r + k - 1."""
        torch, d = self.torch, self.backend.draft
        dtype = d.fc.weight.dtype
        tok = item['tok'].to(device)
        pos = (item['pos_compact'] if compact else item['pos']).to(device)
        target = item['target'].to(device)
        n = h.shape[0]
        r = (target >= 0).nonzero().ravel()
        M = r.numel()
        minimum = torch.finfo(torch.float32).min
        d.begin(n + (depth - 1) * M + 8, pos, 0)
        try:
            out = d.layer(d.embed(tok).to(dtype), h.to(dtype), pos, 0, d.causal(n, 0))
            feat = out[r]
            res = [(d.lm_head(d.norm(feat)).float(), self.to_draft(target[r]), torch.ones_like(r, dtype=torch.bool))]
            for k in range(2, depth + 1):
                d.cache = d.cache.clone()  # later writes must not touch the cache views saved for backward
                idx, ok = chain_rows(torch, target, r, k, n)
                allowed = chain_allowed(torch, n, r, k, device)
                bias = torch.where(allowed, 0.0, minimum)
                o = d.layer(d.embed(tok[idx]).to(dtype), feat, pos[:, idx], n + (k - 2) * M, bias)
                feat = o
                res.append((d.lm_head(d.norm(o)).float(), self.to_draft(target[idx]), ok))
        finally:
            d.release()
        return res

    def to_target(self, draft_ids):
        d = self.backend.draft
        return draft_ids + d.d2t[draft_ids]


class Qwen3DraftProbe(Qwen3Probe):
    """Training-only Qwen3-VL probe on one GPU: the EAGLE-3 drafter and the target's token embedding (FP32, as the full
    backend loads them), without the target layers. logits/chain are those of Qwen3Probe; extract needs Qwen3Probe."""

    def __init__(self):
        import torch
        from types import SimpleNamespace
        from safetensors import safe_open
        from safetensors.torch import load_file
        from sdbench.backends.eagle3_draft import Eagle3Draft
        from scripts.method.run_method_screen import MNN, QWEN3VL_WORKER
        device = torch.device('cuda:0')
        target = Path(QWEN3VL_WORKER['target_path'])
        name = 'model.language_model.embed_tokens.weight'
        shard = json.loads((target / 'model.safetensors.index.json').read_text())['weight_map'][name]
        with safe_open(str(target / shard), framework='pt') as f:
            weight = f.get_tensor(name)
        embed = torch.nn.Embedding.from_pretrained(weight.to(torch.float32), freeze=True).to(device)
        path = Path(MNN['draft_path']).resolve()
        draft = Eagle3Draft(json.loads((path / 'config.json').read_text()), embed)
        draft.load_state_dict(load_file(str(path / 'model.safetensors'), device='cpu'), strict=True)
        draft.to(device=device, dtype=torch.float32)
        draft.d2t, draft.t2d = draft.d2t.long(), draft.t2d.bool()
        for p in draft.parameters():
            p.requires_grad_(False)
        self.backend, self.torch = SimpleNamespace(draft=draft, device=device, torch=torch), torch
        target_ids = torch.arange(draft.d2t.numel(), device=device) + draft.d2t
        self.t2d = torch.full((int(target_ids.max()) + 2,), -1, dtype=torch.long, device=device)
        self.t2d[target_ids] = torch.arange(draft.d2t.numel(), device=device)

    def extract(self, request, output):
        raise NotImplementedError('Feature extraction needs the target: use Qwen3Probe')


PROBES = {'msd': MsdProbe, 'eagle3-qwen3vl': Qwen3Probe}
TRAIN_PROBES = dict(PROBES, **{'eagle3-qwen3vl': Qwen3DraftProbe})  # training reads stored features only
