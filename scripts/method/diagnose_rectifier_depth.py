"""Offline draft-depth diagnostic of the visual rectifier (C3) on the HiViS drafter.

prepare --rectifier RUN_DIR/results/visual-rectifier.pt --data DATA_DIR [--gpu 4] [--depth 6]
execute --run-dir DIR

The rectifier is trained on depth-1 predictions only: every row reads a target feature. In decoding, the second and
later tree levels read the drafter's own output feature instead, which the rectifier never sees, while the history
rows they attend to are corrected. This script measures, on the validation items of the rectifier data, the drafter's
top-1 agreement along a greedy chain of depth 1..D under three settings:
  none       no correction anywhere (C1+C2 drafter)
  history    corrected target features on generated rows, deeper rows read the uncorrected drafter output
             (exactly what decoding does now)
  self       as history, and every drafter output fed to the next depth is corrected by the same rectifier
Depth-k row for scored row r: input (drafter output of depth k - 1, embedding of token r + k) at compacted position
r + k - 1, attending to rows <= r, its own chain and itself, predicting target_{r+k-1}. Depth k is scored where all
earlier depths are correct (conditional acceptance, as the decoding logs report it). Decoding (e28c5d, Crafter) shows
depth-3 acceptance 0.93 -> 0.82 with C3 while depth 1 rises; a first run of this script (6eb41b) covered depth 2 only.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_rectifier_headroom import SETUPS, Q25
from scripts.method.train_visual_rectifier import load, VisualRectifier

SETTINGS = ('none', 'history', 'self')
DECISION = ('Validation items of the rectifier data, token-weighted per benchmark, macro mean. The depth mismatch is '
            'supported if, at some depth k >= 2, the conditional top-1 under "history" is lower than under "none" by >= 1.0 '
            'point in the macro mean, while depth-1 top-1 under "history" is higher. If "self" then stays within 1.0 point of '
            '"none" or better at every depth >= 2, correcting the drafter output is a candidate '
            'fix; otherwise a depth-2 training objective is the candidate. Sanity: depth-1 macro must reproduce the '
            'validation of the rectifier run within 0.2 point.')


def chain(b, h, e, target, rect, s, device, correct_self, depth, chunk=512):
    """Greedy chain hits for anchors r: hits[k-1][i] says the depth-k prediction from anchor rows[i] equals
    target_{r+k-1}, valid[k-1][i] that this target exists. Depth k >= 2 reads the depth k-1 drafter output, the
    embedding of token r + k (the target's token, so hits are meaningful only when all earlier depths hit), sits at
    position r + k - 1 and attends to rows <= r, to its own earlier chain rows and to itself, as a chain in the tree."""
    import torch
    n = h.shape[0]
    dtype = b.draft.fc.weight.dtype
    b.draft.tree_mask = None
    out, cache = type(b.draft).forward(b.draft, h[None].to(dtype), inputs_embeds=e[None].to(dtype),
                                       position_ids=torch.arange(n, device=device)[None], use_cache=True)
    out = out[0]
    rows = (target >= 0).nonzero().ravel()
    hits = [b.head(out[rows]).argmax(-1) == target[rows]]
    valid = [torch.ones_like(hits[0])]
    deeper_hits = [[] for _ in range(depth - 1)]
    deeper_valid = [[] for _ in range(depth - 1)]
    for begin in range(0, rows.numel(), chunk):
        r = rows[begin:begin + chunk]
        m = r.numel()
        if m == 1:  # the drafter builds a causal mask only for more than one new row
            r = torch.cat([r, r])
        M = r.numel()
        feat, kv = out[r].float(), cache
        for k in range(2, depth + 1):
            if correct_self:
                feat = feat - rect(feat, s)
            idx = r + k - 1
            ok = idx < n
            idx = idx.clamp_max(n - 1)
            ok = ok & (target[idx] >= 0)
            past = kv[0][0].shape[2]
            mask = torch.zeros(1, 1, M, past + M, device=device)
            mask[0, 0, :, :n] = (torch.arange(n, device=device)[None] <= r[:, None]).float()
            for j in range(k - 1):  # own chain rows of earlier depths, then itself
                mask[0, 0, :, n + j * M:n + (j + 1) * M] = torch.eye(M, device=device)
            b.draft.tree_mask = mask
            o, kv = type(b.draft).forward(b.draft, feat[None].to(dtype), inputs_embeds=e[idx][None].to(dtype),
                                          position_ids=idx[None], past_key_values=kv, use_cache=True)
            b.draft.tree_mask = None
            feat = o[0].float()
            deeper_hits[k - 2].append((b.head(o[0]).argmax(-1) == target[idx])[:m])
            deeper_valid[k - 2].append(ok[:m])
    hits += [torch.cat(x) for x in deeper_hits]
    valid += [torch.cat(x) for x in deeper_valid]
    return hits, valid


def analyze(out, run):
    import torch
    probe = Q25(True)
    b, device = probe.backend, probe.backend.device
    b.draft.reset_kv()
    b.draft.reset()
    saved = torch.load(run['rectifier'], map_location='cpu')
    items = [it for it in load(Path(run['data'])) if it['split'] == 'val']
    net = VisualRectifier.build(saved['hidden'], saved['signals'], saved['rank'], True)
    net.load_state_dict(saved['states']['visual'])
    net = net.to(device).eval()
    counts = defaultdict(lambda: defaultdict(int))
    with torch.inference_mode(), torch.cuda.device(device):
        for item, it in enumerate(items):
            h0 = it['h'].to(device).float()
            e = it['e'].to(device)
            target = it['target'].to(device)
            s = it['s'].to(device)[None]
            gen = it['gen'].to(device)
            hc = h0.clone()
            hc[gen] = hc[gen] - net(hc[gen], s)
            D = run['depth']
            for name, h, cs in (('none', h0, False), ('history', hc, False), ('self', hc, True)):
                hits, valid = chain(b, h, e, target, net, s, device, cs, D)
                c = counts[it['benchmark']]
                alive = torch.ones_like(hits[0])
                for k in range(D):  # conditional acceptance: anchors whose chain survived depths < k + 1
                    v = valid[k] & alive
                    c[f'{name}_d{k + 1}_rows'] += int(v.sum())
                    c[f'{name}_d{k + 1}_hits'] += int((v & hits[k]).sum())
                    alive = alive & hits[k]
                c[name + '_anchors'] += int(hits[0].numel())
                c[name + '_chain_len'] += int(torch.stack([valid[k] & hits[k] for k in range(D)]).int().cumprod(0).sum())
            if item % 20 == 0:
                print(json.dumps(dict(item=item, of=len(items))), flush=True)
    per = {}
    for bench, c in sorted(counts.items()):
        per[bench] = dict(counts=dict(c))
        for name in SETTINGS:
            per[bench][name] = dict({f'depth{k}': 100 * c[f'{name}_d{k}_hits'] / max(c[f'{name}_d{k}_rows'], 1)
                                     for k in range(1, run['depth'] + 1)},
                                    mean_chain_accepted=c[name + '_chain_len'] / max(c[name + '_anchors'], 1))
    macro = {name: {m: sum(per[bb][name][m] for bb in per) / len(per) for m in per[next(iter(per))][name]} for name in SETTINGS}
    reference = json.loads((Path(run['rectifier']).parent / 'validation.json').read_text())['validation']
    sanity = dict(none=macro['none']['depth1'] - reference['uncorrected']['macro'],
                  history=macro['history']['depth1'] - reference['visual']['macro'])
    drops = {f'depth{k}': macro['none'][f'depth{k}'] - macro['history'][f'depth{k}'] for k in range(2, run['depth'] + 1)}
    decision = dict(sanity_depth1_minus_reference=sanity, sanity_ok=all(abs(v) <= 0.2 for v in sanity.values()),
                    mismatch_supported=max(drops.values()) >= 1.0 and macro['history']['depth1'] > macro['none']['depth1'],
                    none_minus_history_points=drops,
                    self_recovers=all(macro['self'][f'depth{k}'] >= macro['none'][f'depth{k}'] - 1.0 for k in range(2, run['depth'] + 1)),
                    rule=DECISION)
    summary = dict(per_benchmark=per, macro=macro, decision=decision, items=len(items))
    write(out / 'results' / 'depth.json', summary, exclusive=True)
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
          check_passed=code == 0 and bool(summary.get('decision', {}).get('sanity_ok')), exit_code=code, finished_at=now(),
          logs=run['logs'], error=error, macro=summary.get('macro'), decision=summary.get('decision'),
          raw_results=str(out / 'results')))
    print(json.dumps(summary.get('decision'), indent=1))
    return code


def prepare(rectifier, data, gpu, depth):
    out, run = archive('debug', f'rectifier-depth{depth}-hivis', 'profile')
    directory(out / 'results', '# results\n\n[depth.json](depth.json): conditional top-1 per depth per benchmark and setting, and the decision.')
    paths = [Path(__file__), ROOT / 'scripts/method/train_visual_rectifier.py', ROOT / 'scripts/method/analyze_rectifier_headroom.py',
             ROOT / 'scripts/method/runs.py']
    run.update(purpose='Diagnose why C3 lowers HiViS accepted length on Crafter (e28c5d): offline conditional drafter top-1 per '
               f'draft depth 1..{depth} along a greedy chain on validation items without correction, with corrected history only (as decoding), and with the '
               'drafter output corrected too.',
               question='Does correcting the history rows while deeper rows read uncorrected drafter outputs lower '
                        'agreement at some depth >= 2, as decoding shows at depth 3, and would correcting those outputs recover it?',
               rectifier=str(rectifier), data=str(data), gpus=[gpu], depth=depth, earlier_run='20261112-083605-rectifier-depth2-hivis-6eb41b', decision_rule=DECISION,
               budget=dict(gpu_count=1, items='validation split only', wall_clock_limit=None, retries=0),
               acceptance='depth.json written and depth-1 macro reproduces the rectifier validation within 0.2 point.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(rectifier): digest(rectifier), str(data / 'index.jsonl'): digest(data / 'index.jsonl')})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={gpu}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                    str(ROOT / SETUPS['qwen25']['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--rectifier', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--gpu', default='4')
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--run-dir', type=Path)
    a = parser.parse_args()
    if a.action == 'prepare':
        sys.exit(prepare(a.rectifier.resolve(), a.data.resolve(), a.gpu, a.depth))
    sys.exit(execute(a.run_dir))
