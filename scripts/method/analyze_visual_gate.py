"""Visual signals for switching the rectifier on per request (docs/research/issue-diagnosis.md section 3.7).

prepare --run-type debug [--model qwen25] [--gpus 4] [--headroom RUN_DIR]
execute --run-dir DIR

Question: can a signal that is available before the first draft, and that measures how much the target relies on the
past images the drafter no longer sees, tell when the rectifier helps? Per item of the headroom run (the rectifier's
held-out validation turns), the rectifier gain is recent2_A_rect - recent2_A and the visual drift is recent2_B -
recent2_A, both already measured there. This run adds, from one teacher-forced target prefill per item:
  alpha_<group>  attention mass of the target's last prompt row (the row that yields the first output token) on each
                 key group, softmax over all keys, mean over heads, per layer and averaged over layers. Groups:
                 hidden_image = image tokens outside the recent-2 context (what the cropped drafter does not see),
                 hidden_text, visible_image, visible_text. One attention layer's output is
                 (1 - a) * visible part + a * hidden part, so the feature change caused by the hidden rows grows with
                 their mass a; hidden_image isolates the part due to past images.
  alpha_output_<group>  the same on the output rows (known only after decoding; for interpretation only).
  hidden_image_share     hidden image tokens / all tokens (no model needed).
  pixel_change           mean absolute gray-level change between the last two images, 64x64 (no model needed).
  rect_ratio             |rectifier delta| / |feature| on the last prompt row.
Analysis: within-benchmark Spearman correlation of every signal with the gain and with the drift, and a gate
simulation with the threshold chosen on the other benchmarks (leave one benchmark out). Decision rule in run.json,
fixed before running.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_rectifier_headroom import POLICY, SETUPS, Q25, delta, items_for, rectifier

HEADROOM = ROOT / 'outputs/experiments/debug/agent-sd-method/20261111-114546-rectifier-headroom-qwen25-521828'
IMAGE_PAD = 151655
GROUPS = ('hidden_image', 'hidden_text', 'visible_image', 'visible_text')
PRIMARY = 'alpha_hidden_image'
DECISION = ('Primary signal alpha_hidden_image (last prompt row, mean over layers and heads), gate = rectifier on when '
            'signal >= threshold. Adopt the visual gate if (i) its Spearman correlation with the per-item rectifier gain is '
            'positive within at least 3 of 4 benchmarks and the mean within-benchmark correlation is >= 0.3, and (ii) with '
            'the threshold chosen on the other three benchmarks, the gated gain is >= the always-on gain on at least 3 of '
            '4 benchmarks and no benchmark loses more than 0.3 top-1 points against always-on. Otherwise the rectifier '
            'stays on wherever calibration shows a positive gain. Other signals are exploratory: adopting one needs a '
            'confirmation on different tasks.')


class AttentionMass:
    """Forward hooks on the target attention layers: key-group attention mass of selected query rows."""

    def __init__(self, backend):
        import torch
        from importlib import import_module
        self.torch = torch
        modeling = import_module(type(backend.target).__module__)
        self.rope, self.repeat = modeling.apply_multimodal_rotary_pos_emb, modeling.repeat_kv
        self.layers = list(backend.target_decoder.layers)
        self.rows = self.groups = None
        self.mass = {}
        self.handles = [layer.self_attn.register_forward_hook(self._hook(i), with_kwargs=True) for i, layer in enumerate(self.layers)]

    def arm(self, rows, groups):
        self.rows, self.groups, self.mass = rows, groups, {}

    def _hook(self, index):
        def hook(module, args, kwargs, output):
            if self.rows is None:
                return
            torch = self.torch
            hs, cache = kwargs['hidden_states'], kwargs['past_key_value']
            end = int(cache[0].current_length)
            begin = end - hs.shape[1]
            rows = self.rows[(self.rows >= begin) & (self.rows < end)]
            if not rows.numel():
                return
            local = rows - begin
            heads, dim = module.num_heads, module.head_dim
            q = module.q_proj(hs[:, local]).view(1, rows.numel(), heads, dim).transpose(1, 2)
            cos, sin = kwargs['position_embeddings']
            q, _ = self.rope(q, q, cos[:, :, local], sin[:, :, local], module.rope_scaling['mrope_section'])
            k = self.repeat(cache[0].data[:, :, :end], module.num_key_value_groups)
            scores = (q.float() @ k.float().transpose(2, 3)) / math.sqrt(dim)
            future = torch.arange(end, device=rows.device)[None] > rows[:, None]
            p = scores.masked_fill(future[None, None], float('-inf')).softmax(-1).mean(1)[0]  # (rows, keys)
            for name, mask in self.groups.items():
                part = p[:, mask[:end]].sum(-1).double()
                for r, v in zip(rows.tolist(), part.tolist()):
                    self.mass.setdefault((name, r), {})[index] = v
        return hook

    def collect(self, row):
        return {g: [self.mass[(g, row)][i] for i in range(len(self.layers))] for g in self.groups}


def pixel_change(request):
    import numpy as np
    from sdbench.runtime import prepare_messages
    messages, _ = prepare_messages(request['messages'])
    images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
    if len(images) < 2:
        return None
    a, b = (np.asarray(im.convert('L').resize((64, 64)), dtype=np.float64) for im in images[-2:])
    return float(np.abs(a - b).mean() / 255)


def spearman(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None

    def ranks(v):  # average ranks for ties
        order = np.argsort(v, kind='mergesort')
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for value in np.unique(v):
            r[v == value] = r[v == value].mean()
        return r
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def gate_simulation(items, signal):
    """Leave one benchmark out: threshold maximizing the token-weighted gain on the others, applied to the held-out one."""
    benches = sorted({x['benchmark'] for x in items})
    out = {}
    for held in benches:
        train = [x for x in items if x['benchmark'] != held and x[signal] is not None]
        candidates = sorted({x[signal] for x in train}) + [math.inf]
        best = max(candidates, key=lambda t: (sum(x['weight'] * x['gain'] for x in train if x[signal] >= t), -t))
        test = [x for x in items if x['benchmark'] == held and x[signal] is not None]
        w = sum(x['weight'] for x in test)
        gated = sum(x['weight'] * x['gain'] for x in test if x[signal] >= best) / w
        on = sum(x['weight'] * x['gain'] for x in test) / w
        out[held] = dict(threshold=None if best == math.inf else best, gated_gain_points=gated, always_on_points=on,
                         switched_on=sum(x[signal] >= best for x in test), items=len(test))
    return out


def summarize(items):
    import numpy as np
    signals = sorted(k for k in items[0] if k.startswith(('alpha', 'hidden_image_share', 'pixel_change', 'rect_ratio'))
                     and not k.endswith('_layers'))
    benches = sorted({x['benchmark'] for x in items})
    result = {}
    for s in signals:
        per = {}
        for b in benches:
            sub = [x for x in items if x['benchmark'] == b and x[s] is not None]
            per[b] = dict(gain=spearman([x[s] for x in sub], [x['gain'] for x in sub]),
                          drift=spearman([x[s] for x in sub], [x['drift'] for x in sub]), items=len(sub),
                          median=float(np.median([x[s] for x in sub])) if sub else None)
        gains = [v['gain'] for v in per.values() if v['gain'] is not None]
        result[s] = dict(per_benchmark=per, mean_gain_correlation=float(np.mean(gains)) if gains else None,
                         positive_benchmarks=sum(g > 0 for g in gains), gate=gate_simulation(items, s))
    p = result[PRIMARY]
    wins = sum(v['gated_gain_points'] >= v['always_on_points'] - 1e-12 for v in p['gate'].values())
    worst = min(v['gated_gain_points'] - v['always_on_points'] for v in p['gate'].values())
    adopt = (p['positive_benchmarks'] >= 3 and (p['mean_gain_correlation'] or 0) >= 0.3 and wins >= 3 and worst >= -0.3)
    return dict(signals=result, decision=dict(primary=PRIMARY, adopt_visual_gate=adopt, gate_wins=wins,
                                               worst_change_points=worst, rule=DECISION))


def analyze(out, run):
    import torch
    from sdbench.backends.agent_draft import past_image_count
    from sdbench.backends.hivis import turn_keep_mask
    probe = Q25(len(run['gpus']) == 1)
    device = probe.backend.device
    r = rectifier(run['model'], device)
    mass = AttentionMass(probe.backend)
    measured = {(x['benchmark'], x['task_id'], x['turn']): x for x in map(json.loads, (Path(run['headroom']) / 'results/per-item.jsonl').open())}
    items, _ = items_for(run['model'], run['tasks'])
    stream = (out / 'results' / 'per-item.jsonl').open('x')
    rows_out = []
    for k, it in enumerate(items):
        key = (it['benchmark'], it['task_id'], it['turn'])
        if key not in measured:
            raise ValueError(f'Item missing from the headroom run: {key}')
        h = measured[key]
        request, output = it['request'], it['output']
        # Full target sequence (images expanded) to place the groups; same tokenization as the prefill.
        from sdbench.runtime import prepare_messages
        b = probe.backend
        messages, _ = prepare_messages(request['messages'])
        text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
        ids = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')['input_ids'][0].tolist() + list(output)
        P, L = len(ids) - len(output), len(ids)
        keep = torch.tensor(turn_keep_mask(ids, **POLICY), device=device)
        image = torch.tensor(ids, device=device) == IMAGE_PAD
        groups = dict(hidden_image=image & ~keep, hidden_text=~image & ~keep, visible_image=image & keep, visible_text=~image & keep)
        query = torch.arange(P - 1, L - 1, device=device)  # last prompt row, then the output rows
        mass.arm(query, groups)
        f = probe.features(request, output)
        mass.rows = None
        if f['ids'][0, f['start']:].tolist() != list(output):
            raise ValueError('Pruned prefill does not end with the recorded output')
        row =dict(benchmark=it['benchmark'], task_id=it['task_id'], turn=it['turn'], past_images=past_image_count(request),
                   tokens=L, prompt_tokens=P, output_tokens=len(output), hidden_image_tokens=int(groups['hidden_image'].sum()),
                   gain=100 * (h['recent2_A_rect'] - h['recent2_A']), drift=100 * (h['recent2_B'] - h['recent2_A']),
                   content=100 * (h['recent2_C'] - h['recent2_A']), weight=max(len(output) - 2, 1))
        first = mass.collect(P - 1)
        for g in GROUPS:
            row[f'alpha_{g}'] = sum(first[g]) / len(first[g])
            row[f'alpha_{g}_layers'] = first[g]
            per_row = [sum(mass.collect(q)[g]) / len(mass.layers) for q in range(P, L - 1)]
            row[f'alpha_output_{g}'] = sum(per_row) / len(per_row) if per_row else None
        row['hidden_image_share'] = row['hidden_image_tokens'] / L
        row['pixel_change'] = pixel_change(request)
        last = f['hidden'][0, f['start'] - 1].to(device)
        row['rect_ratio'] = (float(delta(r, last[None], it['benchmark'], row['past_images']).norm() / last.norm())
                             if row['past_images'] else 0.0)
        rows_out.append(row)
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        del f
        torch.cuda.empty_cache()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(items)))
    stream.close()
    summary = summarize(rows_out)
    write(out / 'results' / 'visual-gate.json', summary, exclusive=True)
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


def prepare(run_type, model, tasks, gpus, headroom):
    items, chosen = items_for(model, tasks)
    out, run = archive(run_type, f'visual-gate-{model}', 'profile')
    directory(out / 'results', '# results\n\n[visual-gate.json](visual-gate.json): correlations, gate simulation and decision; '
              '[per-item.jsonl](per-item.jsonl): signals of every request joined with the headroom measurements.')
    paths = [Path(__file__), ROOT / 'scripts/method/analyze_rectifier_headroom.py', ROOT / 'scripts/method/runs.py',
             ROOT / 'scripts/method/analyze_feature_drift.py', ROOT / 'scripts/method/calibrate_feature_offset.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    rect = SETUPS[model]['rectifier']
    run.update(purpose='Visual signals for a per-request rectifier gate: attention mass of the target on the past images the '
               'cropped drafter does not see, and model-free visual statistics, against the measured rectifier gain.',
               question='Does a visual signal available before drafting predict when the rectifier helps?',
               model=model, rectifier=str(rect), headroom=str(headroom), tasks=tasks, tasks_per_benchmark=chosen,
               items=len(items), policy=POLICY, decision_rule=DECISION, gpus=gpus,
               budget=dict(gpu_count=len(gpus), model_calls=f'{len(items)} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All items processed; visual-gate.json written with the decision.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(rect): digest(rect), str(headroom / 'results/per-item.jsonl'): digest(headroom / 'results/per-item.jsonl')})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                    str(ROOT / SETUPS[model]['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], items=len(items))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug'], default='debug')
    parser.add_argument('--model', choices=['qwen25'], default='qwen25')
    parser.add_argument('--tasks', type=int, default=3)
    parser.add_argument('--gpus', default='4')
    parser.add_argument('--headroom', type=Path, default=HEADROOM)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.model, args.tasks, args.gpus.split(','), args.headroom) if args.action == 'prepare'
                     else execute(args.run_dir))
