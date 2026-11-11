"""CPU diagnosis of the open issues in docs/research/progress-and-issues.md (no GPU, existing results only).

prepare [--run-type debug]   archive an analysis run and start it in tmux (CPU)
execute --run-dir DIR

Four read-only checks; the answers they support are written up in docs/research/issue-diagnosis.md:
  timing     cycle time split into drafting and verification by context length (whole-trajectory formal runs for
             Qwen2.5-VL, late/early screens for Qwen3-VL), and the decode speedup the method variants would reach if
             the drafter cost matched its visible context (drafting seconds per cycle taken from requests shorter
             than SHORT tokens). The projection is an estimate, not a measurement.
  crop       single-layer HiViS drafter with random weights: dropping the rows hidden by the turn policy before the
             drafter (original position ids kept) gives the same draft trees as the additive attention mask used now.
  rectifier  retrain the rectifier on the saved calibration feature pairs with the held-out tasks of the formal
             rectifiers: games only (reproduces 4a8041), OSWorld only, and all five benchmarks jointly.
  vocab      share of AR output tokens inside the reduced vocabulary of each Qwen3-VL EAGLE-3 head.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import glob
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

FORMAL, DEBUG = 'outputs/experiments/formal/agent-sd-method/', 'outputs/experiments/debug/agent-sd-method/'
SOURCES = {
    'q25_main': [FORMAL + '20261109-193345-method-screen-main-fee0a7', FORMAL + '20261109-161124-method-screen-main-13008f'],
    'q3_late': [DEBUG + '20261111-035558-method-screen-qwen3vl-mnn-method-f55f56'],
    'q3_early': [DEBUG + '20261109-142454-method-screen-qwen3vl-drafters-9d585d'],
    'q3_drafters_late': [DEBUG + '20261109-144139-method-screen-qwen3vl-drafters-9e55b3'],
    'calibration': [FORMAL + '20261109-011735-feature-offset-calibration-efa445', FORMAL + '20261108-234702-feature-offset-calibration-e09f50',
                    FORMAL + '20261111-020008-feature-offset-calibration-8cad5b'],
    'rectifiers': [FORMAL + '20261109-020600-rectifier-rank64-4a8041', FORMAL + '20261111-030608-rectifier-adapt-68f179'],
}
DRAFTS = {'aq-medai': 'models/EAGLE3-Qwen3-VL-8B-AQ-MedAI/model.safetensors', 'mnn': 'models/EAGLE3-Qwen3-VL-8B-taobao-mnn/model.safetensors'}
BINS = [0, 3000, 8000, 14000, 20000, 28000, 36000, 70000]
SHORT = 3000  # requests shorter than this give the drafting cost of a drafter whose context is a few turns


def rows_of(runs):
    rows = []
    for run in runs:
        seen = set()
        files = sorted(glob.glob(str(ROOT / run / 'results/group?-measurements.jsonl'))) + glob.glob(str(ROOT / run / 'results/reused-measurements.jsonl'))
        for f in files:
            for line in open(f):
                r = json.loads(line)
                k = (r['request_id'], r['variant'])
                if k not in seen:
                    seen.add(k)
                    rows.append(r)
    return rows


def bin_of(tokens):
    for lo, hi in zip(BINS, BINS[1:]):
        if lo <= tokens < hi:
            return f'{lo // 1000}k-{hi // 1000}k'


def by_context(rows):
    """Per variant and context bin: AR seconds per token, drafting and verification seconds per cycle, speedup."""
    ar = {r['request_id']: r for r in rows if r['variant'] == 'ar'}
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        a = ar.get(r['request_id'])
        if r['variant'] == 'ar' or r['benchmark'] == 'gui-odyssey' or a is None or not r.get('verification_cycle_count'):
            continue
        g = agg[(r['variant'], bin_of(r['input_tokens']))]
        for k, v in (('requests', 1), ('cycles', r['verification_cycle_count']), ('draft', r['draft_seconds']), ('verify', r['verify_seconds']),
                     ('decode', r['decode_seconds']), ('accepted', r['accepted_committed']), ('ar_decode', a['decode_seconds']),
                     ('ar_tokens', a['output_tokens'])):
            g[k] += v
    out = []
    for (variant, ctx), g in sorted(agg.items(), key=lambda kv: (kv[0][0], int(kv[0][1].split('k')[0]))):
        step = g['ar_decode'] / g['ar_tokens']
        out.append(dict(variant=variant, context=ctx, requests=int(g['requests']), ar_ms_per_token=1000 * step,
                        draft_ms_per_cycle=1000 * g['draft'] / g['cycles'], verify_ms_per_cycle=1000 * g['verify'] / g['cycles'],
                        cycle_in_ar_steps=g['decode'] / g['cycles'] / step, accepted_length=g['accepted'] / g['cycles'],
                        decode_speedup=g['ar_decode'] / g['decode']))
    return out


def short_draft_cost(rows):
    cost = defaultdict(lambda: [0.0, 0])
    for r in rows:
        if r['variant'] != 'ar' and r['benchmark'] != 'gui-odyssey' and r['input_tokens'] < SHORT and r.get('verification_cycle_count'):
            cost[r['variant']][0] += r['draft_seconds']
            cost[r['variant']][1] += r['verification_cycle_count']
    return {v: s / n for v, (s, n) in cost.items()}


def projection(rows, cost_of, late_turn=None):
    """Decode speedup per benchmark and variant; for turn-aware variants also with drafting at the short-context cost.

    All trajectories of a benchmark have the same length here, so the plain sum over sampled turns equals the
    weighted whole-trajectory estimate of summarize_trajectory.py (checked against the main table by the caller)."""
    ar = {r['request_id']: r for r in rows if r['variant'] == 'ar'}
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        a = ar.get(r['request_id'])
        if r['variant'] == 'ar' or r['benchmark'] == 'gui-odyssey' or a is None or not r.get('verification_cycle_count'):
            continue
        for scope in ['all'] + (['late'] if late_turn is not None and r['turn'] >= late_turn else []):
            g = agg[(r['benchmark'], r['variant'], scope)]
            g['ar'] += a['decode_seconds']; g['decode'] += r['decode_seconds']; g['draft'] += r['draft_seconds']
            g['cycles'] += r['verification_cycle_count']
    out = []
    for (bench, variant, scope), g in sorted(agg.items()):
        row = dict(benchmark=bench, variant=variant, scope=scope, measured_speedup=g['ar'] / g['decode'], draft_share_of_decode=g['draft'] / g['decode'])
        cost = cost_of(variant)
        if 'recent2' in variant and cost is not None:
            row['short_context_draft_ms_per_cycle'] = 1000 * cost
            row['projected_speedup'] = g['ar'] / (g['decode'] - g['draft'] + g['cycles'] * cost)
            row['projected_speedup_conservative'] = g['ar'] / (g['decode'] - g['draft'] + g['cycles'] * cost * 1.3)
        out.append(row)
    return out


def timing():
    q25 = rows_of(SOURCES['q25_main'])
    q25_cost = short_draft_cost(q25)
    q3_late, q3_early = rows_of(SOURCES['q3_late']), rows_of(SOURCES['q3_early'])
    mnn_cost = short_draft_cost(q3_early).get('eagle3_mnn')
    return dict(
        note='projected_* replace measured drafting seconds by cycles x the drafting cost on requests shorter than '
             f'{SHORT} tokens (conservative: 1.3x that cost). Estimates; a cropped drafter must be measured on GPU.',
        qwen25=dict(by_context=by_context(q25), short_context_draft_seconds_per_cycle=q25_cost,
                    projection=projection(q25, q25_cost.get, late_turn=44)),
        qwen3vl=dict(by_context=by_context(q3_late) + by_context(q3_early), short_context_draft_seconds_per_cycle={'eagle3_mnn (early run)': mnn_cost},
                     projection=projection(q3_late, lambda v: mnn_cost)))


def crop():
    """Same trees from pruned rows and from the attention mask, on the upstream HiViS drafter class (random weights, FP64)."""
    import torch
    sys.path[:0] = [str(ROOT / 'third_party/MMSpec'), str(ROOT / 'third_party/HiViS')]
    from sdbench.backends.hivis import IM_START, chunk_draft_prefill, turn_draft_attention, turn_keep_mask
    from hivis.model.cnets_hivis import Model
    from hivis.model.configs import EConfig
    torch.manual_seed(0)
    hidden_size = 48
    head = torch.nn.Linear(hidden_size, 5000, bias=False).double()

    def prompt(turns, length):
        ids = [IM_START, 8948] + [100] * 20
        for _ in range(turns):
            ids += [IM_START, 872] + [200] * length + [IM_START, 77091] + [300] * length
        return ids + [IM_START, 872] + [200] * length + [IM_START, 77091]

    def run(draft, ids, hidden, embeds, positions, later, cropped):
        keep = torch.tensor(turn_keep_mask(ids, observations=2, replies=2))
        draft.reset_kv(); draft.reset()
        draft.turn_keep = draft.turn_bias = None
        root, ids_t = torch.tensor([[7]]), torch.tensor([ids])
        if cropped:  # proposed: prune dropped rows as HiViS prunes image rows, positions kept
            ids_t, hidden, embeds, positions = ids_t[:, keep], hidden[:, keep], embeds[:, keep], positions[:, keep]
        else:        # current: every row stays in the drafter cache, dropped columns get an additive mask
            draft.turn_keep = keep
        trees, start = [], time.perf_counter()
        with torch.inference_mode():
            trees.append(draft.topK_genrate(hidden, torch.cat((ids_t, root), 1), head, None,
                                            input_embeds=torch.cat((embeds, draft.embed_tokens(root).double()), 1), position_ids=positions))
            for new_ids, new_hidden, new_root in later:  # committed tokens of later cycles
                ids_t = torch.cat((ids_t, new_ids), 1)
                trees.append(draft.topK_genrate(new_hidden, torch.cat((ids_t, new_root), 1), head, None))
        return trees, time.perf_counter() - start, int(draft.stable_kv[0][0].shape[2])

    cases = []
    for turns, length in ((6, 30), (60, 250)):
        ids = prompt(turns, length)
        n = len(ids)
        draft = Model(EConfig(vocab_size=151660, hidden_size=hidden_size, intermediate_size=96, num_hidden_layers=1, num_attention_heads=6,
                              num_key_value_heads=2, max_position_embeddings=2 * n + 512, qkv_bias=True),
                      total_tokens=20, depth=4, top_k=4, residual_count=4).double().eval()
        draft.init_tree()
        masked, pruned = deepcopy(draft), deepcopy(draft)
        chunk_draft_prefill(masked, 512); turn_draft_attention(masked); chunk_draft_prefill(pruned, 512)
        hidden, embeds = torch.randn(1, n, hidden_size).double(), torch.randn(1, n, hidden_size).double()
        positions = (torch.arange(n) + torch.arange(n) // 97 * 5)[None]  # gaps, as left by pruned image spans
        later = [(torch.randint(0, 5000, (1, k)), torch.randn(1, k, hidden_size).double(), torch.tensor([[11 + k]])) for k in (3, 1, 5, 2)]
        a, seconds_a, rows_a = run(masked, ids, hidden, embeds, positions, later, False)
        b, seconds_b, rows_b = run(pruned, ids, hidden, embeds, positions, later, True)
        cases.append(dict(prompt_rows=n, cycles=len(a), drafter_cache_rows_masked=rows_a, drafter_cache_rows_cropped=rows_b,
                          identical_trees=all(all(torch.equal(x[i], y[i]) for i in range(4)) for x, y in zip(a, b)),
                          cpu_seconds_masked=seconds_a, cpu_seconds_cropped=seconds_b))
    return dict(note='Random-weight single-layer HiViS drafter (upstream class), FP64, CPU; CPU seconds only illustrate the trend.', cases=cases)


def rectifier():
    import torch
    from scripts.method.train_rectifier import Rectifier, explained, load_pairs, tensors
    torch.set_num_threads(16)
    pairs, images = [], {}
    for c in SOURCES['calibration']:
        pairs += load_pairs(ROOT / c)
        for r in map(json.loads, (ROOT / c / 'results/per-request.jsonl').open()):
            images[(r['benchmark'], r['task_id'], r['turn'])] = r['past_images']
    val = set()
    for m in SOURCES['rectifiers']:  # held-out tasks of the formal rectifier and of its OSWorld adaptation
        val |= {tuple(v.split('/', 1)) for v in json.loads((ROOT / m / 'results/metrics.json').read_text())['val_tasks']}
    benchmarks = sorted({p['benchmark'] for p in pairs})
    shift = {}
    for b in benchmarks:
        own = [p for p in pairs if p['benchmark'] == b]
        diffs = [p['full'].float() - p['no_past_images'].float() for p in own]
        shift[b] = dict(requests=len(own), tokens=sum(d.shape[0] for d in diffs),
                        relative_norm=sum(float(d.norm(dim=-1).mean() / p['full'].float().norm(dim=-1).mean()) for d, p in zip(diffs, own)) / len(own),
                        per_request_mean_share=sum(float(d.mean(0).pow(2).sum() * d.shape[0] / d.pow(2).sum()) for d in diffs) / len(own))

    def fit(train_benchmarks, rank, label, steps=3000):
        torch.manual_seed(20261107)
        train = [p for p in pairs if p['benchmark'] in train_benchmarks and (p['benchmark'], p['task_id']) not in val]
        h, d, n, b = tensors(train, images, benchmarks)
        const = torch.stack([d[b == k].mean(0) if (b == k).any() else torch.zeros(h.shape[1]) for k in range(len(benchmarks))])
        net = Rectifier.build(h.shape[1], rank, len(benchmarks))
        with torch.no_grad():
            net.bias.copy_(const)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        scale = d.pow(2).mean().sqrt()
        held = {v: tensors([p for p in pairs if p['benchmark'] == v and (v, p['task_id']) in val], images, benchmarks) for v in train_benchmarks}
        merged = [torch.cat([held[v][i] for v in train_benchmarks]) for i in range(4)]
        best = (-1e9, None, 0)
        for step in range(steps):
            idx = torch.randint(0, h.shape[0], (512,))
            loss = ((net(h[idx], n[idx], b[idx]) - d[idx]) / scale).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 100 == 0 or step == steps - 1:
                with torch.no_grad():
                    value = explained(merged[1], net(merged[0], merged[2], merged[3]))
                if value > best[0]:
                    best = (value, {k: t.clone() for k, t in net.state_dict().items()}, step)
        net.load_state_dict(best[1])
        with torch.no_grad():
            return dict(label=label, rank=rank, train_benchmarks=train_benchmarks, train_tokens=int(h.shape[0]), selected_step=best[2],
                        train_explained=explained(d, net(h, n, b)),
                        held_out={v: dict(rectifier=explained(vd, net(vh, vn, vb)), constant=explained(vd, const[vb]))
                                  for v, (vh, vd, vn, vb) in held.items()})

    games = [b for b in benchmarks if b != 'osworld']
    fits = [fit(games, 64, 'games only (configuration of 4a8041)'), fit(['osworld'], 64, 'osworld only'),
            fit(['osworld'], 16, 'osworld only'), fit(['osworld'], 256, 'osworld only'),
            fit(benchmarks, 64, 'five benchmarks jointly'), fit(benchmarks, 256, 'five benchmarks jointly')]
    recorded = {m.split('-')[-1]: json.loads((ROOT / m / 'results/metrics.json').read_text()) for m in SOURCES['rectifiers']}
    return dict(note='Held-out tasks are those of 4a8041 and 68f179; the checkpoint is selected on them, as in train_rectifier.py.',
                held_out_tasks=sorted('/'.join(v) for v in val), shift_by_benchmark=shift, fits=fits, recorded_metrics=recorded)


def vocab():
    import torch
    from safetensors import safe_open
    inside = {}
    for name, path in DRAFTS.items():
        with safe_open(str(ROOT / path), 'pt') as f:
            inside[name] = f.get_tensor('t2d').bool()
    out = dict(draft_vocabulary={n: int(t.sum()) for n, t in inside.items()}, shared_tokens=int((inside['aq-medai'] & inside['mnn']).sum()), coverage=[])
    for phase, key in (('early', 'q3_early'), ('late', 'q3_drafters_late')):
        count = defaultdict(lambda: [0, 0, 0])
        for r in rows_of(SOURCES[key]):
            if r['variant'] == 'ar':
                ids = torch.tensor(r['output_token_ids'])
                c = count[r['benchmark']]
                c[0] += len(ids); c[1] += int(inside['aq-medai'][ids].sum()); c[2] += int(inside['mnn'][ids].sum())
        out['coverage'] += [dict(phase=phase, benchmark=b, output_tokens=c[0], aq_medai=c[1] / c[0], mnn=c[2] / c[0]) for b, c in sorted(count.items())]
    return out


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, done = 1, None, []
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        results = {}
        for name, check in (('timing', timing), ('crop-equivalence', crop), ('vocabulary', vocab), ('rectifier', rectifier)):
            results[name] = check()
            write(out / 'results' / (name + '.json'), results[name], exclusive=True)
            done.append(name)
            print(name, 'done', flush=True)
        code = 0 if all(c['identical_trees'] for c in results['crop-equivalence']['cases']) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, checks_written=done,
          conclusion='See docs/research/issue-diagnosis.md' if code == 0 else None, raw_results=str(out / 'results')))
    return code


def prepare(run_type):
    out, run = archive(run_type, 'issue-diagnosis', 'profile')
    directory(out / 'results', '# results\n\n[timing.json](timing.json): cycle time by context length and projected speedups; '
              '[crop-equivalence.json](crop-equivalence.json): cropped versus masked drafter context; [rectifier.json](rectifier.json): '
              'rectifier retrained on saved feature pairs; [vocabulary.json](vocabulary.json): draft vocabulary coverage. No subdirectories.')
    run.update(purpose='CPU diagnosis of the open issues in docs/research/progress-and-issues.md: drafting and verification cost by context '
               'length with projected speedups for a cropped drafter context, cropped-versus-masked equivalence, rectifier retraining on '
               'saved calibration pairs (OSWorld), and draft vocabulary coverage of the Qwen3-VL EAGLE-3 heads.',
               question='Are the listed issues caused by code errors, and which changes would resolve them?',
               sources={k: [str(ROOT / p) for p in v] for k, v in SOURCES.items()}, drafts=DRAFTS,
               budget=dict(gpu_count=0, model_calls=0, wall_clock_limit=None, retries=0),
               acceptance='All four checks written; cropped and masked drafter contexts give identical trees.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in
                              [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/train_rectifier.py', ROOT / 'sdbench/backends/hivis.py']})
    seal(out, run, ['env', 'CUDA_VISIBLE_DEVICES=', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug'], default='debug')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
