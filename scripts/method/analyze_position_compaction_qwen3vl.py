"""Position compaction (ReTurn C2) for the EAGLE-3 taobao-mnn drafter on Qwen3-VL, offline (issue-diagnosis.md 3.8).

prepare --run-type debug [--gpus 2,3] [--headroom RUN_DIR]
execute --run-dir DIR

Question: C2 is one rule for every drafter that reads target features: the drafter sees its rows at the positions they
would have if the rows it does not see had never been in the sequence (sdbench/backends/qwen3vl_return.py). On Qwen3-VL
the drafter keeps image rows, so under the turn-aware crop the only gap is where the old turns were. Does closing it
keep (or raise) drafter top-1? Offline first: only if it passes is the decoding check (variant set
qwen3vl-compact-check of run_method_screen.py) run on GPUs.

Items and features: those of the Qwen3-VL headroom run (rectifier 7b2d8c validation turns, teacher-forced recorded
output, one target prefill per item). Drafter top-1 on the output tokens, recent2 context (rows cropped), schemes:
  orig     original target positions (current crop; reproduces recent2 A of the headroom run)
  compact  C2: each kept run shifted to start after the previous run's largest position (compact_positions)
  flat     0..n-1 on all three axes (drops the 2D layout of image rows; description only, decides nothing)
No rectifier: the Qwen3-VL C3 will be trained on the adopted positions. Decision rule in run.json, fixed before running.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_rectifier_headroom import POLICY, SETUPS, Q3, items_for

HEADROOM = ROOT / 'outputs/experiments/debug/agent-sd-method/20261111-125047-rectifier-headroom-qwen3vl-2a179e'
SCHEMES = ('orig', 'compact', 'flat')
DECISION = ('Recent2 context, token-weighted drafter top-1 per benchmark (BALROG, Sokoban, Crafter), compact against orig. '
            'C2 goes on to the Qwen3-VL decoding check if it loses no more than 0.3 point on every benchmark; it is reported '
            'as helping only on benchmarks where it gains at least 1.0 point. If it loses more than 0.3 point on any '
            'benchmark, C2 is dropped for Qwen3-VL without a decoding check. flat is a description and decides nothing.')


def top1(probe, f, rows, pos):
    b, torch = probe.backend, probe.torch
    d = b.draft
    L, start = len(f['ids_list']), f['start']
    keep = rows <= L - 2
    rows, pos = rows[keep], pos[:, keep]
    with torch.inference_mode(), torch.cuda.device(b.device):
        d.begin(rows.numel() + 8, f['positions'], f['delta'])  # positions are passed per chunk below
        h = d.fc(f['hidden'][rows])
        emb = d.embed(f['ids'][rows + 1]).to(h.dtype)
        outs = []
        for c in range(0, rows.numel(), d.chunk):
            n = min(d.chunk, rows.numel() - c)
            outs.append(d.layer(emb[c:c + n], h[c:c + n], pos[:, c:c + n], c, d.causal(n, c)))
        out = torch.cat(outs)
        sel = (rows >= start - 1) & (rows <= L - 3)
        top = d.lm_head(d.norm(out[sel])).argmax(-1)
        pred = top + d.d2t[top]
        target = f['ids'][rows[sel] + 2]
        d.release()
        return int((pred == target).sum()), int(target.numel())


def analyze(out, run):
    import torch
    from collections import defaultdict
    from sdbench.backends.hivis import turn_keep_mask
    from sdbench.backends.qwen3vl_return import compact_positions
    probe = Q3(len(run['gpus']) == 1)
    device = probe.backend.device
    measured = {(x['benchmark'], x['task_id'], x['turn']): x for x in map(json.loads, (Path(run['headroom']) / 'results/per-item.jsonl').open())}
    items, _ = items_for('qwen3vl', run['tasks'])
    stream = (out / 'results' / 'per-item.jsonl').open('x')
    sums, rows_out = defaultdict(int), []
    for k, it in enumerate(items):
        bench = it['benchmark']
        h = measured[(bench, it['task_id'], it['turn'])]
        f = probe.features(it['request'], it['output'])
        keep = torch.tensor(turn_keep_mask(f['ids_list'], **POLICY), device=device)
        rows = keep.nonzero().flatten()
        compact, shift = compact_positions(f['positions'].to(device), keep)
        pos = {'orig': f['positions'][:, rows].to(device), 'compact': compact,
               'flat': torch.arange(rows.numel(), device=device)[None].expand(3, -1)}
        row = dict(benchmark=bench, task_id=it['task_id'], turn=it['turn'], rows=len(f['ids_list']), recent2_rows=int(rows.numel()),
                   runs=1 + int((rows[1:] != rows[:-1] + 1).sum()), shift=-shift, max_position=int(f['positions'].max()),
                   A_recent2_headroom=h['recent2_A'])
        count = None
        for scheme in SCHEMES:
            hit, n = top1(probe, f, rows, pos[scheme])
            if count is not None and n != count:
                raise ValueError('Schemes scored different numbers of tokens')
            count = n
            row[scheme] = hit / max(n, 1)
            sums[(bench, scheme)] += hit
        sums[(bench, 'tokens')] += count
        row['reproduces_headroom'] = abs(row['orig'] - h['recent2_A']) < 1e-9
        row['scored_tokens'] = count
        rows_out.append(row)
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        del f
        torch.cuda.empty_cache()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(items)))
    stream.close()
    benches = [b for b in SETUPS['qwen3vl']['benchmarks'] if any(x['benchmark'] == b for x in rows_out)]
    table = {}
    for b in benches:
        n = sums[(b, 'tokens')]
        table[b] = {s: 100 * sums[(b, s)] / n for s in SCHEMES}
        table[b].update(scored_tokens=n, compact_gain_points=table[b]['compact'] - table[b]['orig'],
                        flat_gain_points=table[b]['flat'] - table[b]['orig'])
    gains = {b: table[b]['compact_gain_points'] for b in benches}
    passed = min(gains.values()) >= -0.3
    summary = dict(benchmarks=table, decision=dict(rule=DECISION, passes=passed, helps_on=[b for b, g in gains.items() if g >= 1.0],
                   next_step='qwen3vl-compact-check decoding run' if passed else 'drop C2 for Qwen3-VL'),
                   reproduces_headroom=all(x['reproduces_headroom'] for x in rows_out))
    write(out / 'results' / 'position-compaction.json', summary, exclusive=True)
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
          decision=summary.get('decision'), reproduces_headroom=summary.get('reproduces_headroom'),
          raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, tasks, gpus, headroom):
    items, chosen = items_for('qwen3vl', tasks)
    out, run = archive(run_type, 'position-compaction-qwen3vl', 'profile')
    directory(out / 'results', '# results\n\n[position-compaction.json](position-compaction.json): top-1 per benchmark and position '
              'scheme with the decision; [per-item.jsonl](per-item.jsonl): every request; live.json: progress.')
    paths = [Path(__file__), ROOT / 'scripts/method/analyze_rectifier_headroom.py', ROOT / 'scripts/method/runs.py',
             ROOT / 'scripts/method/analyze_feature_drift.py', ROOT / 'scripts/method/calibrate_feature_offset.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    per_item = headroom / 'results/per-item.jsonl'
    run.update(purpose='Position compaction (ReTurn C2) on the Qwen3-VL taobao-mnn EAGLE-3 head: teacher-forced drafter top-1 under '
               'the recent-2-turn crop with original, compacted and flat positions. No decoding.',
               question='Does closing the position gap of the dropped turns keep or raise drafter top-1 on Qwen3-VL?',
               model='qwen3vl', drafter='taobao-mnn EAGLE-3', headroom=str(headroom), tasks=tasks, tasks_per_benchmark=chosen,
               items=len(items), policy=POLICY, decision_rule=DECISION, gpus=gpus,
               budget=dict(gpu_count=len(gpus), model_calls=f'{len(items)} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All items processed; orig reproduces recent2 A of the headroom run; position-compaction.json written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(per_item): digest(per_item), str(SETUPS['qwen3vl']['rectifier']): digest(SETUPS['qwen3vl']['rectifier'])})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                    str(ROOT / SETUPS['qwen3vl']['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], items=len(items))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug'], default='debug')
    parser.add_argument('--tasks', type=int, default=3)
    parser.add_argument('--gpus', default='2,3')
    parser.add_argument('--headroom', type=Path, default=HEADROOM)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.tasks, args.gpus.split(','), args.headroom) if args.action == 'prepare'
                     else execute(args.run_dir))
