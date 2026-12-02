"""Visual position compaction for the HiViS drafter (docs/research/issue-diagnosis.md section 3.8).

prepare --run-type debug [--gpus 4] [--headroom RUN_DIR]
execute --run-dir DIR

Question: past images hurt the drafter mostly through the room they take, not their pixels (section 3.5: removing past
images +4-6 top-1 points on the full context, same-size gray images within 1 point). HiViS prunes image rows from the
drafter but keeps every kept row's original position, so each past image leaves a gap of hundreds of positions in the
drafter's rotary positions; the turn-aware crop adds one more gap where the old turns were. Does renumbering the drafter
rows close to the drafter's training range recover that loss, without touching the target (outputs stay lossless)?

Items and features: those of the headroom run (rectifier validation turns, teacher-forced recorded output, one target
prefill per item). Drafter top-1 on the output tokens, contexts `full` (all pruned rows) and `recent2` (turn-aware
crop), position schemes:
  orig    original token index (current HiViS and ReTurn)
  image   index among the pruned rows: image gaps closed, the gap of the dropped turns kept
  all     consecutive over the kept rows (recent2 only; equals `image` on the full context)
each without and with the rectifier (68f179, generated rows). B (past images removed) is read from the headroom run.
Decision rule in run.json, fixed before running.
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
from scripts.method.analyze_rectifier_headroom import POLICY, SETUPS, Q25, delta, items_for, rectifier

HEADROOM = ROOT / 'outputs/experiments/debug/agent-sd-method/20261111-114546-rectifier-headroom-qwen25-521828'
SCHEMES = {'full': ('orig', 'image'), 'recent2': ('orig', 'image', 'all')}
DECISION = ('Recent2 context, token-weighted top-1 per benchmark. A position scheme is adopted for the method if, against '
            'orig, it gains >= 1.0 point on at least 3 of 4 benchmarks and loses no more than 0.3 point on any, both without '
            'and with the rectifier; if both image and all qualify, the one with the larger mean gain. Otherwise drafter '
            'positions stay original. The full-context rows only describe original HiViS and decide nothing.')


def top1(probe, f, rows, positions, rect=None):
    b, torch = probe.backend, probe.torch
    L, start = len(f['ids_list']), f['start']
    keep = rows <= L - 2
    rows, positions = rows[keep], positions[keep]
    cpu = rows.cpu()
    h = f['hidden'][:, cpu].to(b.device)
    if rect is not None:
        gen = rows >= start
        h[:, gen] = h[:, gen] - rect(h[:, gen])
    with torch.inference_mode(), torch.cuda.device(b.device):
        b.draft.reset_kv()
        b.draft.reset()
        out, _ = b.draft(h, inputs_embeds=f['embeds'][:, cpu + 1].to(b.device), position_ids=positions[None], use_cache=True)
        b.draft.reset_kv()
        sel = (rows >= start - 1) & (rows <= L - 3)
        pred = b.head(out[0, sel]).argmax(-1)
        target = f['ids'][0, rows[sel] + 2]
        return int((pred == target).sum()), int(target.numel())


def analyze(out, run):
    import torch
    from collections import defaultdict
    from sdbench.backends.agent_draft import past_image_count
    from sdbench.backends.hivis import turn_keep_mask
    probe = Q25(len(run['gpus']) == 1)
    device = probe.backend.device
    r = rectifier('qwen25', device)
    measured = {(x['benchmark'], x['task_id'], x['turn']): x for x in map(json.loads, (Path(run['headroom']) / 'results/per-item.jsonl').open())}
    items, _ = items_for('qwen25', run['tasks'])
    stream = (out / 'results' / 'per-item.jsonl').open('x')
    sums, rows_out = defaultdict(int), []
    for k, it in enumerate(items):
        bench, images = it['benchmark'], past_image_count(it['request'])
        h = measured[(bench, it['task_id'], it['turn'])]
        f = probe.features(it['request'], it['output'])
        f['positions'] = f['positions'].to(device)
        L = len(f['ids_list'])
        ctx = {'full': torch.arange(L, device=device),
               'recent2': torch.tensor(turn_keep_mask(f['ids_list'], **POLICY), device=device).nonzero().flatten()}
        rect = (lambda x, bench=bench, images=images: delta(r, x, bench, images)) if images else None
        row = dict(benchmark=bench, task_id=it['task_id'], turn=it['turn'], past_images=images, rows=L,
                   recent2_rows=int(ctx['recent2'].numel()), max_position=int(f['positions'][0, -1]),
                   B_recent2=h['recent2_B'], B_full=h['full_B'], A_recent2_headroom=h['recent2_A'])
        count = None
        for name, rows in ctx.items():
            pos = {'orig': f['positions'][0, rows], 'image': rows, 'all': torch.arange(rows.numel(), device=device)}
            for scheme in SCHEMES[name]:
                for tag, rc in (('', None), ('_rect', rect)):
                    hit, n = top1(probe, f, rows, pos[scheme], rc)
                    if count is not None and n != count:
                        raise ValueError('Conditions scored different numbers of tokens')
                    count = n
                    row[f'{name}_{scheme}{tag}'] = hit / max(n, 1)
                    sums[(bench, name, scheme + tag)] += hit
            sums[(bench, name, 'tokens')] += count
        row['reproduces_headroom'] = (abs(row['recent2_orig'] - h['recent2_A']) < 1e-9
                                      and abs(row['recent2_orig_rect'] - h['recent2_A_rect']) < 1e-9)
        row['scored_tokens'] = count
        rows_out.append(row)
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        del f
        torch.cuda.empty_cache()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(items)))
    stream.close()
    benches = [b for b in SETUPS['qwen25']['benchmarks'] if any(x['benchmark'] == b for x in rows_out)]
    table = {}
    for b in benches:
        t = {}
        for name, schemes in SCHEMES.items():
            n = sums[(b, name, 'tokens')]
            t[name] = {s + tag: 100 * sums[(b, name, s + tag)] / n for s in schemes for tag in ('', '_rect')}
            t[name]['scored_tokens'] = n
        w = [x for x in rows_out if x['benchmark'] == b]
        t['B_recent2'] = 100 * sum(x['B_recent2'] * x['scored_tokens'] for x in w) / sum(x['scored_tokens'] for x in w)
        table[b] = t
    verdict = {}
    for scheme in ('image', 'all'):
        ok = True
        gains = []
        for tag in ('', '_rect'):
            g = [table[b]['recent2'][scheme + tag] - table[b]['recent2']['orig' + tag] for b in benches]
            gains += g
            ok &= sum(x >= 1.0 for x in g) >= 3 and min(g) >= -0.3
        verdict[scheme] = dict(qualifies=bool(ok), mean_gain_points=sum(gains) / len(gains))
    passing = [s for s, v in verdict.items() if v['qualifies']]
    adopted = max(passing, key=lambda s: verdict[s]['mean_gain_points']) if passing else 'orig'
    summary = dict(benchmarks=table, schemes=verdict, adopted=adopted, rule=DECISION)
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
          adopted=summary.get('adopted'), schemes=summary.get('schemes'), raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, tasks, gpus, headroom):
    items, chosen = items_for('qwen25', tasks)
    out, run = archive(run_type, 'position-compaction-qwen25', 'profile')
    directory(out / 'results', '# results\n\n[position-compaction.json](position-compaction.json): top-1 per benchmark, context and '
              'position scheme with the decision; [per-item.jsonl](per-item.jsonl): every request.')
    paths = [Path(__file__), ROOT / 'scripts/method/analyze_rectifier_headroom.py', ROOT / 'scripts/method/runs.py',
             ROOT / 'scripts/method/analyze_feature_drift.py', ROOT / 'scripts/method/calibrate_feature_offset.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    rect = SETUPS['qwen25']['rectifier']
    run.update(purpose='Visual position compaction: HiViS drafter top-1 with its rows renumbered to close the position gaps '
               'left by pruned past images and dropped turns, against original positions, with and without the rectifier.',
               question='Do the position gaps of pruned past images explain the past-image cost, and does closing them recover it?',
               model='qwen25', rectifier=str(rect), headroom=str(headroom), tasks=tasks, tasks_per_benchmark=chosen,
               items=len(items), policy=POLICY, decision_rule=DECISION, gpus=gpus,
               budget=dict(gpu_count=len(gpus), model_calls=f'{len(items)} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All items processed; original scheme reproduces the headroom run; position-compaction.json written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(rect): digest(rect), str(headroom / 'results/per-item.jsonl'): digest(headroom / 'results/per-item.jsonl')})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                    str(ROOT / SETUPS['qwen25']['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], items=len(items))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--tasks', type=int, default=3)
    parser.add_argument('--gpus', default='4')
    parser.add_argument('--headroom', type=Path, default=HEADROOM)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.tasks, args.gpus.split(','), args.headroom) if args.action == 'prepare'
                     else execute(args.run_dir))
