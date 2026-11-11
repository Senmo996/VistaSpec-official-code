"""Training data for the visually conditioned rectifier (docs/research/agent-sd-method.md, component C3).

prepare --run-type smoke|formal [--drafter hivis|msd|eagle3-qwen3vl] [--limit N] [--gpus 4]
execute --run-dir DIR

--drafter msd / eagle3-qwen3vl: the same per-request data for MSD on Qwen2.5-VL and for the EAGLE-3 taobao-mnn head on
Qwen3-VL (scripts/method/rectifier_drafters.py: kept rows include image rows, both original and compacted positions are
saved, MSD also saves the next tokens, EAGLE-3 saves the fc output instead of the three target layers). Data go to
outputs/data/rectifier-train/<drafter>-recent2/<RUN_TAG>/. The default (hivis) is unchanged.

One teacher-forced target prefill per calibration request of the Qwen2.5 rectifier (68f179: BALROG, Sokoban, Crafter,
OSWorld; GUI-Odyssey dropped), on the recorded target output. Saved per request, for the HiViS drafter under the method's
drafter context (recent 2 turns, rows cropped):
  h        target features of the kept drafter rows (FP32)
  e        input embedding of the token after each kept row (FP32): drafter row r reads (h_r, e_{r+1})
  target   token r + 2 predicted from row r (-1 where not an output token, i.e. not scored)
  gen      row is a generated (output) row: the rectifier acts on these only, as in decoding
  pos      original drafter position of each row (compaction renumbers them 0..n-1 at training time)
  signals  attention mass of the target's last prompt row on hidden_image / hidden_text / visible_image / visible_text keys,
           per layer (the visual-history signal the rectifier is conditioned on; available before the first draft)
The split follows the rectifier's own validation tasks (68f179 val_tasks), so the validation items equal those of the
headroom and position-compaction runs. Data go to outputs/data/rectifier-train/qwen25-recent2/<RUN_TAG>/.
"""
import argparse
import ast
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_rectifier_headroom import POLICY, SETUPS, Q25
from scripts.method.analyze_visual_gate import AttentionMass, GROUPS, IMAGE_PAD

BENCHMARKS = ['balrog', 'sokoban', 'crafter', 'osworld']
DATA = ROOT / 'outputs/data/rectifier-train/qwen25-recent2'
MODEL = {'hivis': 'qwen25', 'msd': 'qwen25', 'eagle3-qwen3vl': 'qwen3vl'}


def all_items():
    import torch
    from scripts.method.calibrate_feature_offset import calibration_items, source_items
    saved = torch.load(SETUPS['qwen25']['rectifier'], map_location='cpu')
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
            if it['benchmark'] in BENCHMARKS and it['output'] is not None:
                if (it['benchmark'], it['task_id'], it['turn']) not in recorded:
                    raise ValueError(f'Rebuilt item not in calibration run {run_dir.name}: {it["task_id"]} turn {it["turn"]}')
                split = 'val' if f'{it["benchmark"]}/{it["task_id"]}' in val else 'train'
                items.append(dict(it, split=split, source_run=str(run_dir.relative_to(ROOT))))
    return items


def select(items, limit):
    """All items, or (smoke) the first `limit` of each split so a training smoke can also validate."""
    if not limit:
        return items
    return [it for s in ('train', 'val') for it in [x for x in items if x['split'] == s][:limit]]


def analyze_probe(out, run):
    """MSD and Qwen3-VL EAGLE-3 (rectifier_drafters.py)."""
    import torch
    from sdbench.backends.agent_draft import past_image_count
    from scripts.method.rectifier_drafters import BENCHMARKS, PROBES, all_items as drafter_items
    probe = PROBES[run['drafter']]()
    data = ROOT / run['data_dir']
    items = select(drafter_items(probe.model), run.get('limit'))
    index = (data / 'index.jsonl').open('x')
    for k, it in enumerate(items):
        saved, counts = probe.extract(it['request'], it['output'])
        name = f'{k:04d}.pt'
        torch.save(saved, data / name)
        index.write(json.dumps(dict(file=name, benchmark=it['benchmark'], task_id=it['task_id'], turn=it['turn'], split=it['split'],
                                    past_images=past_image_count(it['request']), source_run=it['source_run'], **counts)) + '\n')
        index.flush()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(items)))
    index.close()
    rows = [json.loads(l) for l in (data / 'index.jsonl').open()]
    summary = {s: dict(items=sum(r['split'] == s for r in rows), scored=sum(r['scored'] for r in rows if r['split'] == s),
                       per_benchmark={bb: sum(r['split'] == s and r['benchmark'] == bb for r in rows) for bb in BENCHMARKS[probe.model]})
               for s in ('train', 'val')}
    write(out / 'results' / 'extraction.json', dict(data_dir=str(data.relative_to(ROOT)), **summary), exclusive=True)
    return summary


def analyze(out, run):
    import torch
    if run.get('drafter', 'hivis') != 'hivis':
        return analyze_probe(out, run)
    from sdbench.backends.agent_draft import past_image_count
    from sdbench.backends.hivis import turn_keep_mask
    from sdbench.runtime import prepare_messages
    probe = Q25(len(run['gpus']) == 1)
    b, device = probe.backend, probe.backend.device
    mass = AttentionMass(b)
    data = ROOT / run['data_dir']
    items = select(all_items(), run.get('limit'))
    index = (data / 'index.jsonl').open('x')
    for k, it in enumerate(items):
        request, output = it['request'], it['output']
        messages, _ = prepare_messages(request['messages'])
        text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
        ids = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')['input_ids'][0].tolist() + list(output)
        P, L = len(ids) - len(output), len(ids)
        keep = torch.tensor(turn_keep_mask(ids, **POLICY), device=device)
        image = torch.tensor(ids, device=device) == IMAGE_PAD
        groups = dict(hidden_image=image & ~keep, hidden_text=~image & ~keep, visible_image=image & keep, visible_text=~image & keep)
        mass.arm(torch.tensor([P - 1], device=device), groups)
        f = probe.features(request, output)
        mass.rows = None
        if f['ids'][0, f['start']:].tolist() != list(output):
            raise ValueError('Pruned prefill does not end with the recorded output')
        signals = mass.collect(P - 1)
        n_pruned, start = len(f['ids_list']), f['start']
        rows = torch.tensor(turn_keep_mask(f['ids_list'], **POLICY)).nonzero().flatten()
        rows = rows[rows <= n_pruned - 2]
        target = torch.full((rows.numel(),), -1, dtype=torch.long)
        scored = (rows >= start - 1) & (rows <= n_pruned - 3)
        target[scored] = f['ids'][0, rows[scored] + 2].cpu()
        name = f'{k:04d}.pt'
        torch.save(dict(h=f['hidden'][0, rows].float().clone(), e=f['embeds'][0, rows + 1].float().cpu().clone(), target=target,
                        gen=(rows >= start), pos=f['positions'][0, rows.to(f['positions'].device)].cpu(),
                        signals={g: torch.tensor(signals[g]) for g in GROUPS}), data / name)
        index.write(json.dumps(dict(file=name, benchmark=it['benchmark'], task_id=it['task_id'], turn=it['turn'], split=it['split'],
                                    past_images=past_image_count(request), tokens=L, kept_rows=int(rows.numel()),
                                    scored=int(scored.sum()), source_run=it['source_run'])) + '\n')
        index.flush()
        del f
        torch.cuda.empty_cache()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(items)))
    index.close()
    rows = [json.loads(l) for l in (data / 'index.jsonl').open()]
    summary = {s: dict(items=sum(r['split'] == s for r in rows), scored=sum(r['scored'] for r in rows if r['split'] == s),
                       per_benchmark={bb: sum(r['split'] == s and r['benchmark'] == bb for r in rows) for bb in BENCHMARKS})
               for s in ('train', 'val')}
    write(out / 'results' / 'extraction.json', dict(data_dir=str(data.relative_to(ROOT)), **summary), exclusive=True)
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
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, extraction=summary,
          data_dir=run['data_dir']))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, limit, gpus, drafter='hivis'):
    if drafter == 'hivis':
        items = all_items()
    else:
        from scripts.method.rectifier_drafters import all_items as drafter_items
        items = drafter_items(MODEL[drafter])
    model = MODEL[drafter]
    out, run = archive(run_type, 'rectifier-data-qwen25' if drafter == 'hivis' else f'rectifier-data-{drafter}', 'data')
    directory(out / 'results', '# results\n\n[extraction.json](extraction.json): item counts per split; the tensors are in the '
              'data directory named in run.json.')
    directory(DATA.parent, '# rectifier-train\n\nTraining data of the visually conditioned rectifier '
              '(scripts/method/extract_rectifier_data.py), one subdirectory per target model and drafter context.')
    directory(DATA, '# qwen25-recent2\n\nQwen2.5-VL-7B target features of the HiViS drafter rows kept by the recent-2-turn context, '
              'with the visual-attention signals; one subdirectory per extraction run (RUN_TAG), each with index.jsonl and one .pt '
              'per request.')
    root = DATA if drafter == 'hivis' else directory(DATA.parent / f'{drafter}-recent2', f'# {drafter}-recent2\n\n'
        f'Rows of the {drafter} drafter kept by the recent-2-turn crop (image rows included), with target features (MSD: last '
        'layer; EAGLE-3: its fc output), original and compacted positions and the visual-attention signals; one '
        'subdirectory per extraction run (RUN_TAG), each with index.jsonl and one .pt per request.')
    data = directory(root / out.name, f'# {out.name}\n\nFrom [{out.name}](../../../../experiments/{run_type}/agent-sd-method/{out.name}/run.json). '
                     'index.jsonl lists every request (benchmark, task, turn, split, file); each .pt holds h, e, target, gen, pos, signals.')
    paths = [Path(__file__), ROOT / 'scripts/method/analyze_rectifier_headroom.py', ROOT / 'scripts/method/analyze_visual_gate.py',
             ROOT / 'scripts/method/rectifier_drafters.py', ROOT / 'scripts/method/run_method_screen.py',
             ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/analyze_feature_drift.py',
             ROOT / 'scripts/method/calibrate_feature_offset.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    n = len(select(items, limit))
    run.update(purpose=f'Training data for the visually conditioned rectifier ({drafter} drafter): drafter rows of the recent-2 '
               f'context with target features and the target attention on hidden past images, for every {model} calibration request.',
               drafter=drafter, model=model,
               question='Data generation (no metric).', limit=limit, items=n, data_dir=str(data.relative_to(ROOT)),
               policy=POLICY, gpus=gpus, rectifier_split_from=str(SETUPS[model]['rectifier']),
               budget=dict(gpu_count=len(gpus), model_calls=f'{n} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='Every item saved; index.jsonl complete; extraction.json written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                    str(ROOT / SETUPS[model]['python']), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], items=n)))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--drafter', choices=list(MODEL), default='hivis')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--gpus', default='4')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.limit, args.gpus.split(','), args.drafter) if args.action == 'prepare' else execute(args.run_dir))
