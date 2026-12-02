"""Rectifier headroom under the method's drafter context (docs/research/issue-diagnosis.md section 3.4, step 1).

prepare --run-type smoke|debug --model qwen25|qwen3vl [--tasks N] [--gpus a[,b]]
execute --run-dir DIR

Question: how much drafter top-1 do past images cost once the drafter already sees only the recent two turns, and how
much of it does the trained rectifier recover? The rectifier can recover at most what replacing the past image content
recovers, so it is worth keeping on a benchmark only where that headroom is clear.

Items: the rectifier's validation tasks (held out from its training) of each benchmark, every calibration turn of
those tasks, teacher-forced on the recorded target output (no decoding). Conditions for the same output:
  A  full history
  B  every past image removed (the rectifier's training target: content, length and positions all change)
  C  every past image replaced by a uniform gray image of the same size (same length and positions; current image kept)
Drafter contexts: `full` (every row) and `recent2` (turn-aware context with 2 observations and 2 replies, rows cropped).
In each context: drafter top-1 under A, under A with the rectifier on generated rows (scope 'generated', as in decoding),
and under B and C (each with the turn mask of its own sequence). removed = top1(B) - top1(A) is what the rectifier is
trained to reach; content = top1(C) - top1(A) is the part due to image content alone; recovered = top1(A + rectifier) - top1(A).
Qwen2.5-VL: HiViS drafter on the target's last-layer features, rectifier 68f179. Qwen3-VL: EAGLE-3 taobao-mnn head on
the fc-projected target layers, rectifier 7b2d8c. Decision rule (fixed before running) in run.json.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

E = ROOT / 'outputs/experiments/formal/agent-sd-method'
SETUPS = {
    'qwen25': dict(rectifier=E / '20261111-030608-rectifier-adapt-68f179/results/rectifier.pt',
                   benchmarks=['osworld', 'balrog', 'sokoban', 'crafter'], python='envs/qwen-msd/bin/python'),
    'qwen3vl': dict(rectifier=E / '20261111-035357-rectifier-rank64-7b2d8c/results/rectifier.pt',
                    benchmarks=['balrog', 'sokoban', 'crafter'], python='envs/gemma/bin/python'),
}
POLICY = dict(observations=2, replies=2)
DECISION = ('Per benchmark, recent2 context, headroom = max(removed, content): rectifier kept on if recovered >= 1.0 top-1 '
            'point; otherwise switched off for that benchmark (calibration-gated component) if headroom < 2.0 points, and a '
            'candidate for joint retraining (issue-diagnosis 3.4 step 3) if headroom >= 2.0 points.')


def items_for(model, tasks):
    """Calibration items of the rectifier's validation tasks, rebuilt exactly as the calibration runs built them."""
    import torch
    from scripts.method.calibrate_feature_offset import calibration_items, source_items
    saved = torch.load(SETUPS[model]['rectifier'], map_location='cpu')
    runs = saved['calibration']
    if isinstance(runs, str) and runs.startswith('['):
        import ast
        runs = ast.literal_eval(runs)
    runs = (runs if isinstance(runs, list) else [runs]) + list(saved.get('adaptation_calibration') or [])
    val = set(saved['val_tasks'])
    wanted = SETUPS[model]['benchmarks']
    chosen = {b: [t.split('/', 1)[1] for t in sorted(val) if t.startswith(b + '/')][:tasks] for b in wanted}
    items = []
    for run_dir in runs:
        run_dir = ROOT / run_dir
        run = json.loads((run_dir / 'run.json').read_text())
        built = source_items(run['sources'], run['tasks'], run['skip']) if run.get('sources') else calibration_items(run['tasks'])
        recorded = {(r['benchmark'], r['task_id'], r['turn']) for r in map(json.loads, (run_dir / 'results' / 'per-request.jsonl').open())}
        for it in built:
            if it['benchmark'] in chosen and it['task_id'] in chosen[it['benchmark']] and it['output'] is not None:
                if (it['benchmark'], it['task_id'], it['turn']) not in recorded:
                    raise ValueError(f'Rebuilt item not in calibration run {run_dir.name}: {it["task_id"]} turn {it["turn"]}')
                items.append(dict(it, source_run=str(run_dir.relative_to(ROOT))))
    missing = [b for b in wanted if not any(i['benchmark'] == b for i in items)]
    if missing:
        raise ValueError(f'No validation items for {missing}')
    return items, chosen


def rectifier(model, device):
    import torch
    saved = torch.load(SETUPS[model]['rectifier'], map_location='cpu')
    s = {k: v.to(device, torch.float32) for k, v in saved['state'].items()}
    return dict(down=s['down.weight'], up=s['up.weight'], scale=s['scale'], bias=s['bias'], benchmarks=list(saved['benchmarks']))


def delta(r, h, bench, images):
    import torch
    normed = torch.nn.functional.layer_norm(h.float(), (h.shape[-1],))
    i = r['benchmarks'].index(bench)
    return ((normed @ r['down'].T) @ r['up'].T + math.log1p(images) * r['scale'][i] + r['bias'][i]).to(h.dtype)


class Q25:
    """HiViS drafter on Qwen2.5-VL (target last-layer features, image rows pruned as in decoding)."""

    def __init__(self, single_gpu):
        from scripts.method.analyze_feature_drift import Probe, WORKER
        config = json.loads(WORKER.read_text())
        if single_gpu:  # one 46 GB card: no layer split, smaller causal prefill chunks to bound eager attention memory
            config['target_split_layer'] = None
            config['prefill_chunk_size'] = 256
        self.probe = Probe(config)
        self.torch, self.backend = self.probe.torch, self.probe.backend

    def features(self, request, output):
        f = self.probe.features(request, output)
        self.backend.release_idle_resources()  # drop the target KV cache before the next prefill
        f['hidden'], f['embeds'] = f['hidden'].cpu(), f['embeds'].cpu()  # three conditions per item: keep the big rows on CPU
        self.torch.cuda.empty_cache()
        f['ids_list'] = f['ids'][0].tolist()
        f['start'] = f['output_start']
        return f

    def top1(self, f, rows, rect=None):
        b, torch = self.backend, self.torch
        L, start = len(f['ids_list']), f['start']
        rows = rows[rows <= L - 2]
        cpu = rows.cpu()
        h = f['hidden'][:, cpu].to(b.device)
        if rect is not None:
            gen = rows >= start
            h[:, gen] = h[:, gen] - rect(h[:, gen])
        with torch.inference_mode(), torch.cuda.device(b.device):
            b.draft.reset_kv()
            b.draft.reset()
            # row r = (feature r, embedding of token r + 1) at its original position; predicts token r + 2
            out, _ = b.draft(h, inputs_embeds=f['embeds'][:, cpu + 1].to(b.device), position_ids=f['positions'][:, rows], use_cache=True)
            b.draft.reset_kv()
            sel = (rows >= start - 1) & (rows <= L - 3)
            pred = b.head(out[0, sel]).argmax(-1)
            target = f['ids'][0, rows[sel] + 2]
            return int((pred == target).sum()), int(target.numel())

    def release(self):
        self.backend.release_idle_resources()


class Q3:
    """EAGLE-3 taobao-mnn head on Qwen3-VL (fc over three target layers, every row incl. image rows)."""

    def __init__(self, single_gpu):
        from sdbench.backends.qwen3vl_eagle3 import Qwen3VLEagle3Backend
        from scripts.method.run_method_screen import MNN, QWEN3VL_WORKER
        if single_gpu:
            raise ValueError('Qwen3-VL-8B in FP32 needs a GPU pair')
        self.backend = Qwen3VLEagle3Backend(dict(QWEN3VL_WORKER, **MNN, backend='qwen3vl-eagle3', method='eagle3'))
        self.torch = self.backend.torch

    def features(self, request, output):
        from sdbench.runtime import prepare_messages, resolve_generation
        b, torch = self.backend, self.torch
        messages, _ = prepare_messages(request['messages'])
        text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
        inputs = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')
        extra = torch.tensor([output], dtype=inputs['input_ids'].dtype)
        for key, value in (('input_ids', extra), ('attention_mask', torch.ones_like(extra)), ('mm_token_type_ids', torch.zeros_like(extra))):
            inputs[key] = torch.cat((inputs[key], value.to(inputs[key].dtype)), dim=1)
        inputs = inputs.to(b.device)
        generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
        with torch.inference_mode(), torch.cuda.device(b.device):
            state = b._prefill_custom(inputs, generation)
        ids = state['input_ids'][0]
        f = dict(ids=ids, ids_list=ids.tolist(), hidden=state['hidden'][0], positions=state['positions'][:, 0],
                 delta=int(state['rope_delta'].reshape(-1)[0]), start=ids.shape[0] - len(output))
        b.release_idle_resources()
        return f

    def top1(self, f, rows, rect=None):
        b, torch = self.backend, self.torch
        d = b.draft
        L, start = len(f['ids_list']), f['start']
        rows = rows[rows <= L - 2]
        with torch.inference_mode(), torch.cuda.device(b.device):
            d.begin(rows.numel() + 8, f['positions'], f['delta'])
            h = d.fc(f['hidden'][rows])
            if rect is not None:
                gen = rows >= start
                h[gen] = h[gen] - rect(h[gen])
            emb = d.embed(f['ids'][rows + 1]).to(h.dtype)
            pos = f['positions'][:, rows]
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

    def release(self):
        self.backend.release_idle_resources()


def analyze(out, run):
    import torch
    from sdbench.backends.agent_draft import past_image_count
    from sdbench.backends.hivis import turn_keep_mask
    from scripts.method.analyze_blank_control import blank_past_images
    from scripts.method.calibrate_feature_offset import strip_past_images
    model = run['model']
    probe = (Q25 if model == 'qwen25' else Q3)(len(run['gpus']) == 1)
    device = probe.backend.device
    r = rectifier(model, device)
    blank_dir = directory(out / 'results' / 'blank-images', '# blank-images\n\nUniform gray PNGs (RGB 128,128,128), one per past-image '
                          'size, replacing past images in condition C. No subdirectories.')
    items, _ = items_for(model, run['tasks'])
    sums, rows_out = defaultdict(int), []
    stream = (out / 'results' / 'per-item.jsonl').open('x')  # one line per finished item, kept if a later item fails
    for k, it in enumerate(items):
        n, bench, images = len(it['output']), it['benchmark'], past_image_count(it['request'])
        fa = probe.features(it['request'], it['output'])
        fc = probe.features(blank_past_images(it['request'], blank_dir), it['output'])
        fb = probe.features(strip_past_images(it['request']), it['output'])
        if len(fa['ids_list']) != len(fc['ids_list']):
            raise ValueError('Gray past images changed the drafter sequence length')
        L = len(fa['ids_list'])
        def contexts(f):
            return {'full': torch.arange(len(f['ids_list']), device=device),
                    'recent2': torch.tensor(turn_keep_mask(f['ids_list'], **POLICY), device=device).nonzero().flatten()}
        ca, cb = contexts(fa), contexts(fb)
        rect = (lambda h, bench=bench, images=images: delta(r, h, bench, images)) if images else None
        row = dict(benchmark=bench, task_id=it['task_id'], turn=it['turn'], past_images=images, output_tokens=n,
                   rows=L, recent2_rows=int(ca['recent2'].numel()), rows_B=len(fb['ids_list']), source_run=it['source_run'])
        for name in ('full', 'recent2'):
            for cond, (f, keep, rc) in {'A': (fa, ca[name], None), 'A_rect': (fa, ca[name], rect), 'B': (fb, cb[name], None),
                                        'C': (fc, ca[name], None)}.items():
                hit, count = probe.top1(f, keep, rc)  # without past images rc is None: not applied in decoding either
                if cond != 'A' and count != row.get('_count', count):
                    raise ValueError('Conditions scored different numbers of output tokens')
                row['_count'] = count
                row[f'{name}_{cond}'] = hit / max(count, 1)
                sums[(bench, name, cond)] += hit
            sums[(bench, name, 'tokens')] += count
        row.pop('_count')
        rows_out.append(row)
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        del fa, fb, fc
        torch.cuda.empty_cache()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(items)))
    summary = {}
    for bench in [b for b in SETUPS[model]['benchmarks'] if any(x['benchmark'] == bench for x in rows_out)]:
        s = {}
        for name in ('full', 'recent2'):
            t = sums[(bench, name, 'tokens')]
            top = {c: sums[(bench, name, c)] / t for c in ('A', 'A_rect', 'B', 'C')}
            removed, content = 100 * (top['B'] - top['A']), 100 * (top['C'] - top['A'])
            s[name] = dict(top1=top, removed_points=removed, content_points=content, headroom_points=max(removed, content),
                           recovered_points=100 * (top['A_rect'] - top['A']), scored_tokens=t)
        h, rec = s['recent2']['headroom_points'], s['recent2']['recovered_points']
        s['decision'] = 'keep' if rec >= 1.0 else ('retrain' if h >= 2.0 else 'off')
        s['items'] = sum(x['benchmark'] == bench for x in rows_out)
        summary[bench] = s
    stream.close()
    write(out / 'results' / 'headroom.json', dict(decision_rule=DECISION, benchmarks=summary), exclusive=True)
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
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, headroom=summary,
          raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, model, tasks, gpus):
    items, chosen = items_for(model, tasks)
    out, run = archive(run_type, f'rectifier-headroom-{model}', 'profile')
    directory(out / 'results', '# results\n\n[headroom.json](headroom.json): drafter top-1 per benchmark, context and condition with the '
              'decision; [per-item.jsonl](per-item.jsonl): every request; [blank-images/](blank-images/README.md): the gray images.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/analyze_feature_drift.py',
             ROOT / 'scripts/method/analyze_blank_control.py', ROOT / 'scripts/method/calibrate_feature_offset.py',
             ROOT / 'scripts/method/run_method_screen.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    rect = SETUPS[model]['rectifier']
    run.update(purpose=f'Rectifier headroom on {model}: drafter teacher-forced top-1 with full history, with the rectifier, and with '
               'past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding.',
               question='Under the method\'s recent-2 context, is the top-1 cost of past image content large enough to correct, '
                        'and does the rectifier recover it?',
               model=model, rectifier=str(rect), tasks=tasks, tasks_per_benchmark=chosen, items=len(items), policy=POLICY,
               decision_rule=DECISION, gpus=gpus,
               budget=dict(gpu_count=len(gpus), model_calls=f'{3 * len(items)} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All items processed under both conditions; headroom.json written with a decision per benchmark.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths}, input_hashes={str(rect): digest(rect)})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', str(ROOT / SETUPS[model]['python']), '-B', '-u', __file__,
                    'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], items=len(items))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--model', choices=list(SETUPS), default='qwen25')
    parser.add_argument('--tasks', type=int, default=3, help='validation tasks per benchmark (the rectifiers hold out 3)')
    parser.add_argument('--gpus', default='4')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.model, args.tasks, args.gpus.split(',')) if args.action == 'prepare'
                     else execute(args.run_dir))
