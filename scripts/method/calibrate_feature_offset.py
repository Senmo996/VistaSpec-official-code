"""Calibrate the visual-history feature offset for the HiViS drafter on held-out calibration tasks.

prepare --run-type debug|formal [--tasks N]   archive a run and start it in tmux (one GPU pair, no decoding)
execute --run-dir DIR                         run the calibration (called by the launcher)

For each calibration request we build a second request with every past image removed (text history and
the current image kept), teacher-force the source output through the target in both conditions and take
the mean difference of the last-layer features at output positions. The offset direction is shared
across requests (cosine about 0.97 in the Sokoban drift screen), so one vector per benchmark, optionally
scaled by the number of past images, can be subtracted from the features the drafter reads.

Calibration tasks are disjoint from the screening and evaluation tasks: the first EVAL_TASKS tasks of
each benchmark are reserved for evaluation, and calibration takes tasks after them.
Output: results/offsets.pt with per-request offsets and the fitted per-benchmark vector and scale law.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_feature_drift import Probe, Qwen3Probe
from scripts.method.run_context_policy import BALROG_RUN, SOKOBAN_MEASURED, SOKOBAN_SOURCE

WORKER = ROOT / 'outputs/experiments/formal/agent-sd-cause-analysis/20261106-191248-draft-window-sokoban-268739/workers/hivis.json'
EVAL_TASKS = 40  # reserved for screening/evaluation in each benchmark
TURNS = {'balrog': [8, 16, 32, 48, 60], 'sokoban': [4, 8, 16, 24, 30], 'crafter': [8, 16, 32, 48, 60],
         'osworld': [8, 16, 24, 32, 40, 48]}  # osworld: 50-step replays (scripts/method/build_osworld.py)


def strip_past_images(request):
    req = deepcopy(request)
    users = [i for i, m in enumerate(req['messages']) if m['role'] == 'user']
    for i in users[:-1]:
        content = req['messages'][i]['content']
        if isinstance(content, list):
            req['messages'][i]['content'] = [b for b in content if b.get('type') != 'image']
    req['request_id'] += '/past_images_removed'
    return req


def source_items(sources, n_tasks, skip):
    """Calibration requests from other frozen data: rollout manifests (eligible tasks after the first `skip`, which
    are reserved for screening and evaluation) or GUI-Odyssey calibration.jsonl (disjoint episodes, no output yet)."""
    items = []
    for bench, path in sources.items():
        path = Path(path)
        if bench == 'gui-odyssey':
            by_task = {}
            for line in path.open():
                r = json.loads(line)
                by_task.setdefault(r['task_id'], []).append(r)
            for task_id in list(by_task)[:n_tasks]:
                for r in by_task[task_id]:
                    items.append(dict(benchmark=bench, task_id=task_id, turn=r['turn_id'], output=None,
                                      request={k: v for k, v in r.items() if k != 'reference_action'}))
            continue
        manifest = json.loads(path.read_text())
        eligible = [t for t in sorted(manifest['tasks'], key=lambda t: t['rank']) if t['turns'] > max(TURNS[bench])]
        for t in eligible[skip:skip + n_tasks]:
            lines = [json.loads(l) for l in open(t['task_file'])]
            for turn in TURNS[bench]:
                items.append(dict(benchmark=bench, task_id=t['task_id'], turn=turn, request=lines[turn]['conditions']['full_history'],
                                  output=lines[turn]['source_output']['token_ids']))
    return items


def calibration_items(n_tasks):
    items = []
    manifest = json.loads(Path(json.loads((BALROG_RUN / 'run.json').read_text())['manifest']).read_text())
    for t in [t for t in manifest['tasks'] if t['turns'] >= 64][EVAL_TASKS:EVAL_TASKS + n_tasks]:
        lines = {json.loads(l)['conditions']['full_history']['turn_id']: json.loads(l) for l in Path(t['task_file']).open()}
        for turn in TURNS['balrog']:
            item = lines[turn]
            items.append(dict(benchmark='balrog', task_id=t['task_id'], turn=turn, request=item['conditions']['full_history'],
                              output=item['source_output']['token_ids']))
    source_ar = {}
    for p in sorted((SOKOBAN_MEASURED / 'results').glob('group?-measurements.jsonl')):
        for line in p.open():
            r = json.loads(line)
            if r['method'] == 'ar':
                source_ar[r['request_id']] = r['output_token_ids']
    episodes = sorted(d for d in (SOKOBAN_SOURCE / 'episodes').iterdir() if d.is_dir())
    taken = 0
    for d in episodes[EVAL_TASKS:]:
        reqs, outs = {}, {}
        for line in (d / 'requests.jsonl').open():
            r = json.loads(line)
            r = r.get('request', r)
            reqs[r['turn_id']] = {k: v for k, v in r.items() if k != 'cache_namespace'}
            if r['request_id'] in source_ar:
                outs[r['turn_id']] = source_ar[r['request_id']]
        if not set(TURNS['sokoban']) <= set(reqs) or not set(TURNS['sokoban']) <= set(outs):
            continue
        for turn in TURNS['sokoban']:
            items.append(dict(benchmark='sokoban', task_id=d.name, turn=turn, request=reqs[turn], output=outs[turn]))
        taken += 1
        if taken == n_tasks:
            break
    return items


def analyze(out, run):
    import torch
    probe = Qwen3Probe(run['worker_config']) if run.get('model', 'qwen25') == 'qwen3vl' else Probe(json.loads(WORKER.read_text()))
    items = source_items(run['sources'], run['tasks'], run['skip']) if run.get('sources') else calibration_items(run['tasks'])
    directory(out / 'results' / 'pairs', '# pairs\n\nOne file per calibration request: FP16 target features at output positions with '
              'the full history and with past images removed, plus the output ids. Training data for a rectifier.')
    rows, offsets = [], defaultdict(list)
    for i, item in enumerate(items):
        if item['output'] is None:
            item['output'] = probe.generate(item['request'])
        full = probe.features(item['request'], item['output'])
        noimg = probe.features(strip_past_images(item['request']), item['output'])
        n = len(item['output'])
        d = (full['hidden'][0, -n:] - noimg['hidden'][0, -n:]).double()
        mean = d.mean(0).float().cpu()
        # Token-level feature pairs (FP16) for training a content-dependent rectifier later.
        torch.save(dict(full=full['hidden'][0, -n:].half().cpu(), no_past_images=noimg['hidden'][0, -n:].half().cpu(),
                        output=item['output'], benchmark=item['benchmark'], task_id=item['task_id'], turn=item['turn']),
                   out / 'results' / 'pairs' / f"{item['benchmark']}-{item['task_id']}-t{item['turn']:03d}.pt")
        images = sum(1 for m in item['request']['messages'] if m['role'] == 'user' and isinstance(m['content'], list)
                     for b in m['content'] if b.get('type') == 'image') - 1
        offsets[item['benchmark']].append((images, mean))
        rows.append(dict(benchmark=item['benchmark'], task_id=item['task_id'], turn=item['turn'], past_images=images,
                         output_tokens=n, offset_norm=float(mean.norm()),
                         feature_norm=float(full['hidden'][0, -n:].double().norm(dim=-1).mean()),
                         mean_share=float(d.mean(0).pow(2).sum() * n / d.pow(2).sum())))
        del full, noimg, d
        torch.cuda.empty_cache()
        write(out / 'results/live.json', dict(at=now(), done=i + 1, items=len(items)))
    fitted = {}
    for bench, pairs in offsets.items():
        stack = torch.stack([v for _, v in pairs])
        direction = stack.mean(0)
        unit = direction / direction.norm()
        # Projection of each offset on the shared direction, regressed on log(1 + past images) through the origin.
        proj = torch.tensor([float(v @ unit) for _, v in pairs])
        x = torch.log1p(torch.tensor([float(n) for n, _ in pairs]))
        slope = float((proj * x).sum() / (x * x).sum())
        cos = torch.nn.functional.cosine_similarity(stack, direction[None], dim=-1)
        fitted[bench] = dict(direction=unit, slope=slope, mean_vector=direction,
                             cosine_to_mean=dict(mean=float(cos.mean()), min=float(cos.min())),
                             projection_by_images=sorted((n, float(p)) for (n, _), p in zip(pairs, proj)))
    res = out / 'results'
    torch.save(dict(fitted={b: {k: v for k, v in f.items() if k != 'projection_by_images'} for b, f in fitted.items()},
                    per_request=[(r['benchmark'], r['task_id'], r['turn'], v) for r, v in
                                 zip(rows, [v for b in offsets for _, v in offsets[b]])]), res / 'offsets.pt')
    with (res / 'per-request.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    summary = {b: dict(requests=len(offsets[b]), slope_per_log1p_images=f['slope'], cosine_to_mean=f['cosine_to_mean'],
                       mean_vector_norm=float(f['mean_vector'].norm()), projection_by_images=f['projection_by_images'])
               for b, f in fitted.items()}
    write(res / 'calibration.json', summary, exclusive=True)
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
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, calibration=summary,
          offsets=str(out / 'results/offsets.pt')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, tasks, gpu_pair, model='qwen25', sources=None, skip=EVAL_TASKS, draft='aq-medai'):
    if draft != 'aq-medai' and model != 'qwen3vl':
        raise ValueError('--draft only applies to qwen3vl')
    topic = 'feature-offset-calibration' + ('-' + model if model != 'qwen25' else '') + ('-' + draft if draft != 'aq-medai' else '')
    out, run = archive(run_type, topic, 'profile')
    directory(out / 'results', '# results\n\n[calibration.json](calibration.json) summarizes the fitted offsets; '
              '[per-request.jsonl](per-request.jsonl) lists every calibration request; offsets.pt stores vectors; '
              '[pairs/](pairs/README.md) holds token-level feature pairs.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/analyze_feature_drift.py',
             ROOT / 'scripts/method/run_context_policy.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=f'Calibrate the visual-history feature offset ({tasks} held-out tasks per benchmark, turns spread '
               'over the trajectory): mean last-layer feature difference between full-history and past-images-removed '
               'requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale.',
               question='Is the offset direction shared within a benchmark, and how does its size grow with past images?',
               worker=str(WORKER), tasks=tasks, turns=TURNS, eval_tasks_reserved=EVAL_TASKS,
               model=model, sources=sources or None, skip=skip,
               budget=dict(gpu_count=2, model_calls=f'{2 * tasks * 10} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All calibration requests processed; per-benchmark direction and scale written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    python = 'envs/qwen-msd/bin/python'
    if model == 'qwen3vl':
        from scripts.method.run_method_screen import MNN, PYTHON, QWEN3VL, QWEN3VL_WORKER
        python = PYTHON[QWEN3VL]
        # EAGLE-3 features are taken after the drafter's own fc projection, so each drafter needs its own calibration.
        run.update(worker=None, worker_config=dict(QWEN3VL_WORKER, **(MNN if draft == 'mnn' else {}), backend=QWEN3VL, method='eagle3'),
                   draft=draft,
                   purpose=run['purpose'].replace('last-layer feature', 'EAGLE-3 drafter input feature (after the drafter fc)')
                   + f' Model: Qwen3-VL-8B, drafter {draft}.')
    if sources:
        run['input_hashes'] = {str(v): digest(Path(v)) for v in sources.values()}
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpu_pair)}', str(ROOT / python), '-B', '-u',
                    __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--tasks', type=int, default=12)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--model', choices=['qwen25', 'qwen3vl'], default='qwen25')
    parser.add_argument('--inputs', action='append', default=[], metavar='BENCH=PATH',
                        help='calibration data other than the Qwen2.5 BALROG/Sokoban trajectories: rollout manifest.json per '
                             'benchmark, or gui-odyssey=calibration.jsonl (required for qwen3vl)')
    parser.add_argument('--skip', type=int, default=EVAL_TASKS, help='eligible tasks reserved for screening/evaluation')
    parser.add_argument('--draft', choices=['aq-medai', 'mnn'], default='aq-medai',
                        help='qwen3vl only: EAGLE-3 head whose fc output is calibrated')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.tasks, args.gpus.split(','), args.model,
                                 dict(x.split('=', 1) for x in args.inputs), args.skip, args.draft))
    raise SystemExit(execute(args.run_dir))
