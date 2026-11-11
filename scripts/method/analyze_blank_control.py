"""Length-matched control: is the visual-history feature shift caused by image content or by context length?

prepare --run-type smoke|debug [--tasks N] [--gpus a,b]
execute --run-dir DIR

Removing past images (condition B) changes two things at once: the visual content disappears, and the
context becomes shorter, which also moves the positions of every later text token. Condition C keeps the
length and every position of the full-history request (A) but replaces each past image by a uniform gray
image of the same size, so the processor yields the same number of visual tokens. The current image is kept
in all conditions. For the same teacher-forced output we compare the target features the drafter reads:
  A - C   content part: same length and positions, only past image content differs
  C - B   length part: blank images present versus removed
and report their share of the total shift A - B, the drafter's teacher-forced top-1 agreement under A, B
and C, and how much of each part the trained rectifier (component C2) explains. Items are the late turns of
the screening tasks, which are disjoint from the rectifier's calibration tasks.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.analyze_feature_drift import Probe, WORKER
from scripts.method.calibrate_feature_offset import strip_past_images

INPUT_RUN = ROOT / 'outputs/experiments/debug/agent-sd-method/20261107-160835-context-policy-screen-8bbda4'
RECTIFIER = ROOT / 'outputs/experiments/debug/agent-sd-method/20261107-194822-rectifier-rank64-852333/results/rectifier.pt'
GRAY = (128, 128, 128)


def blank_past_images(request, blank_dir):
    """Replace every past image by a uniform gray image of identical size; keep the current image."""
    from PIL import Image
    req = deepcopy(request)
    users = [i for i, m in enumerate(req['messages']) if m['role'] == 'user']
    for i in users[:-1]:
        content = req['messages'][i]['content']
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get('type') == 'image':
                size = Image.open(block['path']).size
                path = blank_dir / f'gray-{size[0]}x{size[1]}.png'
                if not path.exists():
                    Image.new('RGB', size, GRAY).save(path)
                block['path'] = str(path)
    req['request_id'] += '/past_images_blank'
    return req


def past_image_count(request):
    images = sum(1 for m in request['messages'] if m['role'] == 'user' and isinstance(m['content'], list)
                 for b in m['content'] if b.get('type') == 'image')
    return max(0, images - 1)


def load_items(n_tasks):
    tasks = json.loads((INPUT_RUN / 'tasks.json').read_text())
    keep = set()
    for bench in ('balrog', 'sokoban'):
        keep |= set([t['key'] for t in tasks if t['benchmark'] == bench][:n_tasks])
    items = []
    for line in (INPUT_RUN / 'inputs.jsonl').open():
        rec = json.loads(line)
        if rec['key'] in keep:
            items.append(dict(key=rec['key'], turn=rec['turn'], benchmark=rec['key'].split('/')[0],
                              request=rec['item']['conditions']['full_history'], output=rec['item']['source_output']['token_ids']))
    return items


def rectifier_net():
    import torch
    from scripts.method.train_rectifier import Rectifier
    saved = torch.load(RECTIFIER, map_location='cpu')
    net = Rectifier.build(saved['hidden'], saved['rank'])
    net.load_state_dict(saved['state'])
    return net.eval(), saved['benchmarks']


def explained(target, pred):
    return 1 - float((target - pred).pow(2).sum() / target.pow(2).sum())


def analyze(out, run):
    import torch
    probe = Probe(json.loads(WORKER.read_text()))
    net, benchmarks = rectifier_net()
    net = net.to(probe.backend.device)
    blank_dir = directory(out / 'results' / 'blank-images', '# blank-images\n\nUniform gray PNGs (RGB 128,128,128), one per past-image size, '
                          'used to replace past images in condition C. No subdirectories.')
    items = load_items(run['tasks'])
    rows = []
    sums = defaultdict(float)
    for i, item in enumerate(items):
        n = len(item['output'])
        feats = {'A': probe.features(item['request'], item['output']),
                 'B': probe.features(strip_past_images(item['request']), item['output']),
                 'C': probe.features(blank_past_images(item['request'], blank_dir), item['output'])}
        if feats['A']['ids'].shape != feats['C']['ids'].shape:
            raise ValueError('Blank-image request changed the drafter sequence length')
        h = {k: f['hidden'][0, -n:].double() for k, f in feats.items()}
        total, content, length = h['A'] - h['B'], h['A'] - h['C'], h['C'] - h['B']
        images = past_image_count(item['request'])
        with torch.no_grad():
            index = torch.full((n,), benchmarks.index(item['benchmark']), dtype=torch.long, device=h['A'].device)
            pred = net(feats['A']['hidden'][0, -n:].float(), torch.full((n,), float(images), device=h['A'].device), index).double()
        row = dict(key=item['key'], turn=item['turn'], benchmark=item['benchmark'], past_images=images, output_tokens=n,
                   energy_total=float(total.pow(2).sum()), energy_content=float(content.pow(2).sum()), energy_length=float(length.pow(2).sum()),
                   cosine_content_total=float(torch.nn.functional.cosine_similarity(content.flatten(), total.flatten(), dim=0)),
                   rectifier_explained_total=explained(total, pred), rectifier_explained_content=explained(content, pred))
        for k in ('A', 'B', 'C'):
            hit, count = probe.top1(feats[k])
            row[f'top1_{k}'] = hit / count
            sums[(item['benchmark'], f'hit_{k}')] += hit
        sums[(item['benchmark'], 'tokens')] += count
        for f in ('energy_total', 'energy_content', 'energy_length'):
            sums[(item['benchmark'], f)] += row[f]
        for f in ('rectifier_explained_total', 'rectifier_explained_content'):
            sums[(item['benchmark'], f)] += row[f] * row['energy_total' if f.endswith('total') else 'energy_content']
        rows.append(row)
        del feats, h, total, content, length
        torch.cuda.empty_cache()
        write(out / 'results' / 'live.json', dict(at=now(), done=i + 1, items=len(items)))
    summary = {}
    for bench in sorted({r['benchmark'] for r in rows}):
        g = lambda f: sums[(bench, f)]
        summary[bench] = dict(items=sum(r['benchmark'] == bench for r in rows),
                              content_share_of_total_energy=g('energy_content') / g('energy_total'),
                              length_share_of_total_energy=g('energy_length') / g('energy_total'),
                              drafter_top1=dict(full_A=g('hit_A') / g('tokens'), no_past_images_B=g('hit_B') / g('tokens'),
                                                blank_past_images_C=g('hit_C') / g('tokens')),
                              rectifier_explained=dict(total=g('rectifier_explained_total') / g('energy_total'),
                                                       content=g('rectifier_explained_content') / g('energy_content')),
                              scored_tokens=int(g('tokens')))
    with (out / 'results' / 'per-item.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    write(out / 'results' / 'control.json', summary, exclusive=True)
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
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, control=summary,
          raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, tasks, gpus):
    out, run = archive(run_type, 'blank-image-control', 'profile')
    directory(out / 'results', '# results\n\n[control.json](control.json) summarizes the content / length decomposition per benchmark; '
              '[per-item.jsonl](per-item.jsonl) lists every request; [blank-images/](blank-images/README.md) holds the gray images.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/analyze_feature_drift.py',
             ROOT / 'scripts/method/calibrate_feature_offset.py', ROOT / 'scripts/method/train_rectifier.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=f'Length-matched control ({tasks} BALROG + {tasks} Sokoban screening tasks, late turns): split the '
               'visual-history feature shift into a content part (past images replaced by same-size gray images, length and '
               'positions unchanged) and a length part (gray images versus removed), with drafter top-1 under each condition '
               'and the share of each part the rectifier explains. No decoding.',
               question='Is the shift that the rectifier removes caused by past image content rather than by context length?',
               inputs=str(INPUT_RUN), rectifier=str(RECTIFIER), tasks=tasks, gray_rgb=GRAY,
               budget=dict(gpu_count=2, model_calls=f'{3 * 8 * tasks} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All items processed in all three conditions; decomposition and agreement written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(RECTIFIER): digest(RECTIFIER)})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__,
                    'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug'], default='debug')
    parser.add_argument('--tasks', type=int, default=8)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.tasks, args.gpus.split(',')) if args.action == 'prepare' else execute(args.run_dir))
