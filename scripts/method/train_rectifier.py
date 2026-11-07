"""Train a content-dependent visual-history rectifier for the drafter's input features (component C2).

prepare --run-type debug|formal --calibration RUN_DIR [--rank R] [--gpu G]
execute --run-dir DIR

The constant offset (C1) removes the shared part of the shift that past images cause in the target's
last-layer features; the rest depends on content. The rectifier predicts that shift from the full-history
feature itself and the number of past images:
    delta_hat(h, n) = B A norm(h) + log(1 + n) * c + d,     h_rectified = h - delta_hat
with A (rank x hidden), B (hidden x rank). It is trained by regression on token-level feature pairs
(full history versus past images removed) from the calibration run, split by task into train/validation.
Validation reports the share of shift energy explained, against the constant-offset baseline fitted on
the same training tasks. Output: results/rectifier.pt (weights, normalization, split) and metrics.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal


def load_pairs(calibration):
    import torch
    pairs = []
    for path in sorted((calibration / 'results' / 'pairs').glob('*.pt')):
        p = torch.load(path, map_location='cpu')
        pairs.append(p)
    return pairs


def past_images(pair, per_request):
    return per_request[(pair['benchmark'], pair['task_id'], pair['turn'])]


def tensors(pairs, images):
    import torch
    h = torch.cat([p['full'].float() for p in pairs])
    d = torch.cat([(p['full'].float() - p['no_past_images'].float()) for p in pairs])
    n = torch.cat([torch.full((p['full'].shape[0],), float(images[(p['benchmark'], p['task_id'], p['turn'])])) for p in pairs])
    b = torch.cat([torch.full((p['full'].shape[0],), 0 if p['benchmark'] == 'balrog' else 1, dtype=torch.long) for p in pairs])
    return h, d, n, b


class Rectifier:
    @staticmethod
    def build(hidden, rank, benchmarks=2):
        import torch
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(hidden, elementwise_affine=False)
                self.down = torch.nn.Linear(hidden, rank, bias=False)
                self.up = torch.nn.Linear(rank, hidden, bias=False)
                self.scale = torch.nn.Parameter(torch.zeros(benchmarks, hidden))
                self.bias = torch.nn.Parameter(torch.zeros(benchmarks, hidden))
                torch.nn.init.zeros_(self.up.weight)
            def forward(self, h, n, b):
                return self.up(self.down(self.norm(h))) + torch.log1p(n)[:, None] * self.scale[b] + self.bias[b]
        return Net()


def explained(d, pred):
    return float(1 - (d - pred).pow(2).sum() / d.pow(2).sum())


def train(out, run):
    import torch
    torch.manual_seed(run['seed'])
    calibration = Path(run['calibration'])
    pairs = load_pairs(calibration)
    images = {(r['benchmark'], r['task_id'], r['turn']): r['past_images']
              for r in map(json.loads, (calibration / 'results' / 'per-request.jsonl').open())}
    tasks = sorted({(p['benchmark'], p['task_id']) for p in pairs})
    rng = random.Random(run['seed'])
    val_tasks = set()
    for bench in ('balrog', 'sokoban'):
        own = [t for t in tasks if t[0] == bench]
        val_tasks |= set(rng.sample(own, max(1, len(own) // 4)))
    train_pairs = [p for p in pairs if (p['benchmark'], p['task_id']) not in val_tasks]
    val_pairs = [p for p in pairs if (p['benchmark'], p['task_id']) in val_tasks]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    h, d, n, b = (x.to(device) for x in tensors(train_pairs, images))
    vh, vd, vn, vb = (x.to(device) for x in tensors(val_pairs, images))
    # Constant-offset baseline: per-benchmark mean shift of the training tasks (what C1 subtracts).
    const = torch.stack([d[b == k].mean(0) for k in (0, 1)])
    net = Rectifier.build(h.shape[1], run['rank']).to(device)
    with torch.no_grad():
        net.bias.copy_(const)
    opt = torch.optim.AdamW(net.parameters(), lr=run['lr'], weight_decay=run['weight_decay'])
    scale = d.pow(2).mean().sqrt()
    history = []
    best = (-1e9, None)
    for step in range(run['steps']):
        idx = torch.randint(0, h.shape[0], (run['batch'],), device=device)
        loss = ((net(h[idx], n[idx], b[idx]) - d[idx]) / scale).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == run['steps'] - 1:
            with torch.no_grad():
                val = explained(vd, net(vh, vn, vb))
            history.append(dict(step=step, train_loss=float(loss), val_explained=val))
            if val > best[0]:
                best = (val, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    with torch.no_grad():
        metrics = dict(train_tokens=int(h.shape[0]), val_tokens=int(vh.shape[0]),
                       val_tasks=sorted(f'{a}/{t}' for a, t in val_tasks),
                       val_explained_rectifier=explained(vd, net(vh, vn, vb)),
                       val_explained_constant=explained(vd, const[vb]),
                       train_explained_rectifier=explained(d, net(h, n, b)), train_explained_constant=explained(d, const[b]))
        for k, name in ((0, 'balrog'), (1, 'sokoban')):
            m = vb == k
            if m.any():
                metrics[f'val_explained_rectifier_{name}'] = explained(vd[m], net(vh[m], vn[m], vb[m]))
                metrics[f'val_explained_constant_{name}'] = explained(vd[m], const[k][None])
    torch.save(dict(state=best[1], rank=run['rank'], hidden=int(h.shape[1]), benchmarks=['balrog', 'sokoban'],
                    val_tasks=metrics['val_tasks'], calibration=str(calibration)), out / 'results' / 'rectifier.pt')
    write(out / 'results' / 'history.json', history, exclusive=True)
    write(out / 'results' / 'metrics.json', metrics, exclusive=True)
    return metrics


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, metrics = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        metrics = train(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, metrics=metrics,
          rectifier=str(out / 'results/rectifier.pt')))
    print(json.dumps(metrics, indent=1))
    return code


def prepare(run_type, calibration, rank, gpu):
    out, run = archive(run_type, f'rectifier-rank{rank}', 'train')
    directory(out / 'results', '# results\n\n[metrics.json](metrics.json) reports explained shift energy on held-out tasks; '
              '[history.json](history.json) the training curve; rectifier.pt the selected weights. No subdirectories.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py']
    run.update(purpose=f'Train a rank-{rank} visual-history rectifier on calibration feature pairs (full history versus past images '
               'removed), split by task; compare explained shift energy with the constant-offset baseline.',
               question='How much of the content-dependent feature shift can a small rectifier predict on held-out tasks?',
               calibration=str(calibration), rank=rank, seed=20261107, lr=1e-3, weight_decay=1e-4, steps=3000, batch=512,
               budget=dict(gpu_count=1, model_calls=0, wall_clock_limit=None, retries=0),
               acceptance='Training finished; held-out metrics and selected weights written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={gpu}', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__,
                    'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.calibration, args.rank, args.gpu))
    raise SystemExit(execute(args.run_dir))
