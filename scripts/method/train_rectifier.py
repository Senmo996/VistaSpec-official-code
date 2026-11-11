"""Train a content-dependent visual-history rectifier for the drafter's input features (component C2).

prepare --run-type debug|formal --calibration RUN_DIR [--calibration RUN_DIR ...] [--rank R] [--gpu G]
execute --run-dir DIR

The constant offset (C1) removes the shared part of the shift that past images cause in the target's
last-layer features; the rest depends on content. The rectifier predicts that shift from the full-history
feature itself and the number of past images:
    delta_hat(h, n) = B A norm(h) + log(1 + n) * c + d,     h_rectified = h - delta_hat
with A (rank x hidden), B (hidden x rank). It is trained by regression on token-level feature pairs
(full history versus past images removed) from the calibration run, split by task into train/validation.
Validation reports the share of shift energy explained, against the constant-offset baseline fitted on
the same training tasks. Output: results/rectifier.pt (weights, normalization, split) and metrics.

prepare --run-type ... --base RECTIFIER.pt --calibration RUN_DIR   (adapt) add benchmarks to a trained rectifier:
the shared low-rank map B A norm(h) stays fixed and only the new benchmark's c and d are fitted, by least squares on
its calibration pairs (training tasks; validation tasks report explained energy against the constant offset). The
existing benchmarks keep their parameters exactly, so earlier measurements with the base rectifier stay valid.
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


def tensors(pairs, images, benchmarks):
    import torch
    h = torch.cat([p['full'].float() for p in pairs])
    d = torch.cat([(p['full'].float() - p['no_past_images'].float()) for p in pairs])
    n = torch.cat([torch.full((p['full'].shape[0],), float(images[(p['benchmark'], p['task_id'], p['turn'])])) for p in pairs])
    b = torch.cat([torch.full((p['full'].shape[0],), benchmarks.index(p['benchmark']), dtype=torch.long) for p in pairs])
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
    calibrations = [Path(c) for c in (run['calibration'] if isinstance(run['calibration'], list) else [run['calibration']])]
    pairs = [p for c in calibrations for p in load_pairs(c)]
    images = {(r['benchmark'], r['task_id'], r['turn']): r['past_images']
              for c in calibrations for r in map(json.loads, (c / 'results' / 'per-request.jsonl').open())}
    calibration = calibrations[0] if len(calibrations) == 1 else [str(c) for c in calibrations]
    tasks = sorted({(p['benchmark'], p['task_id']) for p in pairs})
    # Sorted benchmark names give one index each; for {balrog, sokoban} this equals the original fixed order.
    benchmarks = sorted({p['benchmark'] for p in pairs})
    rng = random.Random(run['seed'])
    val_tasks = set()
    for bench in benchmarks:
        own = [t for t in tasks if t[0] == bench]
        # every benchmark keeps training tasks (its bias is their mean shift); a single task goes to training
        val_tasks |= set(rng.sample(own, max(1, len(own) // 4) if len(own) > 1 else 0))
    train_pairs = [p for p in pairs if (p['benchmark'], p['task_id']) not in val_tasks]
    val_pairs = [p for p in pairs if (p['benchmark'], p['task_id']) in val_tasks]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    h, d, n, b = (x.to(device) for x in tensors(train_pairs, images, benchmarks))
    # With one task per benchmark (smoke) there is no validation split: keep the last step, report no validation metrics.
    has_val = bool(val_pairs)
    vh, vd, vn, vb = (x.to(device) for x in tensors(val_pairs if has_val else train_pairs, images, benchmarks))
    # Constant-offset baseline: per-benchmark mean shift of the training tasks (what C1 subtracts).
    const = torch.stack([d[b == k].mean(0) for k in range(len(benchmarks))])
    net = Rectifier.build(h.shape[1], run['rank'], len(benchmarks)).to(device)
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
                val = explained(vd, net(vh, vn, vb)) if has_val else float(step)
            if val != val or loss.item() != loss.item():
                raise FloatingPointError(f'NaN at step {step}')
            history.append(dict(step=step, train_loss=loss.item(), val_explained=val if has_val else None))
            if val > best[0]:
                best = (val, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    with torch.no_grad():
        metrics = dict(train_tokens=int(h.shape[0]), val_tokens=int(vh.shape[0]) if has_val else 0,
                       val_tasks=sorted(f'{a}/{t}' for a, t in val_tasks),
                       val_explained_rectifier=explained(vd, net(vh, vn, vb)) if has_val else None,
                       val_explained_constant=explained(vd, const[vb]) if has_val else None,
                       train_explained_rectifier=explained(d, net(h, n, b)), train_explained_constant=explained(d, const[b]))
        for k, name in enumerate(benchmarks):
            m = vb == k
            if has_val and m.any():
                metrics[f'val_explained_rectifier_{name}'] = explained(vd[m], net(vh[m], vn[m], vb[m]))
                metrics[f'val_explained_constant_{name}'] = explained(vd[m], const[k][None])
    torch.save(dict(state=best[1], rank=run['rank'], hidden=int(h.shape[1]), benchmarks=benchmarks,
                    val_tasks=metrics['val_tasks'], calibration=calibration if isinstance(calibration, list) else str(calibration)), out / 'results' / 'rectifier.pt')
    write(out / 'results' / 'history.json', history, exclusive=True)
    write(out / 'results' / 'metrics.json', metrics, exclusive=True)
    return metrics


def adapt(out, run):
    """Fit c and d of new benchmarks with the base rectifier's shared map fixed (closed-form least squares)."""
    import torch
    base = torch.load(run['base'], map_location='cpu')
    calibrations = [Path(c) for c in run['calibration']]
    pairs = [p for c in calibrations for p in load_pairs(c)]
    images = {(r['benchmark'], r['task_id'], r['turn']): r['past_images']
              for c in calibrations for r in map(json.loads, (c / 'results' / 'per-request.jsonl').open())}
    new = sorted({p['benchmark'] for p in pairs} - set(base['benchmarks']))
    if not new or {p['benchmark'] for p in pairs} - set(new):
        raise ValueError('Adaptation pairs must come only from benchmarks the base rectifier lacks')
    benchmarks = list(base['benchmarks']) + new  # base indices unchanged
    net = Rectifier.build(base['hidden'], base['rank'], len(base['benchmarks']))
    net.load_state_dict(base['state'])
    rng = random.Random(run['seed'])
    tasks = sorted({(p['benchmark'], p['task_id']) for p in pairs})
    val_tasks = set()
    for bench in new:
        own = [t for t in tasks if t[0] == bench]
        val_tasks |= set(rng.sample(own, max(1, len(own) // 4) if len(own) > 1 else 0))
    scale, bias, metrics = [], [], dict(base=str(run['base']), new_benchmarks=new, val_tasks=sorted(f'{a}/{t}' for a, t in val_tasks))
    with torch.no_grad():
        for bench in new:
            def stack(sel):
                h, d, n, _ = tensors(sel, images, benchmarks)
                return d - net.up(net.down(net.norm(h))), d, torch.log1p(n)
            train_pairs = [p for p in pairs if p['benchmark'] == bench and (bench, p['task_id']) not in val_tasks]
            val_pairs = [p for p in pairs if p['benchmark'] == bench and (bench, p['task_id']) in val_tasks]
            r, d, x = stack(train_pairs)
            X = torch.stack([x, torch.ones_like(x)], 1).double()
            coef = torch.linalg.solve(X.T @ X, X.T @ r.double()).float()  # 2 x hidden: scale c, bias d
            scale.append(coef[0]); bias.append(coef[1])
            const = d.mean(0)
            metrics[f'train_tokens_{bench}'] = int(d.shape[0])
            metrics[f'train_explained_rectifier_{bench}'] = explained(d, (d - r) + h_x_pred(x, coef))
            metrics[f'train_explained_constant_{bench}'] = explained(d, const[None])
            if val_pairs:
                vr, vd, vx = stack(val_pairs)
                metrics[f'val_tokens_{bench}'] = int(vd.shape[0])
                metrics[f'val_explained_rectifier_{bench}'] = explained(vd, (vd - vr) + h_x_pred(vx, coef))
                metrics[f'val_explained_shared_only_{bench}'] = explained(vd, vd - vr)
                metrics[f'val_explained_constant_{bench}'] = explained(vd, const[None])
    state = dict(base['state'])
    state['scale'] = torch.cat([base['state']['scale'], torch.stack(scale)])
    state['bias'] = torch.cat([base['state']['bias'], torch.stack(bias)])
    torch.save(dict(state=state, rank=base['rank'], hidden=base['hidden'], benchmarks=benchmarks, val_tasks=base['val_tasks'] + metrics['val_tasks'],
                    calibration=base['calibration'], adapted_from=str(run['base']), adaptation_calibration=[str(c) for c in calibrations]),
               out / 'results' / 'rectifier.pt')
    check = torch.load(out / 'results' / 'rectifier.pt', map_location='cpu')['state']
    n_base = len(base['benchmarks'])
    metrics['base_parameters_identical'] = all(torch.equal(check[k], base['state'][k]) for k in base['state'] if k not in ('scale', 'bias')) \
        and torch.equal(check['scale'][:n_base], base['state']['scale']) and torch.equal(check['bias'][:n_base], base['state']['bias'])
    if not metrics['base_parameters_identical']:
        raise ValueError('Base rectifier parameters changed')
    write(out / 'results' / 'metrics.json', metrics, exclusive=True)
    return metrics


def h_x_pred(x, coef):
    return x[:, None] * coef[0] + coef[1]


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, metrics = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        metrics = adapt(out, run) if run.get('base') else train(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, metrics=metrics,
          rectifier=str(out / 'results/rectifier.pt')))
    print(json.dumps(metrics, indent=1))
    return code


def prepare(run_type, calibration, rank, gpu, steps=3000):
    out, run = archive(run_type, f'rectifier-rank{rank}' + ('' if steps == 3000 else f'-steps{steps}'), 'train')
    directory(out / 'results', '# results\n\n[metrics.json](metrics.json) reports explained shift energy on held-out tasks; '
              '[history.json](history.json) the training curve; rectifier.pt the selected weights. No subdirectories.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py']
    run.update(purpose=f'Train a rank-{rank} visual-history rectifier on calibration feature pairs (full history versus past images '
               'removed), split by task; compare explained shift energy with the constant-offset baseline.',
               question='How much of the content-dependent feature shift can a small rectifier predict on held-out tasks?',
               calibration=[str(c) for c in calibration] if len(calibration) > 1 else str(calibration[0]), rank=rank, seed=20261107, lr=1e-3, weight_decay=1e-4, steps=steps, batch=512,
               budget=dict(gpu_count=1, model_calls=0, wall_clock_limit=None, retries=0),
               acceptance='Training finished; held-out metrics and selected weights written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={gpu}', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__,
                    'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


def prepare_adapt(run_type, base, calibration, gpu):
    out, run = archive(run_type, 'rectifier-adapt', 'train')
    directory(out / 'results', '# results\n\n[metrics.json](metrics.json) reports explained shift energy of the adapted benchmark terms; '
              'rectifier.pt is the base rectifier with the new benchmarks appended. No subdirectories.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py']
    run.update(purpose='Adapt the formal rectifier to new benchmarks: shared low-rank map fixed, per-benchmark log-image scale and bias '
               'fitted by least squares on calibration pairs; base benchmarks unchanged.',
               question='How much of the feature shift on a new environment does the fixed shared map plus two fitted vectors explain?',
               base=str(base), calibration=[str(c) for c in calibration], seed=20261107,
               budget=dict(gpu_count=0, model_calls=0, wall_clock_limit=None, retries=0),
               acceptance='Adapted rectifier written; base parameters identical; held-out metrics reported.',
               input_hashes={str(base): digest(base)},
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
    parser.add_argument('--calibration', type=Path, action='append', help='calibration run directory; repeat to merge runs')
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--base', type=Path, help='adapt this trained rectifier to the benchmarks of --calibration')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare' and args.base:
        raise SystemExit(prepare_adapt(args.run_type, args.base, args.calibration, args.gpu))
    if args.action == 'prepare':
        raise SystemExit(prepare(args.run_type, args.calibration, args.rank, args.gpu, args.steps))
    raise SystemExit(execute(args.run_dir))
