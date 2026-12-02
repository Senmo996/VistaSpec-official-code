#!/usr/bin/env python3
"""C3 evidentiary closure orchestrator for Qwen2.5-VL-7B + HiViS (Exps 1, 2, 3).

Subcommands:
  prepare-lobo     --run-type smoke|formal --exclude-bench BENCH|all [--gpus 0,1,2,3]
  execute-lobo     --run-dir DIR
  prepare-ablation --run-type smoke|formal --lobo balrog=PT ... [--max-pairs 3]
  execute-ablation --run-dir DIR
  prepare-static   --run-type smoke|formal [--max-pairs 3]
  execute-static   --run-dir DIR

Preserves all existing backend/runner files untouched so archived formal measurements remain reusable.
Strictly restricts GPU selection to physical indices 0..5.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method.runs import archive, launch, seal

BENCHES = ('balrog', 'sokoban', 'crafter', 'osworld')
ALLOWED_GPUS = (0, 1, 2, 3, 4, 5)
CANDIDATE_PAIRS = ((0, 1), (2, 3), (4, 5))
PYTHON = ROOT / 'envs/qwen-msd/bin/python'
MAX_RESTARTS = 4

DATA_7708D9 = ROOT / 'outputs/data/rectifier-train/qwen25-recent2/20261111-175902-rectifier-data-qwen25-7708d9'
MSE_68F179 = ROOT / 'outputs/experiments/formal/agent-sd-method/20261111-030608-rectifier-adapt-68f179/results/rectifier.pt'
DEPTH1_415752 = ROOT / 'outputs/experiments/formal/agent-sd-method/20261111-201513-visual-rectifier-qwen25-415752/results/visual-rectifier.pt'
DEPTH6_070F36 = ROOT / 'outputs/experiments/formal/agent-sd-method/20261112-132538-visual-rectifier-qwen25-chain6-070f36/results/visual-rectifier.pt'

ABLATION_SOURCES = (
    ROOT / 'outputs/experiments/formal/agent-sd-method/20261112-150359-method-screen-main-return-c0bd36',
    ROOT / 'outputs/experiments/formal/agent-sd-method/20261112-221346-method-screen-main-return-676b01',
    ROOT / 'outputs/experiments/formal/agent-sd-method/20261112-150718-method-screen-main-return-c4c483',
)
SQA_REF = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047'
AI2D_REF = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6'


EXP5_GPU1_LOCK = ROOT / 'outputs/logs/profile/formal/gpu1_exp5.lock'


def query_gpu_pool():
    """Return {index: {'uuid': str, 'memory': int}} for physical GPUs 0..5."""
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'],
        text=True,
    )
    table = {}
    for line in out.strip().splitlines():
        idx_s, uuid_s, mem_s = [x.strip() for x in line.split(',')]
        idx = int(idx_s)
        if idx in ALLOWED_GPUS:
            table[idx] = {'uuid': uuid_s, 'memory': int(mem_s)}
    if EXP5_GPU1_LOCK.exists() and 1 in table:
        table[1]['memory'] = max(table[1]['memory'], 46000)
    return table


def free_gpu_pairs(max_pairs=3):
    table = query_gpu_pool()
    pairs = []
    for a, b in CANDIDATE_PAIRS:
        if a in table and b in table and table[a]['memory'] < 500 and table[b]['memory'] < 500:
            pairs.append({'indices': [a, b], 'uuids': [table[a]['uuid'], table[b]['uuid']]})
    return pairs[:max_pairs]


def filter_lobo_items(items, exclude_bench, run_type='formal'):
    """Split calibration items into seen-benchmark train/val and zero-shot heldout_val."""
    if exclude_bench not in BENCHES:
        raise ValueError(f'Unsupported exclude_bench: {exclude_bench}')
    seen_train = [it for it in items if it['benchmark'] != exclude_bench and it['split'] == 'train']
    seen_val = [it for it in items if it['benchmark'] != exclude_bench and it['split'] == 'val']
    heldout_val = [it for it in items if it['benchmark'] == exclude_bench and it['split'] == 'val']
    if not seen_train or not seen_val or not heldout_val:
        raise ValueError(f'Incomplete LOBO split for exclude_bench={exclude_bench}')
    if run_type == 'smoke':
        picked_train, picked_val = [], []
        for b in BENCHES:
            if b == exclude_bench:
                continue
            picked_train.append(next(it for it in seen_train if it['benchmark'] == b))
            picked_val.append(next(it for it in seen_val if it['benchmark'] == b))
        seen_train, seen_val, heldout_val = picked_train, picked_val, heldout_val[:1]
    assert all(it['benchmark'] != exclude_bench for it in seen_train + seen_val)
    seen_tasks = {f"{it['benchmark']}/{it['task_id']}" for it in seen_train + seen_val}
    held_tasks = {f"{it['benchmark']}/{it['task_id']}" for it in heldout_val}
    if seen_tasks & held_tasks:
        raise ValueError(f'Task overlap in LOBO split: {seen_tasks & held_tasks}')
    return seen_train, seen_val, heldout_val


def code_version_meta():
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT)
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard'], cwd=ROOT, text=True).split()
    return dict(commit=head, dirty=bool(diff or untracked), diff_sha256=hashlib.sha256(diff).hexdigest(), untracked=untracked)


# ---------------------------------------------------------------------------
# Exp 1 (Train): 4-Fold Leave-One-Benchmark-Out Multi-Depth C3 Training
# ---------------------------------------------------------------------------

def prepare_lobo(run_type, exclude_bench, data, earlier_c3, epochs, depth, rank, seed, lr, batch, gpus):
    if exclude_bench == 'all':
        gpu_list = [g.strip() for g in gpus.split(',') if g.strip()]
        if len(gpu_list) < len(BENCHES):
            raise ValueError(f'--exclude-bench all needs {len(BENCHES)} GPUs in --gpus, got {gpu_list}')
        launched = []
        for fold_bench, g in zip(BENCHES, gpu_list):
            if int(g) not in ALLOWED_GPUS:
                raise ValueError(f'GPU {g} outside allowed pool {ALLOWED_GPUS}')
            info = prepare_single_lobo(run_type, fold_bench, data, earlier_c3, epochs, depth, rank, seed, lr, batch, [g])
            launched.append(info)
        print(json.dumps({'folds': launched}, indent=1))
        return 0
    gpu_list = [g.strip() for g in gpus.split(',') if g.strip()]
    if len(gpu_list) != 1 or int(gpu_list[0]) not in ALLOWED_GPUS:
        raise ValueError(f'Single LOBO fold expects 1 GPU in {ALLOWED_GPUS}, got {gpu_list}')
    info = prepare_single_lobo(run_type, exclude_bench, data, earlier_c3, epochs, depth, rank, seed, lr, batch, gpu_list)
    print(json.dumps(info, indent=1))
    return 0


def prepare_single_lobo(run_type, exclude_bench, data, earlier_c3, epochs, depth, rank, seed, lr, batch, gpus):
    actual_epochs = 1 if run_type == 'smoke' else epochs
    out, run = archive(run_type, f'visual-rectifier-qwen25-lobo-no-{exclude_bench}', 'train')
    directory(
        out / 'results',
        '# results\n\n[validation.json](validation.json): seen-benchmark validation and zero-shot held-out benchmark '
        'metrics; [history.json](history.json): per-epoch training history; [visual-rectifier.pt](visual-rectifier.pt): '
        'checkpoint trained strictly excluding the held-out benchmark.',
    )
    paths = [
        Path(__file__),
        ROOT / 'scripts/method/train_visual_rectifier.py',
        ROOT / 'scripts/method/analyze_rectifier_headroom.py',
        ROOT / 'scripts/method/rectifier_drafters.py',
        ROOT / 'scripts/method/runs.py',
        ROOT / 'sdbench/backends/agent_return.py',
    ]
    index = data / 'index.jsonl'
    run.update(
        purpose=f'LOBO zero-shot C3 multi-depth (1..{depth}) training on Qwen2.5-VL + HiViS excluding {exclude_bench} '
                f'from both training and epoch selection.',
        question=f'Does the multi-depth visually gated rectifier generalize zero-shot to {exclude_bench} when trained '
                 f'only on the other three agent benchmarks?',
        drafter='hivis',
        model='qwen25',
        positions='compact',
        exclude_benchmark=exclude_bench,
        data=str(data),
        earlier_c3=str(earlier_c3),
        epochs=actual_epochs,
        depth=depth,
        rank=rank,
        seed=seed,
        lr=lr,
        batch=batch,
        gpus=gpus,
        code_version=code_version_meta(),
        budget=dict(gpu_count=len(gpus), epochs=actual_epochs, variants=1, wall_clock_limit=None, retries=0),
        acceptance=f'Zero {exclude_bench} items in train/val; visual-rectifier.pt and validation.json saved.',
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        input_hashes={str(index): digest(index), str(earlier_c3): digest(earlier_c3)},
    )
    seal(
        out,
        run,
        [
            'env',
            f'CUDA_VISIBLE_DEVICES={",".join(gpus)}',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
            str(PYTHON),
            '-B',
            '-u',
            str(Path(__file__)),
            'execute-lobo',
            '--run-dir',
            str(out),
        ],
    )
    launch(out, run)
    return dict(exclude_benchmark=exclude_bench, run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])


def execute_lobo(out):
    import torch
    from sdbench.backends.agent_return import SIGNAL_GROUPS
    from scripts.method.train_visual_rectifier import (
        Q25,
        VisualRectifier,
        chain_eval,
        evaluate,
        flat,
        hivis_chain,
        hivis_logits,
        load as load_rect_items,
        train_variant,
    )

    run = json.loads((out / 'run.json').read_text())
    code, error, summary = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        exclude_bench = run['exclude_benchmark']
        data_dir = Path(run['data'])
        index_rows = [json.loads(l) for l in (data_dir / 'index.jsonl').open()]
        tr_meta, va_meta, ho_meta = filter_lobo_items(index_rows, exclude_bench, run['run_type'])

        def hydrate(rows):
            out_items = []
            for row in rows:
                t = torch.load(data_dir / row['file'], map_location='cpu')
                s = torch.cat([t['signals'][g] for g in SIGNAL_GROUPS]).double()
                out_items.append(dict(row, **{k: v for k, v in t.items() if k != 'signals'}, s=torch.log(s + 1e-4).float()))
            return out_items

        train, val, heldout_val = hydrate(tr_meta), hydrate(va_meta), hydrate(ho_meta)
        probe = Q25(True)
        b, device = probe.backend, probe.backend.device
        for p in list(b.draft.parameters()) + list(b.head.parameters()):
            p.requires_grad_(False)
        b.draft.reset_kv()
        b.draft.reset()
        one = hivis_logits(b, device)
        chain = hivis_chain(b, device, run['depth'])
        chained = flat(chain)
        earlier = torch.load(run['earlier_c3'], map_location='cpu')

        def make_corrector(saved_state, rnk):
            net = VisualRectifier.build(earlier['hidden'], earlier['signals'], rnk, True)
            net.load_state_dict(saved_state)
            net = net.to(device).eval()

            def correct(it, h):
                gen = it['gen'].to(device)
                h = h.clone()
                h[gen] = h[gen] - net(h[gen], it['s'].to(device)[None])
                return h

            return correct

        best, history = train_variant(
            chained, train, val, device, run['rank'], run['epochs'], True, run['seed'], run['lr'], run['batch']
        )
        correct = make_corrector(best['state'], run['rank'])
        seen_metrics = dict(
            uncorrected_depth1=evaluate(one, val, device),
            uncorrected_chain=evaluate(chained, val, device),
            uncorrected_depths=chain_eval(chain, val, device),
            lobo_visual_depth1=dict(best_epoch=best['epoch'], **evaluate(one, val, device, correct)),
            lobo_visual_chain=dict(best_epoch=best['epoch'], **best['val']),
            lobo_visual_depths=dict(best_epoch=best['epoch'], **chain_eval(chain, val, device, correct)),
        )
        zero_shot_metrics = dict(
            uncorrected_depth1=evaluate(one, heldout_val, device),
            uncorrected_chain=evaluate(chained, heldout_val, device),
            uncorrected_depths=chain_eval(chain, heldout_val, device),
            lobo_visual_depth1=evaluate(one, heldout_val, device, correct),
            lobo_visual_chain=evaluate(chained, heldout_val, device, correct),
            lobo_visual_depths=chain_eval(chain, heldout_val, device, correct),
        )
        ckpt_path = out / 'results' / 'visual-rectifier.pt'
        torch.save(
            dict(
                states=dict(visual=best['state']),
                rank=run['rank'],
                signal_groups=list(SIGNAL_GROUPS),
                hidden=earlier['hidden'],
                signals=earlier['signals'],
                data=run['data'],
                depth=run['depth'],
                objective='chain_lobo',
                exclude_benchmark=exclude_bench,
                drafter='hivis',
                train_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in train}),
                val_tasks=sorted({f"{i['benchmark']}/{i['task_id']}" for i in val}),
                positions='compact',
                scope='generated',
            ),
            ckpt_path,
        )
        write(out / 'results' / 'history.json', dict(visual=history), exclusive=True)
        summary = dict(
            exclude_benchmark=exclude_bench,
            best_epoch=best['epoch'],
            train_items=len(train),
            seen_val_items=len(val),
            zero_shot_val_items=len(heldout_val),
            seen_validation=seen_metrics,
            zero_shot_heldout=zero_shot_metrics,
            checkpoint=str(ckpt_path),
            checkpoint_sha256=digest(ckpt_path),
        )
        write(out / 'results' / 'validation.json', summary, exclusive=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(
        out / 'summary.json',
        dict(
            run_tag=out.name,
            run_type=run['run_type'],
            state='completed' if code == 0 else 'failed',
            check_passed=code == 0,
            exit_code=code,
            finished_at=now(),
            logs=run['logs'],
            error=error,
            **summary,
            raw_results=str(out / 'results'),
        ),
    )
    if code == 0:
        rel = out.relative_to(ROOT / 'outputs')
        append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: completed; [summary]({rel}/summary.json).')
    return code


# ---------------------------------------------------------------------------
# Exp 1 (Eval) + Exp 2: 24-Task (760-Request) LOBO & C3 Objective Decoding
# ---------------------------------------------------------------------------

REUSED_VARIANTS = ('ar', 'hivis', 'recent2_crop', 'return_compact', 'return')
NEW_ABLATION_VARIANTS = ('return_mse', 'return_depth1', 'return_lobo')


def item_sha256(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()


def verify_and_collect_ablation_sources(lobo_paths):
    """Verify exact source hashes, zero calibration overlap, and collect all 760 items + 3,800 reusable rows."""
    import torch
    from scripts.method.run_method_screen import EXEC_FILES, _COMMON

    tasks, items, input_lines, reused_rows = [], [], [], []
    base_worker_hivis, base_warmups = None, None
    seen_keys = set()

    for src in ABLATION_SOURCES:
        srun = json.loads((src / 'run.json').read_text())
        if srun['run_type'] != 'formal' or srun.get('phase') != 'trajectory':
            raise ValueError(f'Unexpected ablation source run: {src}')
        if base_warmups is None:
            base_warmups = srun['warmups']
            base_worker_hivis = json.loads((src / 'workers' / 'hivis.json').read_text())
        # Verify execution files for every reused backend remain byte-identical.
        for v in REUSED_VARIANTS:
            backend = srun['variants'][v]['backend']
            for rel_f in _COMMON + EXEC_FILES[backend]:
                if srun['source_hashes'].get(rel_f) != digest(ROOT / rel_f):
                    raise ValueError(f'Execution file {rel_f} drifted from {src.name}; refusing reuse')
        stasks = json.loads((src / 'tasks.json').read_text())
        for t in stasks:
            if t['key'] in seen_keys:
                raise ValueError(f'Duplicate task key across ablation sources: {t["key"]}')
            seen_keys.add(t['key'])
            tasks.append(t)
        items.extend(srun['items'])
        src_inputs = {}
        for line in (src / 'inputs.jsonl').open():
            rec = json.loads(line)
            src_inputs[(rec['key'], rec['turn'])] = item_sha256(rec['item'])
            input_lines.append(rec)
        row_files = sorted((src / 'results').glob('group?-measurements.jsonl')) + sorted(
            (src / 'results').glob('reused-measurements.jsonl')
        )
        by_cell = {}
        for rf in row_files:
            for line in rf.open():
                r = json.loads(line)
                if r['variant'] in REUSED_VARIANTS:
                    by_cell[(r['variant'], r['key'], r['turn'])] = r
        for it in srun['items']:
            for v in REUSED_VARIANTS:
                cell = (v, it['key'], it['turn'])
                if cell not in by_cell:
                    raise ValueError(f'Missing reusable cell {cell} in {src.name}')
                row = dict(by_cell[cell])
                row.setdefault('reused_from', dict(run=str(src.relative_to(ROOT)), variant=v))
                reused_rows.append(row)

    eval_task_ids = {t['task_id'] for t in tasks}
    # Check zero task overlap against MSE 68f179, Depth-1 415752, Depth-6 070f36, and all LOBO checkpoints.
    mse_saved = torch.load(MSE_68F179, map_location='cpu')
    cal_runs = mse_saved['calibration']
    if isinstance(cal_runs, str) and cal_runs.startswith('['):
        import ast
        cal_runs = ast.literal_eval(cal_runs)
    cal_runs = (cal_runs if isinstance(cal_runs, list) else [cal_runs]) + list(mse_saved.get('adaptation_calibration', []))
    cal_tasks = {
        task_id
        for c in cal_runs
        for _, task_id, _, _ in torch.load(ROOT / c / 'results/offsets.pt', map_location='cpu')['per_request']
    }
    for ck in [DEPTH1_415752, DEPTH6_070F36, *lobo_paths.values()]:
        saved = torch.load(ck, map_location='cpu')
        cal_tasks |= {x.split('/', 1)[1] for x in list(saved['train_tasks']) + list(saved['val_tasks'])}
    for bench, ck in lobo_paths.items():
        saved = torch.load(ck, map_location='cpu')
        if saved.get('exclude_benchmark') != bench:
            raise ValueError(f'LOBO checkpoint for {bench} has exclude_benchmark={saved.get("exclude_benchmark")}')
        if any(x.startswith(bench + '/') for x in list(saved['train_tasks']) + list(saved['val_tasks'])):
            raise ValueError(f'LOBO checkpoint for {bench} leaked {bench} tasks into train/val!')
    overlap = sorted(eval_task_ids & cal_tasks)
    if overlap:
        raise ValueError(f'Evaluation tasks overlap calibration/LOBO tasks: {overlap}')
    return tasks, items, input_lines, reused_rows, base_worker_hivis, base_warmups


def collect_reusable_shards(prev_dirs, shards, items, workers_dir, inputs_path, reused_rows):
    """Reuse 100%-completed shards from earlier c3-closure-ablation runs with identical inputs & worker configs."""
    if isinstance(prev_dirs, (str, Path)):
        prev_dirs = [prev_dirs]
    ar_by_req = {(r['key'], r['turn']): r for r in reused_rows if r['variant'] == 'ar'}
    items_by_key = defaultdict(list)
    for it in items:
        items_by_key[it['key']].append(it)

    verified_by_sig = {}  # (benchmark, tuple(task_keys)) -> (source_rel, sid, picked_rows)
    for prev_dir in prev_dirs:
        prev = Path(prev_dir).resolve()
        prun = json.loads((prev / 'run.json').read_text())
        if digest(prev / 'inputs.jsonl') != digest(inputs_path):
            raise ValueError(f'inputs.jsonl mismatch against {prev}')
        for exec_rel in (
            'sdbench/worker.py',
            'sdbench/backends/agent_return.py',
            'sdbench/backends/agent_return_mse.py',
            'scripts/multimodal_transfer/stage2_history.py',
        ):
            if prun['source_hashes'].get(exec_rel) != digest(ROOT / exec_rel):
                raise ValueError(f'Execution file {exec_rel} drifted from {prev.name}; refusing shard reuse')
        for wfile in sorted(workers_dir.glob('*.json')):
            pw = prev / 'workers' / wfile.name
            if not pw.exists() or json.loads(pw.read_text()) != json.loads(wfile.read_text()):
                raise ValueError(f'Worker config {wfile.name} differs from {prev.name}; refusing shard reuse')

        for ps in prun['shards']:
            sig = (ps['benchmark'], tuple(ps['task_keys']))
            if sig in verified_by_sig:
                continue
            sid = ps['shard_id']
            exit_p = prev / 'results' / f'shard{sid:02d}-exit.json'
            fail_p = prev / 'results' / f'shard{sid:02d}-failures.jsonl'
            meas_p = prev / 'results' / f'shard{sid:02d}-measurements.jsonl'
            if not exit_p.exists():
                exit_p = prev / 'results' / f'group{sid}-exit.json'
                fail_p = prev / 'results' / f'group{sid}-failures.jsonl'
                meas_p = prev / 'results' / f'group{sid}-measurements.jsonl'
            if not exit_p.exists() or not meas_p.exists():
                continue
            ex = json.loads(exit_p.read_text())
            unretried_fails = [
                ln for ln in (fail_p.read_text().splitlines() if fail_p.exists() else [])
                if ln.strip() and not json.loads(ln).get('retried')
            ]
            if ex.get('exit_code') != 0 or ex.get('failed', 0) != 0 or unretried_fails:
                continue
            shard_items = [it for k in ps['task_keys'] for it in items_by_key[k]]
            by_cell = {}
            with meas_p.open() as fh:
                for line in fh:
                    r = json.loads(line)
                    by_cell[(r['variant'], r['key'], r['turn'])] = r
            ok = True
            picked = []
            for it in shard_items:
                ar = ar_by_req.get((it['key'], it['turn']))
                for v in NEW_ABLATION_VARIANTS:
                    r = by_cell.get((v, it['key'], it['turn']))
                    if (
                        r is None
                        or ar is None
                        or r['output_token_ids'] != ar['output_token_ids']
                        or r['stop_reason'] != ar['stop_reason']
                    ):
                        ok = False
                        break
                    rcopy = dict(r)
                    rcopy['reused_from'] = dict(run=str(prev.relative_to(ROOT)), shard_id=sid, variant=v)
                    picked.append(rcopy)
                if not ok:
                    break
            if ok:
                verified_by_sig[sig] = (str(prev.relative_to(ROOT)), sid, picked)

    remaining_shards = []
    reused_records = []
    extra_rows = []
    for s in shards:
        sig = (s['benchmark'], tuple(s['task_keys']))
        if sig in verified_by_sig:
            src_rel, orig_sid, picked = verified_by_sig[sig]
            reused_records.append(dict(orig_shard_id=s['shard_id'], source_run=src_rel, source_shard_id=orig_sid))
            extra_rows.extend(picked)
        else:
            remaining_shards.append(dict(s, shard_id=len(remaining_shards)))
    return remaining_shards, reused_records, extra_rows


def prepare_ablation(run_type, lobo_map, max_pairs=3, reuse_shards_from=None):
    if run_type == 'formal' and set(lobo_map) != set(BENCHES):
        raise ValueError(f'--lobo must provide all 4 benchmarks {BENCHES} for formal, got {sorted(lobo_map)}')
    if run_type == 'smoke' and 'balrog' not in lobo_map:
        raise ValueError('smoke ablation requires at least --lobo balrog=PATH')
    if not set(lobo_map) <= set(BENCHES):
        raise ValueError(f'Unknown benchmark in --lobo: {sorted(set(lobo_map) - set(BENCHES))}')
    lobo_paths = {b: Path(p).resolve() for b, p in lobo_map.items()}
    tasks, items, input_lines, reused_rows, base_hivis, warmups = verify_and_collect_ablation_sources(lobo_paths)

    if run_type == 'smoke':
        # Smoke: 1 BALROG task x 2 turns (early + late), measuring ar + 3 new variants directly.
        first_key = next(t['key'] for t in tasks if t['benchmark'] == 'balrog')
        tasks = [t for t in tasks if t['key'] == first_key]
        t_items = [i for i in items if i['key'] == first_key]
        picked_turns = {t_items[0]['turn'], t_items[-1]['turn']}
        items = [i for i in t_items if i['turn'] in picked_turns]
        input_lines = []
        for rec in map(json.loads, (ABLATION_SOURCES[0] / 'inputs.jsonl').open()):
            if rec['key'] == first_key and rec['turn'] in picked_turns:
                rec = deepcopy(rec)
                rec['item']['conditions']['full_history']['generation']['max_new_tokens'] = 64
                input_lines.append(rec)
        reused_rows = []

    out, run = archive(run_type, 'c3-closure-ablation-qwen25', 'eval')
    directory(out / 'workers', '# workers\n\nFrozen worker configurations for C3 objective & zero-shot LOBO evaluation.')
    directory(out / 'results', '# results\n\nShard measurements, reused baseline rows, and trajectory-weighted summary.')

    with (out / 'inputs.jsonl').open('x') as handle:
        for rec in input_lines:
            handle.write(json.dumps(rec) + '\n')
    write(out / 'tasks.json', tasks, exclusive=True)

    recent2 = {'observations': 2, 'replies': 2}
    common_ret = dict(base_hivis, cross_turn_cache=False, draft_turn_policy=recent2, draft_position_compaction=True)
    write(out / 'workers' / 'ar.json', dict(base_hivis, backend='qwen-hivis-long', method='ar', cross_turn_cache=False), exclusive=True)
    write(
        out / 'workers' / 'return_mse.json',
        dict(
            common_ret,
            backend='qwen-agent-return-mse',
            method='hivis',
            draft_feature_rectifier={'path': str(MSE_68F179.relative_to(ROOT)), 'scope': 'generated'},
        ),
        exclusive=True,
    )
    write(
        out / 'workers' / 'return_depth1.json',
        dict(
            common_ret,
            backend='qwen-agent-return',
            method='hivis',
            draft_visual_rectifier={'path': str(DEPTH1_415752.relative_to(ROOT)), 'variant': 'visual'},
        ),
        exclusive=True,
    )
    for b, ck in lobo_paths.items():
        write(
            out / 'workers' / f'return_lobo_{b}.json',
            dict(
                common_ret,
                backend='qwen-agent-return',
                method='hivis',
                draft_visual_rectifier={'path': str(ck.relative_to(ROOT)), 'variant': 'visual'},
            ),
            exclusive=True,
        )

    # Build benchmark-homogeneous shards (3 tasks each -> 32 shards in formal; 1 shard in smoke).
    shards = []
    for b in BENCHES:
        btasks = [t['key'] for t in tasks if t['benchmark'] == b]
        for start in range(0, len(btasks), 3):
            chunk_keys = btasks[start:start + 3]
            if chunk_keys:
                shards.append({'shard_id': len(shards), 'benchmark': b, 'task_keys': chunk_keys})

    reused_shard_info = None
    if reuse_shards_from and run_type == 'formal':
        r_dirs = reuse_shards_from if isinstance(reuse_shards_from, list) else [reuse_shards_from]
        shards, reused_recs, extra_reused = collect_reusable_shards(
            r_dirs, shards, items, out / 'workers', out / 'inputs.jsonl', reused_rows
        )
        reused_rows = reused_rows + extra_reused
        reused_shard_info = dict(
            source_runs=[str(Path(d).resolve().relative_to(ROOT)) for d in r_dirs],
            reused_shards=reused_recs,
            reused_measurements=len(extra_reused),
        )

    if reused_rows:
        with (out / 'results' / 'reused-measurements.jsonl').open('x') as handle:
            for r in reused_rows:
                handle.write(json.dumps(r) + '\n')

    measured_variants = (['ar'] if run_type == 'smoke' else []) + list(NEW_ABLATION_VARIANTS)
    all_variants = {
        v: {'method': 'ar' if v == 'ar' else 'hivis', 'backend': 'qwen-agent-return-mse' if v == 'return_mse' else 'qwen-agent-return'}
        for v in ((REUSED_VARIANTS + NEW_ABLATION_VARIANTS) if run_type == 'formal' else tuple(measured_variants))
    }
    paths = [
        Path(__file__),
        ROOT / 'scripts/method/runs.py',
        ROOT / 'scripts/method/summarize_trajectory.py',
        ROOT / 'scripts/multimodal_transfer/stage2_history.py',
        ROOT / 'sdbench/worker.py',
        ROOT / 'sdbench/backends/agent_return.py',
        ROOT / 'sdbench/backends/agent_return_mse.py',
    ]
    run.update(
        purpose=f'C3 closure decoding evaluation ({run_type}, {len(tasks)} tasks, {len(items)} requests): '
                f'MSE delta-fit (68f179), Depth-1 CE (415752), and 4-fold zero-shot LOBO vs C1+C2 and Multi-Depth CE (070f36).',
        question='Does task-aligned multi-depth CE outperform MSE feature fitting and Depth-1 CE in decoding speedup, '
                 'and does C3 generalize zero-shot to unseen benchmarks under LOBO?',
        phase='trajectory',
        reference='hivis' if run_type == 'formal' else 'return_mse',
        trajectory_sampling=dict(samples=8 if run_type == 'formal' else 2, rule='midpoints of equal strata; weighted by T/samples'),
        ablation_sources=[str(s.relative_to(ROOT)) for s in ABLATION_SOURCES],
        lobo_checkpoints={b: str(p.relative_to(ROOT)) for b, p in lobo_paths.items()},
        mse_rectifier=str(MSE_68F179.relative_to(ROOT)),
        depth1_rectifier=str(DEPTH1_415752.relative_to(ROOT)),
        depth6_rectifier=str(DEPTH6_070F36.relative_to(ROOT)),
        max_pairs=max_pairs,
        allowed_gpus=list(ALLOWED_GPUS),
        warmups=warmups,
        items=items,
        shards=shards,
        measured_variants=measured_variants,
        variants=all_variants,
        reused_count=len(reused_rows),
        reused_shards=reused_shard_info,
        code_version=code_version_meta(),
        budget=dict(
            max_gpu_pairs=max_pairs,
            allowed_gpus=list(ALLOWED_GPUS),
            request_timeout=1800,
            warmup_timeout=600,
            wall_clock_limit=None,
            retries=MAX_RESTARTS,
            planned_new_responses=sum(
                sum(1 for it in items if it['key'] in set(s['task_keys'])) * len(measured_variants) for s in shards
            ),
            reused_responses=len(reused_rows),
        ),
        acceptance='All shards exit 0; 100% token & stop-reason match with AR; trajectory-summary.json written.',
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        input_hashes={
            str(out / 'inputs.jsonl'): digest(out / 'inputs.jsonl'),
            str(MSE_68F179): digest(MSE_68F179),
            str(DEPTH1_415752): digest(DEPTH1_415752),
            **{str(p): digest(p) for p in lobo_paths.values()},
        },
    )
    seal(
        out,
        run,
        [
            'env',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
            str(PYTHON),
            '-B',
            '-u',
            str(Path(__file__)),
            'execute-ablation',
            '--run-dir',
            str(out),
        ],
    )
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], shards=len(shards)), indent=1))
    return 0


def run_ablation_shard(out_str, shard, pair_uuids, pair_indices):
    from scripts.multimodal_transfer.stage2_history import measurement
    from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

    out = Path(out_str)
    run = json.loads((out / 'run.json').read_text())
    sid = shard['shard_id']
    bench = shard['benchmark']
    task_set = set(shard['task_keys'])
    tasks = {t['key']: t for t in json.loads((out / 'tasks.json').read_text())}
    mine = [i for i in run['items'] if i['key'] in task_set]
    wanted = {(i['key'], i['turn']) for i in mine}
    lines = {}
    for line in (out / 'inputs.jsonl').open():
        rec = json.loads(line)
        if (rec['key'], rec['turn']) in wanted:
            lines[(rec['key'], rec['turn'])] = rec['item']

    base_order = list(run['measured_variants'])
    rot = sid % len(base_order)
    order = base_order[rot:] + base_order[:rot]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    counts, code, error = Counter(), 1, None
    warmup_timeout = run['budget'].get('warmup_timeout', min(180, run['budget']['request_timeout']))
    try:
        with (out / 'results' / f'shard{sid:02d}-measurements.jsonl').open('x') as rows_f, (
            out / 'results' / f'shard{sid:02d}-failures.jsonl'
        ).open('x') as fail_f:
            for variant in order:
                cfg_name = f'return_lobo_{bench}.json' if variant == 'return_lobo' else f'{variant}.json'
                method = 'ar' if variant == 'ar' else 'hivis'
                label = f'shard{sid:02d}-{variant}'
                worker, lost, restarts = None, None, 0

                def start_worker(num):
                    suffix = '' if num == 0 else f'.restart{num}'
                    w = StreamWorkerClient(
                        python='envs/qwen-msd/bin/python',
                        config=out / 'workers' / cfg_name,
                        gpu_uuid=pair_uuids[0],
                        gpu_uuids=pair_uuids,
                        cwd=ROOT,
                        request_timeout=warmup_timeout,
                        shutdown_timeout=60,
                        log_path=f'{prefix}.{label}{suffix}.worker.log',
                        output_path=out / 'results' / f'{label}{suffix}.jsonl',
                    )
                    try:
                        w.__enter__()
                        for k, warm in enumerate(run['warmups']):
                            warm = deepcopy(warm)
                            warm['request_id'] = f'{run["run_tag"]}:{label}{suffix}:warmup{k}'
                            w.send(warm)
                        w.request_timeout = run['budget']['request_timeout']
                        return w
                    except BaseException:
                        w.close(graceful=False)
                        raise

                last_start_exc = None
                for attempt in range(MAX_RESTARTS + 1):
                    if attempt > 0:
                        time.sleep(5 * attempt)
                    try:
                        worker = start_worker(attempt)
                        last_start_exc = None
                        break
                    except Exception as exc:
                        traceback.print_exc()
                        last_start_exc = exc
                        retried_flag = attempt < MAX_RESTARTS
                        fail_f.write(
                            json.dumps(
                                dict(
                                    variant=variant,
                                    key='__warmup__',
                                    turn=-1,
                                    kind='startup',
                                    attempt=attempt,
                                    retried=retried_flag,
                                    message=f'{type(exc).__name__}: {exc}'[:2000],
                                )
                            )
                            + '\n'
                        )
                        fail_f.flush()
                restarts = 0
                if worker is None:
                    lost = 'worker start failed after retries: ' + str(last_start_exc)[:500]

                for i in mine:
                    if lost is not None:
                        fail_f.write(json.dumps(dict(variant=variant, key=i['key'], turn=i['turn'], kind='skipped', message=lost)) + '\n')
                        counts['failed'] += 1
                        continue
                    item, task = lines[(i['key'], i['turn'])], tasks[i['key']]
                    request = item['conditions']['full_history']
                    write(
                        out / 'results' / f'shard{sid:02d}-live.json',
                        dict(at=now(), gpu_indices=pair_indices, variant=variant, key=i['key'], turn=i['turn'], completed=counts['completed']),
                    )
                    row = None
                    while row is None:
                        try:
                            record = worker.send(request)
                            row = measurement(record, item, 'full_history', method, task, sid, label)
                            exec_meta = record['response'].get('metadata', {}).get('execution', {})
                            if 'draft_visual_rectifier' in exec_meta:
                                row['hidden_attention'] = exec_meta['draft_visual_rectifier'].get('hidden_attention')
                            if 'draft_feature_rectifier' in exec_meta:
                                row['mse_rectifier_applied'] = exec_meta['draft_feature_rectifier'].get('applied')
                        except Exception as exc:
                            traceback.print_exc()
                            broken = isinstance(exc, WorkerError) and (not isinstance(exc, WorkerResponseError) or 'CUDA error' in str(exc))
                            retry = broken and restarts < MAX_RESTARTS
                            fail_f.write(
                                json.dumps(
                                    dict(variant=variant, key=i['key'], turn=i['turn'], kind='request', retried=retry, message=f'{type(exc).__name__}: {exc}'[:2000])
                                )
                                + '\n'
                            )
                            fail_f.flush()
                            if broken:
                                worker.close(graceful=False)
                                worker = None
                                if retry:
                                    restarts += 1
                                    try:
                                        worker = start_worker(MAX_RESTARTS + restarts)
                                        continue
                                    except Exception as start_exc:
                                        exc = start_exc
                                lost = 'worker lost: ' + str(exc)[:500]
                            counts['failed'] += 1
                            break
                    if row is None:
                        continue
                    row.update(key=i['key'], benchmark=i['benchmark'], variant=variant, phase=i['phase'], gpu_indices=pair_indices)
                    rows_f.write(json.dumps(row) + '\n')
                    rows_f.flush()
                    counts['completed'] += 1
                if worker is not None:
                    worker.close(graceful=lost is None)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'results' / f'shard{sid:02d}-exit.json', dict(exit_code=code, gpu_indices=pair_indices, error=error, finished_at=now(), **counts))
    if code != 0 or counts['failed'] > 0:
        raise SystemExit(1)


def consolidate_shard_measurements(out):
    """Merge shardXX-measurements.jsonl into group0..3-measurements.jsonl (by benchmark) for summarize_trajectory.py."""
    by_bench = defaultdict(list)
    for p in sorted((out / 'results').glob('shard*-measurements.jsonl')):
        for line in p.open():
            if line.strip():
                rec = json.loads(line)
                by_bench[rec['benchmark']].append(line if line.endswith('\n') else line + '\n')
    for b_idx, bench in enumerate(BENCHES):
        rows = by_bench.get(bench, [])
        if rows:
            with (out / 'results' / f'group{b_idx}-measurements.jsonl').open('x') as handle:
                for line in rows:
                    handle.write(line)


def execute_ablation(out):
    from scripts.method.summarize_trajectory import analyze as summarize_traj

    run = json.loads((out / 'run.json').read_text())
    active = {}  # tuple(pair_indices) -> (Process, shard_id)
    code, error, result = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        pending = list(run['shards'])
        finished_shards, shard_exit_codes = [], {}
        ctx = multiprocessing.get_context('spawn')
        while pending or active:
            for pair_key, (proc, sid) in list(active.items()):
                if not proc.is_alive():
                    shard_exit_codes[sid] = proc.exitcode
                    finished_shards.append(sid)
                    del active[pair_key]
                    if proc.exitcode != 0:
                        raise RuntimeError(f'Shard {sid} exited with code {proc.exitcode}')
            if pending:
                table = query_gpu_pool()
                avail = []
                for a, b in CANDIDATE_PAIRS:
                    if (a, b) not in active and a in table and b in table and table[a]['memory'] < 500 and table[b]['memory'] < 500:
                        avail.append(([a, b], [table[a]['uuid'], table[b]['uuid']]))
                launched_this_tick = 0
                for pair_idx, pair_uuids in avail:
                    if not pending or len(active) >= run['max_pairs']:
                        break
                    if launched_this_tick > 0:
                        time.sleep(4)
                    shard = pending.pop(0)
                    p = ctx.Process(target=run_ablation_shard, args=(str(out), shard, pair_uuids, pair_idx))
                    p.start()
                    active[tuple(pair_idx)] = (p, shard['shard_id'])
                    launched_this_tick += 1
            write(
                out / 'results' / 'live.json',
                dict(
                    at=now(),
                    pending_shards=[s['shard_id'] for s in pending],
                    active_shards={str(k): sid for k, (_, sid) in active.items()},
                    completed_shards=finished_shards,
                ),
            )
            if pending or active:
                time.sleep(15)

        consolidate_shard_measurements(out)
        traj = summarize_traj([out])
        write(out / 'results' / 'trajectory-summary.json', traj, exclusive=True)
        failures = [
            json.loads(line)
            for p in sorted((out / 'results').glob('shard*-failures.jsonl'))
            for line in p.open()
            if line.strip() and not json.loads(line).get('retried')
        ]
        expected = len(run['items'])
        all_lossless = all(
            v['compared'] == expected and v['identical'] == expected for v in traj['lossless'].values()
        )
        result = dict(
            failures=len(failures),
            shard_exit_codes=shard_exit_codes,
            ar_baseline=traj['ar_baseline'],
            main_table=traj['main_table'],
            lossless=traj['lossless'],
        )
        code = 0 if (not failures and all_lossless) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for proc, _ in active.values():
            if proc.is_alive():
                proc.terminate()
        write(
            out / 'summary.json',
            dict(
                run_tag=out.name,
                run_type=run['run_type'],
                state='completed' if code == 0 else 'failed',
                check_passed=code == 0,
                exit_code=code,
                finished_at=now(),
                logs=run['logs'],
                error=error,
                **result,
                raw_results=str(out / 'results'),
            ),
        )
        if code == 0:
            rel = out.relative_to(ROOT / 'outputs')
            append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: completed; [summary]({rel}/summary.json).')
    return code


# ---------------------------------------------------------------------------
# Exp 3: ScienceQA + AI2D Single-Turn Zero-Hidden-History Safety Check
# ---------------------------------------------------------------------------

STATIC_METHODS = ('ar', 'hivis', 'return_compact', 'return')


def prepare_static(run_type, max_pairs=3):
    pairs = free_gpu_pairs(max_pairs=1 if run_type == 'smoke' else max_pairs)
    if not pairs:
        raise RuntimeError('No free GPU pairs in allowed pool 0..5')
    sqa_run = json.loads((SQA_REF / 'run.json').read_text())
    ai2d_run = json.loads((AI2D_REF / 'run.json').read_text())
    sqa_reqs = json.loads((SQA_REF / ('warmups.json' if run_type == 'smoke' else 'requests.json')).read_text())
    ai2d_reqs = json.loads((AI2D_REF / ('warmups.json' if run_type == 'smoke' else 'requests.json')).read_text())
    warmups = json.loads((SQA_REF / 'warmups.json').read_text())[:2]

    if run_type == 'smoke':
        sqa_reqs = [dict(deepcopy(r), request_id=f"sqa-smoke-{k}", generation=dict(r['generation'], max_new_tokens=64)) for k, r in enumerate(sqa_reqs[:2])]
        ai2d_reqs = [dict(deepcopy(r), request_id=f"ai2d-smoke-{k}", generation=dict(r['generation'], max_new_tokens=64)) for k, r in enumerate(ai2d_reqs[:2])]

    items = [{'dataset': 'scienceqa', 'request': r} for r in sqa_reqs] + [{'dataset': 'ai2d', 'request': r} for r in ai2d_reqs]

    out, run = archive(run_type, f'single-turn-safety-sqa-ai2d-{len(items)}', 'eval')
    directory(out / 'workers', '# workers\n\nFrozen worker configs for single-turn zero-history safety evaluation.')
    directory(out / 'results', '# results\n\nPaired single-turn outputs, zero-hidden-attention verification, and speedup summary.')

    write(out / 'items.json', items, exclusive=True)
    write(out / 'warmups.json', warmups, exclusive=True)

    ar_cfg = json.loads((SQA_REF / 'workers/ar.json').read_text())
    hivis_cfg = json.loads((SQA_REF / 'workers/hivis.json').read_text())
    ret_compact_cfg = dict(
        hivis_cfg,
        backend='qwen-agent-return',
        cross_turn_cache=False,
        draft_turn_policy={'observations': 2, 'replies': 2},
        draft_position_compaction=True,
    )
    ret_full_cfg = dict(
        ret_compact_cfg,
        draft_visual_rectifier={'path': str(DEPTH6_070F36.relative_to(ROOT)), 'variant': 'visual'},
    )
    configs = {'ar': ar_cfg, 'hivis': hivis_cfg, 'return_compact': ret_compact_cfg, 'return': ret_full_cfg}
    for m, cfg in configs.items():
        write(out / 'workers' / f'{m}.json', cfg, exclusive=True)

    allowed = {**sqa_run.get('allowed', {}), **ai2d_run.get('allowed', {})}
    answers = {**sqa_run.get('answers', {}), **ai2d_run.get('answers', {})}
    paths = [
        Path(__file__),
        ROOT / 'scripts/method/runs.py',
        ROOT / 'sdbench/worker.py',
        ROOT / 'sdbench/backends/agent_return.py',
    ]
    run.update(
        purpose=f'Single-turn zero-hidden-history safety evaluation ({run_type}, {len(items)} ScienceQA + AI2D requests): '
                f'verify AR / HiViS / C1+C2 / full ReTurn token-exact equivalence and zero hidden attention.',
        question='On single-turn multimodal VQA with zero past turns, does ReTurn preserve exact lossless outputs and '
                 'avoid degrading native HiViS acceptance or speedup?',
        methods=list(STATIC_METHODS),
        gpu_pairs=pairs,
        method_orders=[list(STATIC_METHODS[i % len(STATIC_METHODS):] + STATIC_METHODS[:i % len(STATIC_METHODS)]) for i in range(len(pairs))],
        visual_rectifier=str(DEPTH6_070F36.relative_to(ROOT)),
        reference_runs=[str(SQA_REF.relative_to(ROOT)), str(AI2D_REF.relative_to(ROOT))],
        allowed=allowed,
        answers=answers,
        code_version=code_version_meta(),
        budget=dict(
            gpu_count=2 * len(pairs),
            samples=len(items),
            measured_responses=len(items) * len(STATIC_METHODS),
            request_timeout=1800,
            wall_clock_limit=None,
            retries=MAX_RESTARTS,
        ),
        acceptance='100% AR token/stop match; hidden_image == 0 and hidden_text == 0 on all single-turn ReTurn calls.',
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
        input_hashes={
            str(out / 'items.json'): digest(out / 'items.json'),
            str(DEPTH6_070F36): digest(DEPTH6_070F36),
        },
    )
    seal(out, run, [str(PYTHON), '-B', '-u', str(Path(__file__)), 'execute-static', '--run-dir', str(out)])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], pairs=len(pairs)), indent=1))
    return 0


def run_static_lane(out_str, lane_idx):
    from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError

    out = Path(out_str)
    run = json.loads((out / 'run.json').read_text())
    items = json.loads((out / 'items.json').read_text())
    warmups = json.loads((out / 'warmups.json').read_text())
    n_pairs = len(run['gpu_pairs'])
    pair = run['gpu_pairs'][lane_idx]
    shard = items[lane_idx::n_pairs]
    order = run['method_orders'][lane_idx]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')

    code, error = 1, None
    try:
        with (out / 'results' / f'group{lane_idx}-records.jsonl').open('x') as rec_f:
            for method in order:
                label = f'group{lane_idx}-{method}'
                restarts, pos = 0, 0
                while pos < len(shard):
                    suffix = '' if restarts == 0 else f'.restart{restarts}'
                    worker = StreamWorkerClient(
                        python='envs/qwen-msd/bin/python',
                        config=out / 'workers' / f'{method}.json',
                        gpu_uuid=pair['uuids'][0],
                        gpu_uuids=pair['uuids'],
                        cwd=ROOT,
                        request_timeout=run['budget']['request_timeout'],
                        shutdown_timeout=60,
                        log_path=f'{prefix}.{label}{suffix}.worker.log',
                        output_path=out / 'results' / f'{label}{suffix}.jsonl',
                    )
                    try:
                        with worker:
                            for k, wreq in enumerate(warmups):
                                wcopy = deepcopy(wreq)
                                wcopy['request_id'] = f'{run["run_tag"]}:{label}{suffix}:warmup{k}'
                                if run['run_type'] == 'smoke':
                                    wcopy['generation']['max_new_tokens'] = 16
                                worker.send(wcopy)
                            while pos < len(shard):
                                entry = shard[pos]
                                req = entry['request']
                                bundle = worker.send(req)
                                resp = bundle['response']
                                if resp.get('status') != 'ok':
                                    raise RuntimeError(f'Worker returned error on {req["request_id"]}: {resp.get("error")}')
                                rec_f.write(json.dumps({'dataset': entry['dataset'], 'method': method, 'lane': lane_idx, 'response': resp}) + '\n')
                                rec_f.flush()
                                pos += 1
                                write(
                                    out / 'results' / f'group{lane_idx}-live.json',
                                    dict(at=now(), method=method, completed_in_method=pos, total_in_method=len(shard)),
                                )
                    except Exception as exc:
                        traceback.print_exc()
                        broken = isinstance(exc, WorkerError) and (not isinstance(exc, WorkerResponseError) or 'CUDA error' in str(exc))
                        if broken and restarts < MAX_RESTARTS:
                            restarts += 1
                            continue
                        raise
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'results' / f'group{lane_idx}-exit.json', dict(exit_code=code, error=error, finished_at=now()))
    if code != 0:
        raise SystemExit(1)


def execute_static(out):
    from sdbench.multimodal_stage2 import parse_visible_answer

    run = json.loads((out / 'run.json').read_text())
    children, code, error, summary_payload = [], 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        ctx = multiprocessing.get_context('spawn')
        for idx in range(len(run['gpu_pairs'])):
            p = ctx.Process(target=run_static_lane, args=(str(out), idx))
            p.start()
            children.append(p)
        while any(c.is_alive() for c in children):
            time.sleep(10)
        if any(c.exitcode != 0 for c in children):
            raise RuntimeError(f'Static worker lane failed: {[c.exitcode for c in children]}')

        items = json.loads((out / 'items.json').read_text())
        by_method = defaultdict(dict)
        by_dataset = {}
        for p in sorted((out / 'results').glob('group?-records.jsonl')):
            for line in p.open():
                rec = json.loads(line)
                rid = rec['response']['request_id']
                by_method[rec['method']][rid] = rec['response']
                by_dataset[rid] = rec['dataset']

        lossless = {}
        zero_hidden_checks = {'checked': 0, 'all_zero': 0, 'max_hidden_image': 0.0, 'max_hidden_text': 0.0}
        for m in STATIC_METHODS:
            if len(by_method[m]) != len(items):
                raise ValueError(f'Incomplete responses for {m}: {len(by_method[m])}/{len(items)}')
        for m in STATIC_METHODS:
            if m == 'ar':
                continue
            identical = 0
            for entry in items:
                rid = entry['request']['request_id']
                ar_r, mr = by_method['ar'][rid], by_method[m][rid]
                if mr['output_token_ids'] == ar_r['output_token_ids'] and mr['stop_reason'] == ar_r['stop_reason']:
                    identical += 1
                if m == 'return':
                    vmeta = mr.get('metadata', {}).get('execution', {}).get('draft_visual_rectifier', {})
                    ha = vmeta.get('hidden_attention', {})
                    hi, ht = float(ha.get('hidden_image', -1.0)), float(ha.get('hidden_text', -1.0))
                    zero_hidden_checks['checked'] += 1
                    zero_hidden_checks['max_hidden_image'] = max(zero_hidden_checks['max_hidden_image'], abs(hi))
                    zero_hidden_checks['max_hidden_text'] = max(zero_hidden_checks['max_hidden_text'], abs(ht))
                    if hi == 0.0 and ht == 0.0:
                        zero_hidden_checks['all_zero'] += 1
            lossless[m] = {'compared': len(items), 'identical': identical}

        def summarize_subset(rids):
            sub = {}
            ar_dec = math.fsum(by_method['ar'][rid]['timings']['decode_seconds'] for rid in rids)
            ar_mod = math.fsum(
                by_method['ar'][rid]['timings']['prefill_seconds'] + by_method['ar'][rid]['timings']['decode_seconds']
                for rid in rids
            )
            for m in STATIC_METHODS:
                rows = [by_method[m][rid] for rid in rids]
                dec_s = math.fsum(r['timings']['decode_seconds'] for r in rows)
                pre_s = math.fsum(r['timings']['prefill_seconds'] for r in rows)
                mod_s = pre_s + dec_s
                comp_toks = sum(len(r['output_token_ids']) for r in rows)
                cyc = sum(r['metrics']['verification_cycle_count'] for r in rows)
                acc = sum(r['metrics']['accepted_committed'] for r in rows)
                prop = sum(r['metrics']['proposed_path_token_count'] for r in rows)
                correct = 0
                if run['run_type'] == 'formal':
                    for r in rows:
                        tid = r['request']['task_id']
                        if tid in run['allowed'] and tid in run['answers']:
                            try:
                                ans = parse_visible_answer(r['output_text'], run['allowed'][tid])
                                correct += int(ans.final == run['answers'][tid])
                            except ValueError:
                                pass
                sub[m] = dict(
                    samples=len(rows),
                    completion_tokens=comp_toks,
                    correct=correct if run['run_type'] == 'formal' else None,
                    decode_tokens_per_second=comp_toks / dec_s if dec_s else None,
                    mean_accepted_length=(acc / cyc) if (m != 'ar' and cyc) else None,
                    acceptance_rate=(acc / prop) if (m != 'ar' and prop) else None,
                    decode_speedup_vs_ar=ar_dec / dec_s if dec_s else None,
                    model_speedup_vs_ar=ar_mod / mod_s if mod_s else None,
                    timings_seconds={'prefill_seconds': pre_s, 'decode_seconds': dec_s, 'model_seconds': mod_s},
                )
            return sub

        datasets_summary = {}
        for ds in ('scienceqa', 'ai2d'):
            ds_rids = [e['request']['request_id'] for e in items if e['dataset'] == ds]
            if ds_rids:
                datasets_summary[ds] = summarize_subset(ds_rids)
        datasets_summary['pooled'] = summarize_subset([e['request']['request_id'] for e in items])

        summary_payload = dict(
            datasets=datasets_summary,
            lossless=lossless,
            zero_hidden_attention=zero_hidden_checks,
        )
        write(out / 'results' / 'static-safety.json', summary_payload, exclusive=True)
        ok_lossless = all(v['identical'] == v['compared'] for v in lossless.values())
        ok_zero = zero_hidden_checks['checked'] == len(items) and zero_hidden_checks['all_zero'] == len(items)
        code = 0 if (ok_lossless and ok_zero) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        for c in children:
            if c.is_alive():
                c.terminate()
        write(
            out / 'summary.json',
            dict(
                run_tag=out.name,
                run_type=run['run_type'],
                state='completed' if code == 0 else 'failed',
                check_passed=code == 0,
                exit_code=code,
                finished_at=now(),
                logs=run['logs'],
                error=error,
                **summary_payload,
                raw_results=str(out / 'results'),
            ),
        )
        if code == 0:
            rel = out.relative_to(ROOT / 'outputs')
            append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: completed; [summary]({rel}/summary.json).')
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_plobo = sub.add_parser('prepare-lobo')
    p_plobo.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    p_plobo.add_argument('--exclude-bench', choices=[*BENCHES, 'all'], required=True)
    p_plobo.add_argument('--data', type=Path, default=DATA_7708D9)
    p_plobo.add_argument('--earlier-c3', type=Path, default=DEPTH1_415752)
    p_plobo.add_argument('--epochs', type=int, default=20)
    p_plobo.add_argument('--depth', type=int, default=6)
    p_plobo.add_argument('--rank', type=int, default=64)
    p_plobo.add_argument('--seed', type=int, default=0)
    p_plobo.add_argument('--lr', type=float, default=1e-3)
    p_plobo.add_argument('--batch', type=int, default=8)
    p_plobo.add_argument('--gpus', default='0')

    p_elobo = sub.add_parser('execute-lobo')
    p_elobo.add_argument('--run-dir', type=Path, required=True)

    p_pabl = sub.add_parser('prepare-ablation')
    p_pabl.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    p_pabl.add_argument('--lobo', action='append', default=[], metavar='BENCH=PATH')
    p_pabl.add_argument('--max-pairs', type=int, default=3)
    p_pabl.add_argument('--reuse-shards-from', action='append', default=[], type=Path)

    p_eabl = sub.add_parser('execute-ablation')
    p_eabl.add_argument('--run-dir', type=Path, required=True)

    p_pstat = sub.add_parser('prepare-static')
    p_pstat.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    p_pstat.add_argument('--max-pairs', type=int, default=3)

    p_estat = sub.add_parser('execute-static')
    p_estat.add_argument('--run-dir', type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == 'prepare-lobo':
        raise SystemExit(
            prepare_lobo(
                args.run_type, args.exclude_bench, args.data.resolve(), args.earlier_c3.resolve(),
                args.epochs, args.depth, args.rank, args.seed, args.lr, args.batch, args.gpus,
            )
        )
    if args.cmd == 'execute-lobo':
        raise SystemExit(execute_lobo(args.run_dir.resolve()))
    if args.cmd == 'prepare-ablation':
        lobo_map = dict(item.split('=', 1) for item in args.lobo)
        raise SystemExit(prepare_ablation(args.run_type, lobo_map, args.max_pairs, args.reuse_shards_from))
    if args.cmd == 'execute-ablation':
        raise SystemExit(execute_ablation(args.run_dir.resolve()))
    if args.cmd == 'prepare-static':
        raise SystemExit(prepare_static(args.run_type, args.max_pairs))
    if args.cmd == 'execute-static':
        raise SystemExit(execute_static(args.run_dir.resolve()))


if __name__ == '__main__':
    main()
