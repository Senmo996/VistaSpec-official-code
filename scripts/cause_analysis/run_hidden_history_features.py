"""Does the history that the drafter cannot see still reach it through the target features? (paper 2.3, root cause behind C3)

prepare --run-type smoke|formal [--device cpu|cuda] [--limit N] [--threads N] [--gpus G]
execute --run-dir DIR

The drafter reads one target feature per row. In an agent the target computes that feature over the whole
interaction history, including turns the drafter does not read. This run isolates the effect of that hidden history
on a drafter that reads only the system prompt, the two most recent whole turns and the current turn (the same rows,
tokens and contiguous positions in every condition). Only the target features differ:
  full      features of the full-history request (rectifier training data of run 7708d9; no new model call)
  recent    features of a request that contains only those rows: the target itself is given just the system prompt,
            the two most recent turns and the current turn, with the same recorded output teacher-forced
  mixed     full features on prompt rows, recent features on the rows of the reply being generated
Scored on the output tokens with the frozen HiViS drafter: teacher-forced top-1 and the greedy chain length over
draft depths 1..6 (as in scripts/method/train_visual_rectifier.py). Items are the 63 validation items of the
Qwen2.5 rectifier data (4 benchmarks), i.e. those of the headroom and position-compaction diagnostics.

Also recorded per item: the relative feature difference |h_full - h_recent| / |h_full| on reply rows and on prompt rows,
and the attention mass of the target's last prompt row on hidden image / hidden text tokens (from the data).
The recent-history requests are short (about 1k-3k tokens), so the run can use the CPU (FP32, same model code as
the GPU backend) when no GPU is free; --device cuda uses one GPU through the existing single-card probe.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, now, write

DATA = ROOT / 'outputs/data/rectifier-train/qwen25-recent2/20261111-175902-rectifier-data-qwen25-7708d9'
REFERENCE = ROOT / 'outputs/experiments/formal/agent-sd-method/20261111-201513-visual-rectifier-qwen25-415752/results/validation.json'
TURNS, DEPTH = 2, 6
RULE = ('Read before running. Macro top-1 over benchmarks, drafter on the recent-2 rows with contiguous positions. '
        'Hidden history carried by the target features counts as a root cause of the remaining drafter error if recent - full '
        '>= 2.0 points with no benchmark below -0.3; it does not if the difference is below 1.0 point; in between the result is '
        'reported as inconclusive. The full condition must reproduce the uncorrected drafter of run 415752 within 0.3 point per '
        'benchmark, otherwise the run fails.')


def recent_request(request, turns=TURNS):
    """The same request with only the system prompt, the `turns` most recent whole turns and the current turn."""
    req = deepcopy(request)
    system = [m for m in req['messages'] if m['role'] == 'system']
    rest = [m for m in req['messages'] if m['role'] != 'system']
    past, current = rest[:-1], rest[-1]
    if len(past) % 2 or any(m['role'] != ('user', 'assistant')[i % 2] for i, m in enumerate(past)) or current['role'] != 'user':
        raise ValueError('Expected alternating user/assistant turns followed by the current user turn')
    req['messages'] = system + past[-2 * turns:] + [current]
    req['request_id'] += f'/recent{turns}_only'
    return req


def cpu_backend():
    """HivisBackend pieces on the CPU: same target and drafter classes, weights, FP32 eager attention and chunked prefill."""
    import importlib
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig
    from scripts.method.analyze_feature_drift import WORKER
    from sdbench.backends.hivis import HivisBackend, chunk_draft_prefill
    from sdbench.backends.qwen import load_target_strict
    config = json.loads(WORKER.read_text())
    b = HivisBackend.__new__(HivisBackend)
    b.config = dict(config, device='cpu', target_split_layer=None, cross_turn_cache=False, draft_attention_window=None, draft_turn_policy=None)
    b.torch, b.device, b.family, b.placement = torch, torch.device('cpu'), 'hivis', None
    b.total_token, b.depth, b.top_k = config['total_token'], config['depth'], config['top_k']
    path = str(Path(config['target_path']).resolve())
    b.processor = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False, min_pixels=config['min_pixels'], max_pixels=config['max_pixels'])
    b.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    sys.path[:0] = [str(ROOT / 'third_party/MMSpec'), str(ROOT / 'third_party/HiViS')]
    from method.eagle.modeling_qwen2_5_vl_kv import Qwen2_5_VLForConditionalGeneration as Target
    b.target = load_target_strict(Target, path, torch_dtype=torch.float32, device_map={'': 'cpu'}, attn_implementation='eager', local_files_only=True).eval()
    b.target_decoder, b.rope_owner, b.head = b.target.model, b.target, b.target.lm_head
    b.utils = importlib.import_module('hivis.model.utils_hivis')
    b.KVCache = importlib.import_module('method.msd.kv_cache').KVCache
    from hivis.model.cnets_hivis import Model as Draft
    from hivis.model.configs import EConfig
    draft_path = Path(config['draft_path']).resolve()
    state = load_file(str(draft_path / 'model.safetensors'), device='cpu')
    b.draft = Draft(EConfig.from_pretrained(str(draft_path), local_files_only=True), bias=True, total_tokens=b.total_token, depth=b.depth,
                    top_k=b.top_k, residual_count=state['residual'].shape[0]).eval()
    b.draft.load_state_dict(state, strict=True)
    b.draft.to(dtype=torch.float32)
    b.draft.init_tree()
    chunk_draft_prefill(b.draft, b.config['prefill_chunk_size'])
    return b


def features(b, request, output):
    """Pruned drafter rows of prompt + teacher-forced output (as analyze_feature_drift.Probe.features, device agnostic)."""
    from sdbench.backends.hivis import HivisBackend
    from sdbench.runtime import prepare_messages, resolve_generation
    torch = b.torch
    messages, _ = prepare_messages(request['messages'])
    text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
    inputs = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')
    extra = torch.tensor([output], dtype=inputs['input_ids'].dtype)
    inputs['input_ids'] = torch.cat((inputs['input_ids'], extra), dim=1)
    inputs['attention_mask'] = torch.cat((inputs['attention_mask'], torch.ones_like(extra)), dim=1)
    inputs = inputs.to(b.device)
    generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
    with torch.inference_mode():
        state = HivisBackend._prefill_custom(b, inputs, generation)
        ids = state['input_ids']
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        draft_ids, embeds, hidden, _ = b.utils.prune_image_tokens(ids, state['embeds'], state['hidden'], text_position_ids=positions, image_token_id=151655)
    for name in ('cache', 'cache_storage', 'cache_lengths'):
        if hasattr(b, name):
            delattr(b, name)
    return dict(ids=draft_ids[0].cpu(), hidden=hidden[0].float().cpu().clone(), embeds=embeds[0].float().cpu().clone(), tokens=int(ids.shape[1]))


def score(chain, item, h):
    """Top-1 hits and greedy chain length of the scored rows when the drafter reads features h."""
    res = chain(item, h)
    alive = res[0][2].clone()
    length = alive.long() * 0
    hits = 0
    for k, (logits, target, valid) in enumerate(res, 1):
        hit = (logits.argmax(-1) == target) & valid
        if k == 1:
            hits = int(hit.sum())
        alive = alive & hit
        length += alive.long()
    return hits, int(length.sum()), int(res[0][1].numel())


def analyze(out, run):
    import torch
    from scripts.method.extract_rectifier_data import all_items
    from scripts.method.train_visual_rectifier import hivis_chain
    torch.set_num_threads(run['threads'])
    if run['device'] == 'cuda':
        from scripts.method.analyze_rectifier_headroom import Q25
        b = Q25(True).backend
    else:
        b = cpu_backend()
    device = b.device
    for p in list(b.draft.parameters()) + list(b.head.parameters()):
        p.requires_grad_(False)
    b.draft.reset_kv()
    b.draft.reset()
    chain = hivis_chain(b, device, DEPTH)
    index = [json.loads(l) for l in (DATA / 'index.jsonl').open()]
    requests = {(it['benchmark'], it['task_id'], it['turn']): it for it in all_items() if it['split'] == 'val'}
    rows_val = [r for r in index if r['split'] == 'val']
    if run.get('limit'):
        rows_val = [r for bench in sorted({r['benchmark'] for r in rows_val}) for r in [x for x in rows_val if x['benchmark'] == bench][:run['limit']]]
    per_item = (out / 'results' / 'per-item.jsonl').open('x')
    tot = defaultdict(lambda: defaultdict(int))
    for k, row in enumerate(rows_val):
        started = time.perf_counter()
        saved = torch.load(DATA / row['file'], map_location='cpu')
        it = requests[(row['benchmark'], row['task_id'], row['turn'])]
        f = features(b, recent_request(it['request']), it['output'])
        n = saved['h'].shape[0]
        if f['ids'].shape[0] != n + 1:
            raise ValueError(f"Recent-history request has {f['ids'].shape[0]} drafter rows, expected {n + 1}: {row['task_id']} turn {row['turn']}")
        scored = saved['target'] >= 0
        rows = torch.arange(n)
        if not torch.equal(f['ids'][rows[scored] + 2], saved['target'][scored]):
            raise ValueError('Recent-history rows do not align with the kept rows of the full-history request')
        e_gap = float((f['embeds'][rows + 1] - saved['e']).abs().max())
        if e_gap > 1e-4:
            raise ValueError(f'Input embeddings differ between the two requests (max {e_gap})')
        gen = saved['gen']
        h_full, h_recent = saved['h'].float(), f['hidden'][:n]
        h_mixed = h_full.clone()
        h_mixed[gen] = h_recent[gen]
        item = dict(e=saved['e'], target=saved['target'])
        rec = dict(benchmark=row['benchmark'], task_id=row['task_id'], turn=row['turn'], past_images=row['past_images'],
                   full_tokens=row['tokens'], recent_tokens=f['tokens'], drafter_rows=n,
                   alpha_hidden_image=float(saved['signals']['hidden_image'].mean()), alpha_hidden_text=float(saved['signals']['hidden_text'].mean()),
                   relative_difference_reply_rows=float((h_full[gen] - h_recent[gen]).norm(dim=-1).mean() / h_full[gen].norm(dim=-1).mean()),
                   relative_difference_prompt_rows=float((h_full[~gen] - h_recent[~gen]).norm(dim=-1).mean() / h_full[~gen].norm(dim=-1).mean()))
        with torch.no_grad():
            for name, h in (('full', h_full), ('recent', h_recent), ('mixed', h_mixed)):
                hits, length, count = score(chain, item, h.to(device))
                rec.update({f'hits_{name}': hits, f'chain_{name}': length})
                tot[row['benchmark']][f'hits_{name}'] += hits
                tot[row['benchmark']][f'chain_{name}'] += length
        rec['scored'] = count
        tot[row['benchmark']]['scored'] += count
        tot[row['benchmark']]['items'] += 1
        rec['seconds'] = time.perf_counter() - started
        per_item.write(json.dumps(rec) + '\n')
        per_item.flush()
        write(out / 'results' / 'live.json', dict(at=now(), done=k + 1, items=len(rows_val), last_seconds=rec['seconds']))
    per_item.close()
    per = {bench: dict(items=t['items'], scored=t['scored'],
                       **{f'top1_{c}': 100 * t[f'hits_{c}'] / t['scored'] for c in ('full', 'recent', 'mixed')},
                       **{f'chain_length_{c}': t[f'chain_{c}'] / t['scored'] for c in ('full', 'recent', 'mixed')}) for bench, t in sorted(tot.items())}
    macro = {m: sum(v[m] for v in per.values()) / len(per) for m in next(iter(per.values())) if m not in ('items', 'scored')}
    reference = json.loads(REFERENCE.read_text())['validation']['uncorrected']['per_benchmark']
    gaps = {bench: per[bench]['top1_full'] - reference[bench] for bench in per}
    complete = not run.get('limit')
    reproduced = all(abs(g) <= 0.3 for g in gaps.values()) if complete else None
    diff, worst = macro['top1_recent'] - macro['top1_full'], min(v['top1_recent'] - v['top1_full'] for v in per.values())
    verdict = 'root cause' if diff >= 2.0 and worst >= -0.3 else ('not a root cause' if diff < 1.0 else 'inconclusive')
    summary = dict(per_benchmark=per, macro=macro, recent_minus_full_macro=diff, worst_benchmark_recent_minus_full=worst,
                   full_minus_415752_uncorrected=gaps, reproduces_415752=reproduced, verdict=verdict if complete else None, rule=RULE)
    write(out / 'results' / 'hidden-history.json', summary, exclusive=True)
    if complete and not reproduced:
        raise ValueError(f'Full-history condition does not reproduce run 415752: {gaps}')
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
          workload=f"{sum(v['items'] for v in summary.get('per_benchmark', {}).values())} items, one recent-history target prefill each",
          hidden_history=summary, raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, device, limit, threads, gpus):
    if run_type == 'formal' and limit:
        raise ValueError('A formal run uses every validation item')
    out, run = archive(run_type, 'hidden-history-features', 'profile')
    directory(out / 'results', '# results\n\n[hidden-history.json](hidden-history.json): drafter top-1 and chain length per benchmark with full-history, '
              'recent-history and mixed target features, and the verdict; [per-item.jsonl](per-item.jsonl): every item; live.json: progress. No subdirectories.')
    paths = [Path(__file__), ROOT / 'scripts/cause_analysis/runs.py', ROOT / 'scripts/method/train_visual_rectifier.py',
             ROOT / 'scripts/method/extract_rectifier_data.py', ROOT / 'scripts/method/rectifier_drafters.py',
             ROOT / 'sdbench/backends/hivis.py', ROOT / 'sdbench/backends/qwen.py', ROOT / 'sdbench/backends/msd.py']
    run.update(purpose='Hidden-history features (Qwen2.5-VL-7B + HiViS, rectifier validation items): the drafter reads the system prompt, the two most '
               'recent turns and the current turn; compare target features computed over the full history with features computed over '
               'only those turns, same rows, tokens and positions. Teacher-forced, no decoding.',
               question='Does the history the drafter cannot see still lower its accuracy through the target features it reads?',
               data=str(DATA), reference=str(REFERENCE), device=device, threads=threads, limit=limit, turns=TURNS, depth=DEPTH, decision_rule=RULE,
               seed=None, budget=dict(gpu_count=1 if device == 'cuda' else 0, model_calls='one short teacher-forced target prefill per item',
                                      cpu_threads=threads, wall_clock_limit=None, retries=0),
               acceptance='Every item processed; rows align with the full-history data; the full condition reproduces run 415752 (formal).',
               input_hashes={str((DATA / 'index.jsonl').relative_to(ROOT)): digest(DATA / 'index.jsonl')},
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    env = [f'CUDA_VISIBLE_DEVICES={gpus if device == "cuda" else ""}', f'OMP_NUM_THREADS={threads}', f'MKL_NUM_THREADS={threads}']
    seal(out, run, ['env', *env, str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--limit', type=int, default=None, help='smoke: items per benchmark')
    parser.add_argument('--threads', type=int, default=32)
    parser.add_argument('--gpus', default='4')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.device, args.limit, args.threads, args.gpus) if args.action == 'prepare' else execute(args.run_dir))
