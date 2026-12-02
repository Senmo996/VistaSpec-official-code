"""Gemma 4 12B + EAGLE-3 / DFlash on small samples of the four agent benchmarks (docs/research/gemma-agent-sd-check.md).

prepare --run-type smoke|debug --gpu 4 [--set base|return|c3 [--rectifier-eagle3 PT] [--rectifier-dflash PT]]
                                          select the requests, archive the run, reserve the GPU for the 50-task queue,
                                          launch; --set return adds EAGLE-3 / DFlash + ReTurn C1+C2 (doc section 8);
                                          --set c3 compares C1+C2 with C1+C2+C3 for the given rectifiers (section 9)
execute --run-dir DIR                     (launcher) one process on the GPU; all methods share one loaded target
summarize --run-dir DIR                   apply the decision rules written before the run
release                                   remove this script's reservation from the queue's reserve.json

Requests are borrowed from frozen data (history replies written by the original agent, Gemma writes the current reply):
the 24 Qwen3-VL requests of the Qwen3.5 stage A (BALROG, Sokoban, Crafter) and 8 OSWorld requests of the Qwen2.5 data.
Every request runs all three methods back to back in a rotating order; decode time comes from CUDA events. Results
are appended to results/records.jsonl and a restarted run skips (request, method) pairs already recorded.
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import now, write
from scripts.method import runs
from scripts.method.qwen35_feasibility import DATA as QWEN3VL_DATA, TURNS as QWEN3VL_TURNS, RESERVE

PYTHON = ROOT / 'envs/gemma/bin/python'
MANIFEST = json.loads((ROOT / 'models/manifest.json').read_text())
OSWORLD = ('outputs/data/osworld-qwen25/20261110-153128-rollout-qwen25-osworld-cd4c2e', {'early': (3, 5), 'late': (44, 48)})
METHODS = ('ar', 'eagle3', 'dflash')
SETS = {'base': METHODS, 'return': ('ar', 'eagle3', 'eagle3_return', 'dflash', 'dflash_return'),
        'c3': ('ar', 'eagle3_return', 'eagle3_c3', 'dflash_return', 'dflash_c3')}
RETURN = {'draft_turn_crop': True, 'draft_position_compaction': True,  # ReTurn C1 + C2 (sdbench/backends/gemma_return.py)
          'draft_turn_policy': {'observations': 2, 'replies': 2}}
MAX_NEW = 1024
BASE = {  # GemmaBackend config shared by the three methods
    'backend': 'gemma', 'model_id': 'google/gemma-4-12B-it', 'target_path': 'models/gemma-4-12B-it',
    'device': 'cuda:0', 'dtype': 'bfloat16', 'vision_dtype': 'bfloat16', 'attention': 'sdpa',
    'sdpa_backend': 'efficient', 'cache_implementation': 'sliding_rollback', 'target_feature_mode': 'selected',
    'timing_detail': 'aggregate', 'enable_thinking': False, 'max_context_tokens': 65536,
    'share_draft_vocab': True,  # drafts' embed/lm_head are byte-identical to the target's (checked at load)
}
DRAFTS = {'eagle3': 'models/eagle3_gemma4_12b_ttt7', 'dflash': 'models/dflash_gemma4_12b_block7'}
RULES = {  # written before the run (docs/research/gemma-agent-sd-check.md §4)
    'effective': 'pooled decode speedup over AR on the benchmark >= 1.2x',
    'ineffective': 'pooled decode speedup < 1.0x',
    'marginal': 'otherwise',
    'note': 'early/late reported separately, not part of the verdict; BF16 mismatches with AR are reported only',
}
RULES_RETURN = {  # written before the run (docs/research/gemma-agent-sd-check.md section 8)
    'metric': 'per-token decode ratio = (original decode s / original output tokens) / (ReTurn decode s / ReTurn '
              'output tokens), pooled over the benchmark requests where both succeeded',
    'improved': 'ratio >= 1.05', 'worse': 'ratio <= 0.95', 'flat': 'otherwise',
    'note': 'accepted length, speedup over AR and the late phase reported separately; BF16 mismatches reported only',
}
RULES_C3 = dict(RULES_RETURN, metric=RULES_RETURN['metric'].replace('original', 'C1+C2').replace('ReTurn', 'C1+C2+C3'),
                note='section 9: only drafters whose rectifier passed the offline rule; accepted length and the late '
                     'phase reported separately; BF16 mismatches reported only')
LONGEST = ('sokoban', 0, 60)  # (benchmark, task index, turn): 47.5K tokens, the longest of the 32 requests


def revision(path):
    name = Path(path).name
    for entry in MANIFEST if isinstance(MANIFEST, list) else MANIFEST.get('models', []):
        if name in (entry.get('local_dir', ''), entry.get('name', ''), Path(entry.get('path', '') or '').name):
            return entry.get('revision')
    return None


def config(method, rectifiers=None):
    if method.endswith('_c3'):  # C1 + C2 + C3 (section 9); rectifiers: {draft: path of visual-rectifier.pt}
        return dict(config(method[:-len('_c3')]), **RETURN, draft_rectifier=rectifiers[method[:-len('_c3')]])
    if method.endswith('_return'):
        return dict(config(method[:-len('_return')]), **RETURN)
    cfg = dict(BASE, method=method, target_revision=revision(BASE['target_path']))
    if method != 'ar':
        cfg.update(draft_path=DRAFTS[method], draft_revision=revision(DRAFTS[method]))
    return cfg


def select():
    sources = {b: (rel, QWEN3VL_TURNS) for b, rel in QWEN3VL_DATA.items()}
    sources['osworld'] = OSWORLD
    rows = []
    for bench, (rel, turns) in sources.items():
        manifest = json.loads((ROOT / rel / 'manifest.json').read_text())
        full = max(t['turns'] for t in manifest['tasks'])
        for task in [t for t in manifest['tasks'] if t['turns'] == full][:2]:
            lines = Path(task['task_file']).read_text().splitlines()
            for phase, phase_turns in turns.items():
                for turn in phase_turns:
                    request = json.loads(lines[turn])['conditions']['full_history']
                    assert request['turn_id'] == turn, (task['task_file'], turn)
                    rows.append(dict(id=request['request_id'], benchmark=bench, task_id=task['task_id'], turn=turn,
                                     phase=phase, task_file=task['task_file'], line=turn, source=rel))
    return rows


def prepare(run_type, gpu, variant_set='base', rectifiers=None):
    held = json.loads(RESERVE.read_text()) if RESERVE.exists() else None
    if held and not (held.get('owner') in ('gemma-sd-check', 'gemma-rectifier') and held['gpus'] == [gpu]):
        raise RuntimeError('reservation already exists: ' + RESERVE.read_text())
    rows = select()
    if run_type == 'smoke':
        tasks = sorted({r['task_id'] for r in rows if r['benchmark'] == LONGEST[0]})
        rows = [rows[0]] + [r for r in rows if r['task_id'] == tasks[LONGEST[1]] and r['turn'] == LONGEST[2]]
    methods = SETS[variant_set]
    if variant_set == 'c3':
        rectifiers = {d: str(Path(p).resolve().relative_to(ROOT)) for d, p in (rectifiers or {}).items() if p}
        if not rectifiers:
            raise ValueError('--set c3 needs --rectifier-eagle3 and/or --rectifier-dflash')
        methods = tuple(m for m in methods if m == 'ar' or m.split('_')[0] in rectifiers)
    if variant_set == 'base':
        out, run = runs.archive(run_type, 'gemma-sd-check', purpose='eval')
        purpose = (f'Gemma 4 12B + EAGLE-3 / DFlash vs AR on {len(rows)} borrowed agent requests (BALROG, Sokoban, '
                   'Crafter, OSWorld; early vs late turns): is speculative decoding effective? '
                   'docs/research/gemma-agent-sd-check.md.')
        rules, budget = RULES, '1 GPU, at most 3 GPU-hours'
    elif variant_set == 'c3':
        out, run = runs.archive(run_type, 'gemma-c3-check', purpose='eval')
        purpose = (f'Gemma 4 12B: does the C3 visual-gated rectifier improve ReTurn C1+C2 for '
                   f'{", ".join(sorted(rectifiers))} on {len(rows)} borrowed agent requests? '
                   'docs/research/gemma-agent-sd-check.md section 9.')
        rules, budget = RULES_C3, '1 GPU, at most 4 GPU-hours'
    else:
        out, run = runs.archive(run_type, 'gemma-return-check', purpose='eval')
        purpose = (f'Gemma 4 12B: does ReTurn C1+C2 (recent 2 turns, compacted positions) improve EAGLE-3 / DFlash on '
                   f'{len(rows)} borrowed agent requests? docs/research/gemma-agent-sd-check.md section 8.')
        rules, budget = RULES_RETURN, '1 GPU, at most 4 GPU-hours'
    (out / 'results').mkdir()
    run.update(purpose=purpose, variant_set=variant_set,
               plan='docs/research/gemma-agent-sd-check.md', rules=rules, gpu=gpu, methods=list(methods),
               configs={m: config(m, rectifiers) for m in methods}, max_new_tokens=MAX_NEW, requests=rows,
               rectifiers=rectifiers,
               order=f'per request, methods rotate: request i starts with methods[i % {len(methods)}]; '
                     'one warmup per method first',
               environment=dict(python=str(PYTHON.relative_to(ROOT))),
               budget=budget + ', at most one retry per request and method on OOM; no wall-clock limit')
    write(RESERVE, dict(gpus=[gpu], run_tag=out.name, owner='gemma-sd-check', created_at=now(), previous=held,
                        note='Gemma SD small-sample check; the 50-task queue leaves this GPU alone'),
          exclusive=held is None)
    runs.seal(out, run, [PYTHON, '-B', 'scripts/method/gemma_sd_check.py', 'execute', '--run-dir', out])
    runs.launch(out, run)
    print('run', out, '\ntmux', run['tmux_session'], '\nlog', run['logs']['launcher'], '\nstatus', run['logs']['status'])


def release():
    held = json.loads(RESERVE.read_text()) if RESERVE.exists() else None
    if not held or held.get('owner') not in ('gemma-sd-check', 'gemma-rectifier'):
        raise RuntimeError('no gemma-sd-check / gemma-rectifier reservation: ' + (RESERVE.read_text() if held else 'none'))
    RESERVE.unlink()
    print('released', held)


def request_for(row, max_new):
    request = json.loads(Path(row['task_file']).read_text().splitlines()[row['line']])['conditions']['full_history']
    request = dict(request, generation={'max_new_tokens': max_new, 'temperature': 0.0, 'repetition_penalty': 1.0})
    return request


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    os.environ['CUDA_VISIBLE_DEVICES'] = str(run['gpu'])
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from sdbench.backends.gemma import GemmaBackend
    path = out / 'results/records.jsonl'
    done = {(r['id'], r['method']) for r in load_records(out)}
    print(now(), 'loading', flush=True)
    methods = run.get('methods', list(METHODS))
    first = next(m for m in methods if m != 'ar')
    base = GemmaBackend(run['configs'][first])
    backends = {m: base if m == first else base.sibling(run['configs'][m]) for m in methods}
    warm = request_for(run['requests'][0], 16)
    for m in methods:
        backends[m].generate(dict(warm, request_id=warm['request_id'] + ':warmup-' + m))
        backends[m].release_idle_resources()
    print(now(), 'warm', flush=True)
    for i, row in enumerate(run['requests']):
        k = i % len(methods)
        order = methods[k:] + methods[:k]
        for position, m in enumerate(order):
            if (row['id'], m) in done:
                continue
            record = dict(id=row['id'], benchmark=row['benchmark'], phase=row['phase'], turn=row['turn'], method=m,
                          position=position, attempts=0)
            for attempt in (1, 2):
                record['attempts'] = attempt
                try:
                    response, _ = backends[m].generate(request_for(row, run['max_new_tokens']))
                    meta, metrics = response['metadata'], response['metrics']
                    record.update(tokens=response['output_token_ids'], stop_reason=response['stop_reason'],
                                  timings=response['timings'], prompt_tokens=meta['input_token_count'],
                                  images=meta['image_count'], visual_tokens=meta['visual_token_count'],
                                  accepted=metrics['accepted_committed'],
                                  verification_cycles=metrics['verification_cycle_count'],
                                  mean_accepted_length=metrics['mean_accepted_length'],
                                  draft_context=meta['comparison'].get('draft_context'))
                    record.pop('error', None); record.pop('traceback', None)
                    break
                except Exception as error:  # only OOM (possibly wrapped in BackendFailure) is retried
                    tb = traceback.format_exc()
                    record['traceback'] = tb if len(tb) <= 8000 else tb[:6000] + '\n...\n' + tb[-2000:]
                    if isinstance(error, torch.cuda.OutOfMemoryError) or isinstance(
                            error.__cause__, torch.cuda.OutOfMemoryError):
                        record['error'] = 'OOM: ' + str(error)[:300]
                        continue
                    record['error'] = type(error).__name__ + ': ' + str(error)[:500]
                    break
                finally:
                    backends[m].release_idle_resources()
            with path.open('a') as f:
                f.write(json.dumps(record) + '\n')
            print(now(), row['id'], m, record.get('error') or
                  f"{len(record['tokens'])} tok, decode {record['timings']['decode_seconds']:.2f}s, "
                  f"acc {record['mean_accepted_length']}", flush=True)
    result = summarize(out)
    summary = json.loads((out / 'summary.json').read_text())
    summary.update(result, state='finished', exit_code=0, check_passed=result['complete'], finished_at=now(),
                   raw_results=str(path.relative_to(ROOT)))
    write(out / 'summary.json', summary)
    print(now(), json.dumps(result['verdict']), json.dumps(result.get('verdict_return')), flush=True)
    return 0


def load_records(out):
    path = out / 'results/records.jsonl'
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def pooled(recs, method):
    """Decode/e2e speedup over AR and accepted length on the requests where both the method and AR succeeded."""
    by = {}
    for r in recs:
        by.setdefault(r['id'], {})[r['method']] = r
    pairs = [(v['ar'], v[method]) for v in by.values() if 'tokens' in v.get('ar', {}) and 'tokens' in v.get(method, {})]
    if not pairs:
        return None
    ar_dec = sum(a['timings']['decode_seconds'] for a, _ in pairs)
    m_dec = sum(b['timings']['decode_seconds'] for _, b in pairs)
    ar_e2e = sum(a['timings']['prefill_seconds'] + a['timings']['decode_seconds'] for a, _ in pairs)
    m_e2e = sum(b['timings']['prefill_seconds'] + b['timings']['decode_seconds'] for _, b in pairs)
    cycles = sum(b['verification_cycles'] for _, b in pairs)
    return dict(requests=len(pairs), output_tokens=sum(len(a['tokens']) for a, _ in pairs),
                decode_speedup=round(ar_dec / m_dec, 3) if m_dec else None,
                e2e_speedup=round(ar_e2e / m_e2e, 3) if m_e2e else None,
                mean_accepted_length=round(sum(b['accepted'] for _, b in pairs) / cycles, 3) if cycles else None,
                equal_to_ar=sum(a['tokens'] == b['tokens'] for a, b in pairs),
                ar_tokens_per_second=round(sum(len(a['tokens']) for a, _ in pairs) / ar_dec, 2) if ar_dec else None)


def versus(recs, original, method):
    """ReTurn vs the original drafter on the requests where both succeeded (section 8 rule)."""
    by = {}
    for r in recs:
        by.setdefault(r['id'], {})[r['method']] = r
    pairs = [(v[original], v[method]) for v in by.values()
             if 'tokens' in v.get(original, {}) and 'tokens' in v.get(method, {})]
    if not pairs:
        return None
    o_dec, m_dec = (sum(x['timings']['decode_seconds'] for x in side) for side in zip(*pairs))
    o_tok, m_tok = (sum(len(x['tokens']) for x in side) for side in zip(*pairs))
    acc = lambda side: round(sum(x['accepted'] for x in side) / sum(x['verification_cycles'] for x in side), 3)
    o_side, m_side = zip(*pairs)
    return dict(requests=len(pairs), per_token_ratio=round((o_dec / o_tok) / (m_dec / m_tok), 3),
                time_ratio=round(o_dec / m_dec, 3), accepted_original=acc(o_side), accepted_return=acc(m_side),
                same_output=sum(a['tokens'] == b['tokens'] for a, b in pairs),
                kept_rows_mean=round(sum(b['draft_context']['kept_rows'] for b in m_side) / len(pairs), 1)
                if all(b.get('draft_context') for b in m_side) else None)


def summarize(out):
    run = json.loads((out / 'run.json').read_text())
    methods = run.get('methods', list(METHODS))
    drafts = [m for m in methods if m != 'ar']
    recs = load_records(out)
    benches = sorted({r['benchmark'] for r in run['requests']})
    stats, verdict, compare, verdict_return, verdict_c3 = {}, {}, {}, {}, {}
    for bench in benches:
        rb = [r for r in recs if r['benchmark'] == bench]
        for m in drafts:
            stats[f'{bench}/{m}'] = s = pooled(rb, m)
            for phase in ('early', 'late'):
                stats[f'{bench}/{m}/{phase}'] = pooled([r for r in rb if r['phase'] == phase], m)
            sp = s and s['decode_speedup']
            verdict[f'{bench}/{m}'] = (None if sp is None else 'effective' if sp >= 1.2 else
                                       'ineffective' if sp < 1.0 else 'marginal')
        for m in [d for d in drafts if d.endswith('_return') and d[:-len('_return')] in drafts]:
            orig = m[:-len('_return')]
            compare[f'{bench}/{orig}'] = c = versus(rb, orig, m)
            for phase in ('early', 'late'):
                compare[f'{bench}/{orig}/{phase}'] = versus([r for r in rb if r['phase'] == phase], orig, m)
            ratio = c and c['per_token_ratio']
            verdict_return[f'{bench}/{orig}'] = (None if ratio is None else 'improved' if ratio >= 1.05 else
                                                 'worse' if ratio <= 0.95 else 'flat')
        for m in [d for d in drafts if d.endswith('_c3')]:
            ref = m[:-len('_c3')] + '_return'
            compare[f'{bench}/{m}'] = c = versus(rb, ref, m)
            for phase in ('early', 'late'):
                compare[f'{bench}/{m}/{phase}'] = versus([r for r in rb if r['phase'] == phase], ref, m)
            ratio = c and c['per_token_ratio']
            verdict_c3[f'{bench}/{m}'] = (None if ratio is None else 'improved' if ratio >= 1.05 else
                                          'worse' if ratio <= 0.95 else 'flat')
    for m in drafts:
        stats[f'all/{m}'] = pooled(recs, m)
    for m in [d for d in drafts if d.endswith('_return') and d[:-len('_return')] in drafts]:
        compare['all/' + m[:-len('_return')]] = versus(recs, m[:-len('_return')], m)
    for m in [d for d in drafts if d.endswith('_c3')]:
        compare['all/' + m] = versus(recs, m[:-len('_c3')] + '_return', m)
    errors = [dict(id=r['id'], method=r['method'], error=r['error']) for r in recs if 'error' in r]
    planned = len(run['requests']) * len(methods)
    result = dict(records=len(recs), planned=planned, complete=len(recs) == planned and not errors,
                  rules=run.get('rules', RULES), verdict=verdict, stats=stats, errors=errors,
                  note='speedup = sum of AR decode seconds / sum of method decode seconds over requests where both '
                       'succeeded; accepted length = accepted draft tokens per verification cycle, bonus token excluded')
    if compare and verdict_c3:
        result.update(verdict_c3=verdict_c3, c3_vs_return=compare)
    elif compare:
        result.update(verdict_return=verdict_return, return_vs_original=compare)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['prepare', 'execute', 'summarize', 'release'])
    p.add_argument('--run-type', choices=['smoke', 'debug'], default='debug')
    p.add_argument('--set', dest='variant_set', choices=sorted(SETS), default='base')
    p.add_argument('--gpu', type=int, default=4)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--rectifier-eagle3', help='--set c3: visual-rectifier.pt of the EAGLE-3 drafter')
    p.add_argument('--rectifier-dflash', help='--set c3: visual-rectifier.pt of the DFlash drafter')
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.run_type, a.gpu, a.variant_set, dict(eagle3=a.rectifier_eagle3, dflash=a.rectifier_dflash))
    elif a.action == 'execute':
        raise SystemExit(execute(a.run_dir.resolve()))
    elif a.action == 'summarize':
        print(json.dumps(summarize(a.run_dir.resolve()), indent=1))
    else:
        release()
