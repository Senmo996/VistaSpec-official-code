"""Main table and per-turn curve from whole-trajectory runs of run_method_screen.py (--phase trajectory).

prepare --source RUN_DIR [--source RUN_DIR ...] [--run-type formal]   archive an analysis run and start it in tmux (CPU)
execute --run-dir DIR
check --source RUN_DIR ...                                            print the analysis without archiving (inspection only)

Each sampled turn weighs T/samples turns of its trajectory (run.json items). Per benchmark and variant:
  accepted length   = weighted committed draft tokens / weighted verification cycles
  decode speedup    = weighted AR decode seconds / weighted variant decode seconds (whole-trajectory estimate)
  per task          = the same ratio within each trajectory; mean over tasks and tasks faster than the reference
Per-turn curve: the same quantities per stratum (k-th sampled turn of every trajectory, k = 0..samples-1).
MSD declares 32768 positions; requests whose prompt plus output exceed that are extrapolation and are also
reported apart (MSD variants on the requests within the limit).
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
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method.runs import archive, launch, seal

MSD_POSITIONS = 32768


def ratio(a, b):
    return a / b if b else None


def load(sources):
    """Rows by (key, turn, variant) with their weight, stratum and reference, from all sources."""
    cells, meta, refs = {}, {}, {}
    for src in map(Path, sources):
        run = json.loads((src / 'run.json').read_text())
        if run.get('phase') != 'trajectory':
            raise ValueError(f'{src} is not a whole-trajectory run')
        by_key = defaultdict(list)
        for i in run['items']:
            by_key[i['key']].append(i['turn'])
        for i in run['items']:
            meta[(i['key'], i['turn'])] = dict(benchmark=i['benchmark'], weight=i['weight'], trajectory_turns=i['trajectory_turns'],
                                               stratum=sorted(by_key[i['key']]).index(i['turn']), run_type=run['run_type'])
        default = run.get('reference', 'hivis')
        for v in run['variants']:
            refs[v] = run.get('references', {}).get(v, default if v not in ('ar', default) else None)
        files = sorted((src / 'results').glob('group?-measurements.jsonl')) + sorted((src / 'results').glob('reused-measurements.jsonl'))
        for p in files:
            for line in p.open():
                r = json.loads(line)
                cells[(r['key'], r['turn'], r['variant'])] = r
    return cells, meta, refs


def summarize(rows, weights, ar_rows):
    """Weighted acceptance and speedup over matched rows (same requests for the variant and AR)."""
    acc = ratio(math.fsum(w * r['accepted_committed'] for r, w in zip(rows, weights)),
                math.fsum(w * r['verification_cycle_count'] for r, w in zip(rows, weights)))
    speed = ratio(math.fsum(w * a['decode_seconds'] for a, w in zip(ar_rows, weights)),
                  math.fsum(w * r['decode_seconds'] for r, w in zip(rows, weights)))
    return acc, speed


def analyze(sources):
    cells, meta, refs = load(sources)
    variants = sorted({k[2] for k in cells} - {'ar'})
    if {m['run_type'] for m in meta.values()} != {'formal'}:
        print('note: not all sources are formal runs', {m['run_type'] for m in meta.values()})
    requests = sorted(meta)
    lossless = {v: dict(compared=0, identical=0) for v in variants}
    for k in requests:
        ar = cells.get(k + ('ar',))
        for v in variants:
            r = cells.get(k + (v,))
            if ar and r:
                lossless[v]['compared'] += 1
                lossless[v]['identical'] += r['output_token_ids'] == ar['output_token_ids'] and r['stop_reason'] == ar['stop_reason']
    ar_baseline, table, curve, extrap = {}, {}, {}, {}
    for bench in sorted({m['benchmark'] for m in meta.values()}):
        keys = [k for k in requests if meta[k]['benchmark'] == bench and all(k + (v,) in cells for v in variants + ['ar'])]
        missing = sum(1 for k in requests if meta[k]['benchmark'] == bench) - len(keys)
        w_all = [meta[k]['weight'] for k in keys]
        ar_all = [cells[k + ('ar',)] for k in keys]
        ar_toks = math.fsum(w * len(a['output_token_ids']) for a, w in zip(ar_all, w_all))
        ar_secs = math.fsum(w * a['decode_seconds'] for a, w in zip(ar_all, w_all))
        ar_baseline[bench] = dict(
            requests=len(keys), tasks=len({k[0] for k in keys}),
            decode_tokens_per_second=ratio(ar_toks, ar_secs),
            mean_input_tokens=sum(a['input_tokens'] for a in ar_all) / len(keys) if keys else None,
            mean_output_tokens=sum(len(a['output_token_ids']) for a in ar_all) / len(keys) if keys else None,
            missing_requests=missing)
        over = [k for k in keys if cells[k + ('ar',)]['input_tokens'] + len(cells[k + ('ar',)]['output_token_ids']) > MSD_POSITIONS]
        extrap[bench] = dict(requests=len(keys), beyond_msd_positions=len(over),
                             weighted_share=ratio(sum(meta[k]['weight'] for k in over), sum(meta[k]['weight'] for k in keys)))
        for v in variants:
            sel = lambda ks: ([cells[k + (v,)] for k in ks], [meta[k]['weight'] for k in ks], [cells[k + ('ar',)] for k in ks])
            acc, speed = summarize(*sel(keys))
            tasks = defaultdict(list)
            for k in keys:
                tasks[k[0]].append(k)
            per_task_both = {t: summarize(*sel(ks)) for t, ks in tasks.items()}
            per_task = {t: x[1] for t, x in per_task_both.items()}
            per_task_acc = {t: x[0] for t, x in per_task_both.items()}
            ref = refs.get(v) if refs.get(v) != v else None
            ref_both = {t: summarize([cells[k + (ref,)] for k in ks], [meta[k]['weight'] for k in ks], [cells[k + ('ar',)] for k in ks])
                        for t, ks in tasks.items()} if ref else {}
            entry = dict(requests=len(keys), tasks=len(tasks), accepted_length=acc, decode_speedup=speed,
                         mean_task_speedup=sum(per_task.values()) / len(per_task),
                         reference=ref,
                         tasks_faster_than_reference=sum(per_task[t] > ref_both[t][1] for t in tasks) if ref else None,
                         tasks_higher_acceptance_than_reference=sum(per_task_acc[t] > ref_both[t][0] for t in tasks) if ref else None,
                         mean_input_tokens=sum(cells[k + ('ar',)]['input_tokens'] for k in keys) / len(keys), missing_requests=missing)
            if v.startswith('msd'):
                inside = [k for k in keys if k not in over]
                if over and inside:
                    entry['within_msd_positions'] = dict(zip(('accepted_length', 'decode_speedup'), summarize(*sel(inside))), requests=len(inside))
            table[f'{bench}/{v}'] = entry
            for s in sorted({meta[k]['stratum'] for k in keys}):
                ks = [k for k in keys if meta[k]['stratum'] == s]
                a, sp = summarize(*sel(ks))
                curve.setdefault(bench, {}).setdefault(str(s), dict(mean_turn=sum(k[1] for k in ks) / len(ks),
                    mean_input_tokens=sum(cells[k + ('ar',)]['input_tokens'] for k in ks) / len(ks), requests=len(ks)))[v] = \
                    dict(accepted_length=a, decode_speedup=sp)
    return dict(sources=[str(Path(s)) for s in sources], lossless=lossless, ar_baseline=ar_baseline,
                main_table=table, turn_curve=curve, msd_extrapolation=extrap)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        result = analyze(run['sources'])
        write(out / 'results' / 'trajectory-summary.json', result, exclusive=True)
        code = 0 if all(v['identical'] == v['compared'] for v in result['lossless'].values()) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
          ar_baseline=result.get('ar_baseline'), main_table=result.get('main_table'),
          msd_extrapolation=result.get('msd_extrapolation'), lossless=result.get('lossless'),
          raw_results=str(out / 'results')))
    if code == 0:
        rel = out.relative_to(ROOT / 'outputs')
        append_once(ROOT / 'outputs/README.md', f'- `{out.name}`: completed; [summary]({rel}/summary.json).')
    return code


def prepare(run_type, sources, label='trajectory-summary'):
    out, run = archive(run_type, label, 'eval')
    directory(out / 'results', '# results\n\ntrajectory-summary.json: main table, AR baseline throughput, per-turn curve, lossless check and MSD extrapolation shares. No subdirectories.')
    for s in sources:
        if json.loads((Path(s) / 'run.json').read_text())['run_type'] != run_type:
            raise ValueError('An analysis only combines runs of its own type')
    run.update(purpose='Whole-trajectory main table and per-turn curve across runs: ' + ', '.join(Path(s).name for s in sources),
               sources=[str(Path(s).resolve()) for s in sources], budget=dict(gpu_count=0, wall_clock_limit=None, retries=0),
               acceptance='Every source row lossless; table and curve written.',
               source_hashes={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))})
    seal(out, run, ['env', 'CUDA_VISIBLE_DEVICES=', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute', 'check'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='formal')
    parser.add_argument('--label', default='trajectory-summary')
    parser.add_argument('--source', action='append', type=Path, default=[])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'check':
        print(json.dumps(analyze(args.source), indent=1))
        raise SystemExit(0)
    raise SystemExit(prepare(args.run_type, args.source, args.label) if args.action == 'prepare' else execute(args.run_dir))
