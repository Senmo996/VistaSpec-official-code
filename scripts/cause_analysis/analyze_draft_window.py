"""Draft-window runs: task-paired changes in accepted length and decode speedup, with task bootstrap intervals.

Run from the project root: python -B scripts/cause_analysis/analyze_draft_window.py OUTPUT_JSON RUN_DIR [RUN_DIR ...]
Zero model calls. For each run: late window vs late HiViS, late HiViS vs early HiViS, late window vs early HiViS.
"""
import collections, json, math, random, sys
from pathlib import Path


def load(run):
    rows = [json.loads(l) for p in sorted(Path(run, 'results').glob('group?-measurements.jsonl')) for l in p.open()]
    cell = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0.0]))
    for r in rows:
        c = cell[r['task_id']][(r['phase'], r['variant'])]
        c[0] += r['accepted_committed']; c[1] += r['verification_cycle_count']; c[2] += r['decode_seconds']
    return cell


def stat(cell, tasks, a, b, metric):
    def value(key):
        if metric == 'accepted_length':
            return sum(cell[t][key][0] for t in tasks) / sum(cell[t][key][1] for t in tasks)
        phase = key[0]
        return math.fsum(cell[t][(phase, 'ar')][2] for t in tasks) / math.fsum(cell[t][key][2] for t in tasks)
    return 100 * (value(a) / value(b) - 1)


out = {}
for run in sys.argv[2:]:
    cell = load(run)
    tasks = sorted(t for t, v in cell.items() if all(k in v for k in [('early', 'hivis'), ('late', 'hivis'), ('late', 'hivis_window4096'), ('late', 'hivis_window2048'), ('early', 'ar'), ('late', 'ar')]))
    rng = random.Random(20261106); res = dict(tasks=len(tasks))
    for name, a, b in (('window4096_vs_late', ('late', 'hivis_window4096'), ('late', 'hivis')),
                       ('window2048_vs_late', ('late', 'hivis_window2048'), ('late', 'hivis')),
                       ('late_vs_early', ('late', 'hivis'), ('early', 'hivis')),
                       ('window4096_vs_early', ('late', 'hivis_window4096'), ('early', 'hivis'))):
        for metric in ('accepted_length', 'decode_speedup'):
            pt = stat(cell, tasks, a, b, metric)
            boot = sorted(stat(cell, [rng.choice(tasks) for _ in tasks], a, b, metric) for _ in range(2000))
            improved = sum(stat(cell, [t], a, b, metric) > 0 for t in tasks)
            res[f'{name}/{metric}'] = dict(percent=pt, ci95=[boot[50], boot[1949]], tasks_increased=improved)
            print(f'{Path(run).name[:48]:48s} {name:20s} {metric:15s} {pt:+6.1f}% CI [{boot[50]:+.1f}, {boot[1949]:+.1f}] increased in {improved}/{len(tasks)} tasks')
    out[Path(run).name] = res
json.dump(out, open(sys.argv[1], 'w'), indent=1)
