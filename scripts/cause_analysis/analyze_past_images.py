"""Sokoban late turns: HiViS acceptance with full history vs past images removed, task-paired with bootstrap intervals.

Run from the project root: python -B scripts/cause_analysis/analyze_past_images.py OUTPUT_JSON PAST_IMAGES_RUN FULL_HISTORY_RUN
Zero model calls. Also restricted to replies whose output tokens are identical in both requests.
"""
import collections, json, random, sys
from pathlib import Path


def rows(run, phase_filter=True):
    out = {}
    for p in sorted(Path(run, 'results').glob('group?-measurements.jsonl')):
        for line in p.open():
            r = json.loads(line)
            if r.get('phase', 'late') == 'late':
                out[(r['task_id'], r['turn'], r['variant'])] = r
    return out


stripped, full = rows(sys.argv[2]), rows(sys.argv[3])
keys = sorted({(t, u) for t, u, v in stripped if v == 'ar' and (t, u, 'ar') in full})
same = [k for k in keys if stripped[k + ('ar',)]['output_token_ids'] == full[k + ('ar',)]['output_token_ids']]
res = dict(paired_turns=len(keys), same_output_turns=len(same))
rng = random.Random(20261106)
for scope, ks in (('all', keys), ('same_output', same)):
    tasks = sorted({t for t, u in ks})
    by_task = collections.defaultdict(list)
    for k in ks:
        by_task[k[0]].append(k)
    for variant in ('hivis', 'hivis_window2048'):
        def length(table, sel):
            return sum(table[k + (variant,)]['accepted_committed'] for k in sel) / sum(table[k + (variant,)]['verification_cycle_count'] for k in sel)
        def change(ts):
            sel = [k for t in ts for k in by_task[t]]
            return 100 * (length(stripped, sel) / length(full, sel) - 1)
        pt = change(tasks); boot = sorted(change([rng.choice(tasks) for _ in tasks]) for _ in range(2000))
        res[f'{scope}/{variant}'] = dict(full_history=length(full, ks), past_images_removed=length(stripped, ks),
                                         percent=pt, ci95=[boot[50], boot[1949]], tasks=len(tasks),
                                         tasks_increased=sum(change([t]) > 0 for t in tasks))
        print(f"{scope:12s} {variant:17s} full {res[f'{scope}/{variant}']['full_history']:.2f} -> removed {res[f'{scope}/{variant}']['past_images_removed']:.2f}  {pt:+.1f}% CI [{boot[50]:+.1f}, {boot[1949]:+.1f}]  increased {res[f'{scope}/{variant}']['tasks_increased']}/{len(tasks)}")
print('paired turns', len(keys), 'same output', len(same))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
