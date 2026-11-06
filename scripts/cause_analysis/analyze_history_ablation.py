"""Experiment two (Qwen + HiViS, BALROG): accepted length by turn with full history vs no history (current observation only).

Run from the project root: python -B scripts/cause_analysis/analyze_history_ablation.py OUTPUT_JSON (zero model calls)."""
import json, glob, collections, random, sys
d = 'outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a'
rows = [json.loads(l) for f in sorted(glob.glob(d + '/results/group?-measurements.jsonl')) for l in open(f)]
print(len(rows), collections.Counter((r['condition'], r['method']) for r in rows))
BINS = [(0, 7), (8, 15), (16, 31), (32, 47), (48, 63)]
def b(t): return next((i for i, (a, z) in enumerate(BINS) if a <= t <= z), None)
agg = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
for r in rows:
    k = (r['condition'], r['method'], b(r['turn']))
    a = agg[k]; a[0] += r['accepted_committed']; a[1] += r['verification_cycle_count']; a[2] += r['decode_seconds']; a[3] += r['output_tokens']; a[4] += r['input_tokens']; a[5] += 1
out = {}
for cond in sorted({r['condition'] for r in rows}):
    print('==', cond)
    for i, (lo, hi) in enumerate(BINS):
        h = agg[(cond, 'hivis', i)]; ar = agg[(cond, 'ar', i)]
        if not h[5]: continue
        L = h[0] / h[1]; S = ar[2] / h[2]; inp = h[4] / h[5]
        out[f'{cond}/{lo}-{hi}'] = dict(accepted_length=L, decode_speedup=S, mean_input_tokens=inp, replies=h[5])
        print(f'turns {lo:2d}-{hi:2d}: HiViS accepted length {L:.2f}  decode speedup {S:.2f}  mean input {inp:7.0f}  replies {h[5]}')
# within-task paired change from turns 0-7 to 48-63, per condition
def change(cond, tasks, rowsby):
    e = [0, 0]; l = [0, 0]
    for t in tasks:
        for r in rowsby[(cond, t)]:
            if r['turn'] <= 7: e[0] += r['accepted_committed']; e[1] += r['verification_cycle_count']
            elif r['turn'] >= 48: l[0] += r['accepted_committed']; l[1] += r['verification_cycle_count']
    return 100 * ((l[0] / l[1]) / (e[0] / e[1]) - 1)
rowsby = collections.defaultdict(list)
for r in rows:
    if r['method'] == 'hivis': rowsby[(r['condition'], r['task_id'])].append(r)
long = sorted({r['task_id'] for r in rows if r['method'] == 'hivis' and r['turn'] >= 48})
rng = random.Random(20261103)
for cond in sorted({r['condition'] for r in rows}):
    pt = change(cond, long, rowsby); bs = sorted(change(cond, [rng.choice(long) for _ in long], rowsby) for _ in range(2000))
    out[f'{cond}/paired_change_0-7_to_48-63'] = dict(percent=pt, ci95=[bs[50], bs[1949]], tasks=len(long))
    print(f'{cond}: within-task HiViS accepted length change turns 0-7 -> 48-63: {pt:+.1f}% CI [{bs[50]:+.1f}, {bs[1949]:+.1f}]  tasks {len(long)}')
json.dump(out, open(sys.argv[1], 'w'), indent=1)
