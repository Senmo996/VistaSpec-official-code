"""Experiment one (Gemma EAGLE-3/DFlash): acceptance along agent trajectories, multimodal BALROG vs text-only ALFWorld.

Run from the project root: python -B scripts/cause_analysis/analyze_gemma_trajectory.py OUTPUT_JSON (zero model calls)."""
import json, glob, collections, random, sys, re
sources = {'balrog': glob.glob('outputs/experiments/formal/balrog-reproduction/*/results/workers/*.jsonl') + glob.glob('outputs/experiments/formal/success-conditioned-agent/*/results/**/*.jsonl', recursive=True),
           'alfworld': glob.glob('outputs/experiments/formal/alfworld-text/*/results/workers/*.jsonl')}
pat = re.compile(r'^(?P<run>[^:]+):(?P<method>ar|eagle3|dflash):(?P<task>[^:]+):(?P<turn>\d+)$')
data = {b: {} for b in sources}   # (method, task) -> {turn: (cycles[(acc, prop)], input_tokens, images)}
for bench, files in sources.items():
    for f in files:
        for line in open(f):
            try: r = json.loads(line)
            except ValueError: continue
            resp = r.get('response') if isinstance(r, dict) else None
            if not resp or resp.get('status') != 'ok' or 'cycles' not in r: continue
            m = pat.match(resp.get('request_id', ''))
            if not m or m['method'] == 'ar': continue
            cyc = [(c.get('accepted_committed', 0), len(c.get('proposed_token_ids', []))) for c in r['cycles']]
            meta = resp.get('metadata', {})
            data[bench].setdefault((m['method'], m['task']), {})[int(m['turn'])] = (cyc, meta.get('input_token_count'), meta.get('image_count'))
def complete(turns):
    return sorted(turns) == list(range(len(turns)))
out = {}
for bench, d in data.items():
    for method in ('eagle3', 'dflash'):
        trajs = {t: v for (mm, t), v in d.items() if mm == method and complete(v)}
        for label, minturns in (('all', 1), ('long32', 32)):
            sel = {t: v for t, v in trajs.items() if len(v) >= minturns}
            bins = [[0, 0] for _ in range(20)]; per = {}
            for t, v in sel.items():
                seq = [c for turn in sorted(v) for c in v[turn][0][:-1]]
                n = len(seq); pb = [[0, 0] for _ in range(20)]
                for i, (a, p) in enumerate(seq):
                    b = min(19, int(20 * (i + .5) / n)); pb[b][0] += a; pb[b][1] += p
                per[t] = pb
                for b in range(20): bins[b][0] += pb[b][0]; bins[b][1] += pb[b][1]
            if not sel: continue
            rate = [100 * a / p if p else float('nan') for a, p in bins]
            def endchange(ts):
                f = [sum(per[t][0][0] for t in ts), sum(per[t][0][1] for t in ts)]; l = [sum(per[t][19][0] for t in ts), sum(per[t][19][1] for t in ts)]
                return 100 * (l[0] / l[1] - f[0] / f[1])
            ts = sorted(sel); rng = random.Random(20261103)
            boot = sorted(endchange([rng.choice(ts) for _ in ts]) for _ in range(2000))
            ctx = [v[max(v)][1] for v in sel.values() if v[max(v)][1]]
            key = f'{bench}/{method}/{label}'
            out[key] = dict(tasks=len(sel), mean_turns=sum(len(v) for v in sel.values()) / len(sel), mean_final_input_tokens=sum(ctx) / max(1, len(ctx)),
                            bins_acceptance_percent=rate, last_minus_first_pp=endchange(ts), ci95=[boot[50], boot[1949]])
            print(f"{key:28s} tasks {len(sel):3d} turns {out[key]['mean_turns']:5.1f} final ctx {out[key]['mean_final_input_tokens']:7.0f}  first {rate[0]:5.1f}% last {rate[19]:5.1f}%  change {out[key]['last_minus_first_pp']:+5.1f}pp CI [{boot[50]:+.1f},{boot[1949]:+.1f}]")
json.dump(out, open(sys.argv[1], 'w'), indent=1)
