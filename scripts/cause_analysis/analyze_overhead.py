"""Split the late-trajectory HiViS speedup loss on identical outputs into acceptance and per-cycle cost.

Run from the project root: python -B scripts/cause_analysis/analyze_overhead.py OUTPUT_JSON (zero model calls).
Decode speedup = (accepted length + 1) x (AR time per token / HiViS time per verification cycle).
Uses the same-output early/late pairs of the experiment-two trajectory-trend analysis.
"""
import json, math, sys
SOURCE = 'outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/summary.json'
out = {}
for key in ('same_output_early_late', 'same_output_turns9_16_vs57_64'):
    s = json.load(open(SOURCE))[key]['changes']
    L = s['hivis']['mean_accepted_length']; ar = s['ar']['cycle_milliseconds']; sd = s['hivis']['cycle_milliseconds']
    speed = s['hivis']['decode_speedup_vs_ar']
    acc = (L['late'] + 1) / (L['early'] + 1); cost = (ar['late'] / sd['late']) / (ar['early'] / sd['early'])
    total = math.log(acc) + math.log(cost)
    out[key] = dict(speedup_early=speed['early'], speedup_late=speed['late'], committed_per_cycle_ratio=acc,
                    cycle_cost_ratio=cost, share_from_acceptance=math.log(acc) / total, share_from_cycle_cost=math.log(cost) / total,
                    ar_ms_per_token=[ar['early'], ar['late']], hivis_ms_per_cycle=[sd['early'], sd['late']],
                    accepted_length=[L['early'], L['late']])
    print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[key].items()})
json.dump(out, open(sys.argv[1], 'w'), indent=1)
