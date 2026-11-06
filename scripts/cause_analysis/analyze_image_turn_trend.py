"""Image ablation (Gemma, BALROG success cohort): accepted length by interaction turn, with vs without images.

Run from the project root: python -B scripts/cause_analysis/analyze_image_turn_trend.py OUTPUT_JSON (zero model calls)."""
import json, collections, random, sys
out = {}
rows=[json.loads(l) for l in open('outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/results/combined-measurements.jsonl')]
bad={'20261023-112628-balrog-paired-formal-84bad9:ar:babyai-goto-13-s203924718:14','20261026-091026-screening-capacity-recovery-cd0dc3:ar:babyai-goto-screen-059-s898639495:3','20261026-091026-screening-capacity-recovery-cd0dc3:ar:babyai-pickup-screen-017-s1211677031:6'}
rows=[r for r in rows if r['source_request_id'] not in bad]
cell=collections.defaultdict(lambda: collections.defaultdict(float))
for r in rows:
    c=cell[(r['task_id'],r['turn'],r['condition'],r['method'])]
    c['acc']+=r['accepted_committed']; c['ver']+=r['verification_cycle_count']; c['dec']+=r['decode_seconds']; c['tok']+=r['output_tokens']
BINS=[(0,0),(1,1),(2,3),(4,7),(8,15),(16,99)]
def b(t): return next(i for i,(a,z) in enumerate(BINS) if a<=t<=z)
tasks=sorted({r['task_id'] for r in rows})
for m in ('eagle3','dflash'):
    print('==',m)
    for cond in ('with_image','text_only'):
        line=[]
        for i,(a,z) in enumerate(BINS):
            acc=sum(v['acc'] for (t,tu,c,mm),v in cell.items() if c==cond and mm==m and b(tu)==i)
            ver=sum(v['ver'] for (t,tu,c,mm),v in cell.items() if c==cond and mm==m and b(tu)==i)
            ard=sum(v['dec'] for (t,tu,c,mm),v in cell.items() if c==cond and mm=='ar' and b(tu)==i)
            sdd=sum(v['dec'] for (t,tu,c,mm),v in cell.items() if c==cond and mm==m and b(tu)==i)
            line.append(f'{a}-{z}: L={acc/ver:.2f} S={ard/sdd:.2f}'); out[f'{m}/{cond}/turns{a}-{z}'] = dict(accepted_length=acc/ver, decode_speedup=ard/sdd)
        print(cond.ljust(10),' | '.join(line))
    # within-task early (turn0-1) vs late (turn>=8) paired
    def stat(ts,cond):
        e=[0,0];l=[0,0]
        for t in ts:
            for tu in range(0,2):
                v=cell.get((t,tu,cond,m)); 
                if v: e[0]+=v['acc']; e[1]+=v['ver']
            for (tt,tu,c,mm),v in cell.items():
                if tt==t and c==cond and mm==m and tu>=8: l[0]+=v['acc']; l[1]+=v['ver']
        return (l[0]/l[1])/(e[0]/e[1])-1
    long_tasks=[t for t in tasks if any(tu>=8 for (tt,tu,c,mm) in cell if tt==t)]
    rng=random.Random(1)
    for cond in ('with_image','text_only'):
        pt=stat(long_tasks,cond); bs=sorted(stat([rng.choice(long_tasks) for _ in long_tasks],cond) for _ in range(1000))
        out[f'{m}/{cond}/late_vs_early_percent'] = dict(point=100*pt, ci95=[100*bs[25], 100*bs[974]], tasks=len(long_tasks))
        print(f'{cond}: late(>=8) vs early(0-1) accepted length change {100*pt:+.1f}% CI [{100*bs[25]:+.1f}, {100*bs[974]:+.1f}] tasks={len(long_tasks)}')
json.dump(out, open(sys.argv[1], 'w'), indent=1)
