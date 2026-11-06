"""Image ablation: draft acceptance by token source (copied from prompt, copied from own output, novel) on turns where both conditions end with EOS.

Run from the project root: python -B scripts/cause_analysis/analyze_token_sources.py OUTPUT_JSON (zero model calls)."""
import json, glob, collections, random, sys
from pathlib import Path
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/gemma-4-12B-it')
E = Path('outputs/experiments/formal/balrog-image-ablation')
ORIG, CONT = E/'20261030-164930-image-ablation-fixed100-c656fc', E/'20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3'
man = json.load(open(json.load(open(ORIG/'run.json'))['manifest']))
bad = {'20261023-112628-balrog-paired-formal-84bad9:ar:babyai-goto-13-s203924718:14','20261026-091026-screening-capacity-recovery-cd0dc3:ar:babyai-goto-screen-059-s898639495:3','20261026-091026-screening-capacity-recovery-cd0dc3:ar:babyai-pickup-screen-017-s1211677031:6'}
prompt_grams, meta = {}, {}
for t in man['tasks']:
    for line in open(t['task_file']):
        it = json.loads(line)
        for c in ('with_image', 'text_only'):
            req = it['conditions'][c]
            text = '\n'.join(m['content'] if isinstance(m['content'], str) else '\n'.join(b['text'] for b in m['content'] if b['type'] == 'text') for m in req['messages'])
            ids = tok(text, add_special_tokens=False)['input_ids']
            prompt_grams[req['request_id']] = {tuple(ids[i:i+3]) for i in range(len(ids)-2)}
            meta[req['request_id']] = (it['source_request_id'], c, t['task_id'], it['turn'])
rows = [json.loads(l) for l in open(CONT/'results/combined-measurements.jsonl')]
stops = collections.defaultdict(dict)
for r in rows:
    if r['method'] == 'ar': stops[r['source_request_id']][r['condition']] = r['stop_reason']
both_eos = {k for k, v in stops.items() if v.get('with_image') == v.get('text_only') == 'eos' and k not in bad}
files = [f for f in glob.glob(str(ORIG/'results/group?-eagle3-attempt0.jsonl')) + glob.glob(str(ORIG/'results/group?-dflash-attempt0.jsonl')) + glob.glob(str(CONT/'results/group?-eagle3-attempt0.jsonl'))]
# counts[(method, condition, copyable)] = [accepted_draft_tokens, total_tokens]
counts = collections.defaultdict(lambda: [0, 0]); per_task = collections.defaultdict(lambda: [0, 0, 0, 0])
for f in files:
    method = 'eagle3' if 'eagle3' in f else 'dflash'
    for line in open(f):
        rec = json.loads(line); rid = rec['response']['request_id']
        if rid not in meta or meta[rid][0] in bad: continue
        src, cond, task, turn = meta[rid]
        if src not in both_eos: continue
        grams = prompt_grams[rid]; out = rec['response']['output_token_ids']; pos = 0; seen = set()
        for c in rec['cycles']:
            committed = c['committed_token_ids']; n_acc = c.get('accepted_committed', 0)
            # committed = [root] + accepted prefix (root is target-chosen); accepted draft tokens follow the root
            for j, token in enumerate(committed):
                i = pos + j
                g = tuple(out[i-2:i+1]) if i >= 2 else None
                copy = 'prompt' if g in grams else ('self' if g in seen else 'novel')
                if g is not None and i >= 3: seen.add(tuple(out[i-3:i]))
                drafted = j >= 1 and j <= n_acc
                k = (method, cond, copy); counts[k][0] += drafted; counts[k][1] += 1
            pos += len(committed)
res = {}
for m in ('eagle3', 'dflash'):
    for cond in ('with_image', 'text_only'):
        tot = sum(counts[(m, cond, c)][1] for c in ('prompt', 'self', 'novel'))
        res[f'{m}/{cond}'] = {c: dict(share=counts[(m, cond, c)][1]/tot, drafted_rate=counts[(m, cond, c)][0]/max(1, counts[(m, cond, c)][1])) for c in ('prompt', 'self', 'novel')}
        res[f'{m}/{cond}']['overall_drafted_rate'] = sum(counts[(m, cond, c)][0] for c in ('prompt','self','novel'))/tot
        print(f"{m:6s} {cond:10s} " + '  '.join(f"{c}: share {100*res[f'{m}/{cond}'][c]['share']:4.1f}% rate {100*res[f'{m}/{cond}'][c]['drafted_rate']:4.1f}%" for c in ('prompt','self','novel')) + f"  overall {100*res[f'{m}/{cond}']['overall_drafted_rate']:4.1f}%  tokens {tot}")
for m in ('eagle3', 'dflash'):
    w, t = res[f'{m}/with_image'], res[f'{m}/text_only']
    mixed = sum(w[c]['share'] * t[c]['drafted_rate'] for c in ('prompt', 'self', 'novel'))
    gap = t['overall_drafted_rate'] - w['overall_drafted_rate']
    res[f'{m}/composition_explained'] = dict(gap_points=100 * gap, from_composition_points=100 * (t['overall_drafted_rate'] - mixed),
                                              share_of_gap=(t['overall_drafted_rate'] - mixed) / gap)
    print(m, 'composition explains', round(100 * res[f'{m}/composition_explained']['share_of_gap']), '% of the gap')
json.dump(res, open(sys.argv[1], 'w'), indent=1)
