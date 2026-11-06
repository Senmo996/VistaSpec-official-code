"""Image ablation: words over-represented in with-image vs text-only AR outputs on turns where both end with EOS.

Run from the project root: python -B scripts/cause_analysis/analyze_visual_words.py OUTPUT_JSON (zero model calls)."""
import json, collections, re, math, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/gemma-4-12B-it')
rows = [json.loads(l) for l in open('outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/results/combined-measurements.jsonl')]
stops = collections.defaultdict(dict)
for r in rows:
    if r['method'] == 'ar': stops[r['source_request_id']][r['condition']] = r
cnt = {c: collections.Counter() for c in ('with_image', 'text_only')}; docs = {c: collections.Counter() for c in cnt}
for src, d in stops.items():
    if not (d.get('with_image', {}).get('stop_reason') == d.get('text_only', {}).get('stop_reason') == 'eos'): continue
    for c in cnt:
        words = re.findall(r'[a-z]+', tok.decode(d[c]['output_token_ids']).lower())
        cnt[c].update(words); docs[c].update(set(words))
tot = {c: sum(cnt[c].values()) for c in cnt}
n = len([1 for d in stops.values() if d.get('with_image', {}).get('stop_reason') == d.get('text_only', {}).get('stop_reason') == 'eos'])
score = []
for w in set(cnt['with_image']) | set(cnt['text_only']):
    a, b = cnt['with_image'][w], cnt['text_only'][w]
    if a + b < 150: continue
    lr = math.log(((a + 1) / tot['with_image']) / ((b + 1) / tot['text_only']))
    score.append((lr, w, a, b, docs['with_image'][w], docs['text_only'][w]))
score.sort(reverse=True)
print('turns', n, 'words', tot)
print('more with image:'); [print(f'  {w:12s} x{math.exp(lr):5.1f}  {a:6d} vs {b:6d}  turns {da} vs {db}') for lr, w, a, b, da, db in score[:18]]
print('more text only:'); [print(f'  {w:12s} x{math.exp(-lr):5.1f}  {a:6d} vs {b:6d}') for lr, w, a, b, da, db in score[-8:]]
json.dump(dict(turns=n, words=tot, more_with_image=[dict(word=w, ratio=math.exp(lr), with_image=a, text_only=b, turns_with_image=da, turns_text_only=db) for lr, w, a, b, da, db in score[:30]],
               more_text_only=[dict(word=w, ratio=math.exp(-lr), with_image=a, text_only=b) for lr, w, a, b, da, db in score[-15:]]), open(sys.argv[1], 'w'), indent=1)
