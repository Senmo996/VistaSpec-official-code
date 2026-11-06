"""Experiment two (HiViS, full history): token sources and their draft acceptance early (turns 0-7) vs late (48-63).

Run from the project root: python -B scripts/cause_analysis/analyze_late_token_sources.py OUTPUT_JSON (zero model calls)."""
import json, glob, collections, sys
from pathlib import Path
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/Qwen2.5-VL-7B-Instruct')
d = Path('outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a')
man = json.load(open(json.load(open(d / 'run.json'))['manifest']))
long = {t['task_id']: t for t in man['tasks'] if t['turns'] >= 64}
grams = {}
for t in long.values():
    for line in open(t['task_file']):
        it = json.loads(line); req = it['conditions']['full_history']
        if not (req['turn_id'] <= 7 or req['turn_id'] >= 48): continue
        text = '\n'.join(m['content'] if isinstance(m['content'], str) else '\n'.join(b['text'] for b in m['content'] if b['type'] == 'text') for m in req['messages'])
        ids = tok(text, add_special_tokens=False)['input_ids']
        grams[req['request_id']] = ({tuple(ids[i:i+3]) for i in range(len(ids) - 2)}, req['turn_id'])
counts = collections.defaultdict(lambda: [0, 0])
for f in glob.glob(str(d / 'results/group?-hivis-attempt*.jsonl')):
    for line in open(f):
        rec = json.loads(line); rid = rec['response']['request_id']
        if rid not in grams: continue
        g, turn = grams[rid]; phase = 'early' if turn <= 7 else 'late'
        out = rec['response']['output_token_ids']; pos = 0; seen = set()
        for c in rec['cycles']:
            committed = c['committed_token_ids']; n = c.get('accepted_committed', 0)
            for j in range(len(committed)):
                i = pos + j; key = tuple(out[i-2:i+1]) if i >= 2 else None
                cat = 'prompt' if key in g else ('self' if key in seen else 'novel')
                if i >= 3: seen.add(tuple(out[i-3:i]))
                k = (phase, cat); counts[k][0] += (1 <= j <= n); counts[k][1] += 1
            pos += len(committed)
res = {}
for phase in ('early', 'late'):
    tot = sum(counts[(phase, c)][1] for c in ('prompt', 'self', 'novel'))
    res[phase] = {c: dict(share=counts[(phase, c)][1] / tot, drafted_rate=counts[(phase, c)][0] / max(1, counts[(phase, c)][1])) for c in ('prompt', 'self', 'novel')}
    print(phase, '  '.join(f"{c}: share {100*res[phase][c]['share']:4.1f}% rate {100*res[phase][c]['drafted_rate']:4.1f}%" for c in ('prompt', 'self', 'novel')), 'tokens', tot)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
