"""Draft-window runs: token sources (prompt copy / self copy / novel) and draft hit rate by phase and variant.

Run from the project root: python -B scripts/cause_analysis/analyze_window_token_sources.py OUTPUT_JSON RUN_DIR (zero model calls).
Prompt text comes from the run's frozen inputs (inputs.jsonl) or, for the BALROG run, from the experiment-two task files.
"""
import collections, json, sys
from pathlib import Path
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('models/Qwen2.5-VL-7B-Instruct')
run = Path(sys.argv[2]); meta = json.loads((run / 'run.json').read_text())
requests = {}
if (run / 'inputs.jsonl').exists():
    for line in (run / 'inputs.jsonl').open():
        rec = json.loads(line); requests[rec['item']['conditions']['full_history']['request_id']] = rec['item']['conditions']['full_history']
else:
    wanted = {(i['task_id'], i['turn']) for i in meta['items']}
    manifest = json.loads(Path(meta['manifest']).read_text())
    for t in manifest['tasks']:
        if not any(k[0] == t['task_id'] for k in wanted): continue
        for line in open(t['task_file']):
            req = json.loads(line)['conditions']['full_history']
            if (t['task_id'], req['turn_id']) in wanted: requests[req['request_id']] = req
grams = {}
for rid, req in requests.items():
    text = '\n'.join(m['content'] if isinstance(m['content'], str) else '\n'.join(b['text'] for b in m['content'] if b['type'] == 'text') for m in req['messages'])
    ids = tok(text, add_special_tokens=False)['input_ids']; grams[rid] = {tuple(ids[i:i + 3]) for i in range(len(ids) - 2)}
phase = {(i['task_id'], i['turn']): i['phase'] for i in meta['items']}
counts = collections.defaultdict(lambda: [0, 0])
for f in sorted(run.glob('results/group?-hivis*.jsonl')):
    if f.name.endswith(('measurements.jsonl', 'failures.jsonl')): continue
    variant = f.stem.split('-', 1)[1]
    for line in f.open():
        rec = json.loads(line); resp = rec['response']; rid = resp['request_id']
        if rid not in grams: continue
        req = requests[rid]; ph = phase[(req['task_id'], req['turn_id'])]
        out = resp['output_token_ids']; pos = 0; seen = set()
        for c in rec['cycles']:
            committed = c['committed_token_ids']; n = c.get('accepted_committed', 0)
            for j in range(len(committed)):
                i = pos + j; key = tuple(out[i - 2:i + 1]) if i >= 2 else None
                cat = 'prompt' if key in grams[rid] else ('self' if key in seen else 'novel')
                if i >= 3: seen.add(tuple(out[i - 3:i]))
                k = (ph, variant, cat); counts[k][0] += (1 <= j <= n); counts[k][1] += 1
            pos += len(committed)
res = {}
for ph, variant in sorted({(k[0], k[1]) for k in counts}):
    tot = sum(counts[(ph, variant, c)][1] for c in ('prompt', 'self', 'novel'))
    res[f'{ph}/{variant}'] = {c: dict(share=counts[(ph, variant, c)][1] / tot, drafted_rate=counts[(ph, variant, c)][0] / max(1, counts[(ph, variant, c)][1])) for c in ('prompt', 'self', 'novel')}
    print(f'{ph:5s} {variant:18s}', '  '.join(f"{c}: share {100*res[f'{ph}/{variant}'][c]['share']:4.1f}% hit {100*res[f'{ph}/{variant}'][c]['drafted_rate']:4.1f}%" for c in ('prompt', 'self', 'novel')), 'tokens', tot)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
