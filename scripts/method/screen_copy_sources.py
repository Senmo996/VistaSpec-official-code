"""Offline screening: how much could a cross-turn copy branch add to HiViS drafting, and does a visual
retrieval key pick better copy sources than text-only keys?

prepare --run-type debug     archive a run and start it in tmux (CPU only, no model calls)
execute --run-dir DIR        run the analysis (called by the launcher)

Input: raw HiViS records of the late/early-turn replays of the cause analysis (BALROG 72 tasks, Sokoban
40 tasks). Each record holds the full-history request (past replies and every turn's image), the
lossless output tokens and the per-cycle HiViS trace. For each reply we simulate greedy verification of
a copy proposal drawn from past replies of the same task, under several source orderings:
  recent   all past replies, most recent first (text-only suffix retrieval, SuffixDecoding-like)
  prev     only the previous reply
  text     past replies ordered by similarity of their user text to the current user text
  visual   past replies ordered by similarity of their observation image to the current image
  visual+text  ordered by the sum of both ranks
The copy branch proposes up to COPY_LEN tokens. 'hybrid' takes, at each cycle, the longer of the HiViS
acceptance (estimated from the recorded trace) and the copy acceptance, i.e. a tree that holds both
branches. These are estimates for ranking ideas, not measured speedups.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

CAUSE = ROOT / 'outputs/experiments/formal/agent-sd-cause-analysis'
SOURCES = {'balrog': CAUSE / '20261106-141918-draft-window-late-balrog-047410',
           'sokoban': CAUSE / '20261106-191248-draft-window-sokoban-268739'}
TOKENIZER = ROOT / 'models/Qwen2.5-VL-7B-Instruct'
ORDERS = ('recent', 'prev', 'text', 'visual', 'visual+text')
COPY_LEN = 8
MAX_MATCH = 12
TIE_MATCH = 3  # sources matching at least this many suffix tokens count as equally good; rank breaks ties


def load_records(source):
    rows = {}
    for path in sorted((source / 'results').glob('group?-hivis.jsonl')):
        for line in path.open():
            r = json.loads(line)
            req = r['response']['request'] if 'request' in r['response'] else None
            req = req or r.get('request')
            if req is None or 'warmup' in req['request_id'] or r['response'].get('status') != 'ok':
                continue
            rows[(req['task_id'], req['turn_id'])] = r
    return rows


def request_of(record):
    return record['response']['request'] if 'request' in record['response'] else record['request']


def turns_of(request):
    """Pair each past user message (text, image) with the assistant reply that followed it."""
    msgs = [m for m in request['messages'] if m['role'] != 'system']
    def split(m):
        text = ' '.join(b.get('text', '') for b in m['content'] if b.get('type') == 'text') if isinstance(m['content'], list) else m['content']
        image = next((b.get('path') for b in m['content'] if b.get('type') == 'image'), None) if isinstance(m['content'], list) else None
        return text, image
    past, i = [], 0
    while i + 1 < len(msgs) and msgs[i]['role'] == 'user' and msgs[i + 1]['role'] == 'assistant':
        text, image = split(msgs[i])
        past.append(dict(text=text, image=image, reply=msgs[i + 1]['content'] if isinstance(msgs[i + 1]['content'], str)
                         else ' '.join(b.get('text', '') for b in msgs[i + 1]['content'])))
        i += 2
    current = split(msgs[-1])
    return past, dict(text=current[0], image=current[1])


_images = {}


def image_vector(path):
    if path not in _images:
        import numpy as np
        from PIL import Image
        img = Image.open(path).convert('L').resize((32, 32), Image.BILINEAR)
        _images[path] = np.asarray(img, dtype=np.float32) / 255.0
    return _images[path]


def image_similarity(a, b):
    import numpy as np
    return -float(np.abs(image_vector(a) - image_vector(b)).mean())


def text_similarity(a, b):
    x, y = set(a.split()), set(b.split())
    return len(x & y) / max(1, len(x | y))


def ordering(kind, past, current):
    n = len(past)
    recent = list(range(n - 1, -1, -1))
    if kind == 'recent':
        return recent
    if kind == 'prev':
        return recent[:1]
    text = sorted(range(n), key=lambda j: (-text_similarity(past[j]['text'], current['text']), -j))
    if kind == 'text':
        return text
    visual = sorted(range(n), key=lambda j: (-image_similarity(past[j]['image'], current['image']), -j))
    if kind == 'visual':
        return visual
    rank_t, rank_v = {j: r for r, j in enumerate(text)}, {j: r for r, j in enumerate(visual)}
    return sorted(range(n), key=lambda j: (rank_t[j] + rank_v[j], -j))


def propose(prefix, sources):
    """Longest-suffix copy proposal; among sources matching >= TIE_MATCH tokens the best-ranked wins."""
    if not sources:
        return []
    if not prefix:
        return sources[0][:COPY_LEN]
    best = None  # (capped match, -rank, continuation)
    for rank, src in enumerate(sources):
        top = min(MAX_MATCH, len(prefix))
        for k in range(top, 0, -1):
            pattern, found = prefix[-k:], None
            for pos in range(0, len(src) - k):
                if src[pos:pos + k] == pattern:
                    found = pos
                    break
            if found is not None:
                cont = src[found + k:found + k + COPY_LEN]
                key = (min(k, TIE_MATCH), -rank)
                if cont and (best is None or key > best[0]):
                    best = (key, cont)
                break
    return best[1] if best else []


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def hivis_profile(record, n):
    """Estimated HiViS acceptance if drafting started at each output position, from the recorded trace."""
    h, pos = [0] * (n + 1), 0
    for c in record['cycles']:
        accepted = len(c['accepted_token_ids'])
        committed = len(c['committed_token_ids'])
        start = pos + 1  # drafting begins after the root token at `pos`
        for off in range(accepted + 1):
            if start + off <= n:
                h[start + off] = max(0, accepted - off)
        pos += committed
    return h


def simulate(out, sources, h=None):
    p, cycles, accepted = 0, 0, 0
    if h is not None:  # the first root is produced by prefill, as in the recorded trace
        p = 1
    while p < len(out):
        copy = lcp(propose(out[:p], sources), out[p:])
        a = max(copy, h[p] if h is not None and p < len(h) else 0)
        a = min(a, len(out) - p - 1) if p + a >= len(out) else a
        cycles += 1
        accepted += a
        p += a + 1
    return cycles, accepted


def analyze(out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    per_reply, totals = [], defaultdict(lambda: defaultdict(float))
    for bench, source in SOURCES.items():
        records = load_records(source)
        phases = {}
        for p in sorted((source / 'results').glob('group?-measurements.jsonl')):
            for line in p.open():
                row = json.loads(line)
                phases[(row['task_id'], row['turn'])] = row['phase']
        for (task, turn), record in sorted(records.items()):
            req = request_of(record)
            past, current = turns_of(req)
            output = record['response']['output_token_ids']
            if not past or not output or current['image'] is None:
                continue
            reply_ids = [encode(t['reply']) for t in past]
            h = hivis_profile(record, len(output))
            trace_cycles = record['response']['metrics']['verification_cycle_count']
            trace_accepted = record['response']['metrics']['accepted_committed']
            text_out = tok.decode(output, skip_special_tokens=True).strip()
            repeat = any(text_out == t['reply'].strip() for t in past)
            row = dict(benchmark=bench, task_id=task, turn=turn, phase=phases.get((task, turn), 'unknown'),
                       output_tokens=len(output), past_turns=len(past), exact_repeat=repeat,
                       hivis=dict(cycles=trace_cycles, accepted=trace_accepted))
            for kind in ORDERS:
                order = ordering(kind, past, current)
                sources = [reply_ids[j] for j in order]
                c, a = simulate(output, sources)
                hc, ha = simulate(output, sources, h)
                row[kind] = dict(copy_cycles=c, copy_accepted=a, hybrid_cycles=hc, hybrid_accepted=ha,
                                 top_source_turn=order[0] if order else None)
            per_reply.append(row)
            for key in [(bench, row['phase'], 'all'), (bench, row['phase'], 'repeat' if repeat else 'non_repeat')]:
                t = totals[key]
                t['replies'] += 1
                t['output_tokens'] += len(output)
                t['hivis_cycles'] += trace_cycles
                t['hivis_accepted'] += trace_accepted
                for kind in ORDERS:
                    for f in ('copy_cycles', 'copy_accepted', 'hybrid_cycles', 'hybrid_accepted'):
                        t[f'{kind}/{f}'] += row[kind][f]
    summary = {}
    for (bench, phase, stratum), t in sorted(totals.items()):
        s = dict(replies=int(t['replies']), output_tokens=int(t['output_tokens']),
                 hivis_accepted_length=t['hivis_accepted'] / t['hivis_cycles'])
        for kind in ORDERS:
            s[kind] = dict(copy_accepted_length=t[f'{kind}/copy_accepted'] / t[f'{kind}/copy_cycles'],
                           hybrid_accepted_length=t[f'{kind}/hybrid_accepted'] / t[f'{kind}/hybrid_cycles'],
                           hybrid_cycle_reduction=1 - t[f'{kind}/hybrid_cycles'] / t['hivis_cycles'])
        summary[f'{bench}/{phase}/{stratum}'] = s
    res = directory(out / 'results', '# results\n\n[per-reply.jsonl](per-reply.jsonl) holds every simulated reply; '
                    '[screen.json](screen.json) aggregates by benchmark and phase. No subdirectories.')
    with (res / 'per-reply.jsonl').open('x') as f:
        for row in per_reply:
            f.write(json.dumps(row) + '\n')
    write(res / 'screen.json', dict(settings=dict(copy_len=COPY_LEN, max_match=MAX_MATCH, tie_match=TIE_MATCH, orders=ORDERS,
                                                   image_similarity='negative mean absolute difference of 32x32 grayscale',
                                                   text_similarity='word-set Jaccard of user message text'),
                                    summary=summary), exclusive=True)
    return summary


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, summary = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        summary = analyze(out)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, model_calls=0,
          screen=summary, raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type):
    out, run = archive(run_type, 'screen-copy-sources', 'profile')
    run.update(purpose='Screening (CPU, no model calls): estimated gain of a cross-turn copy branch added to HiViS drafting, '
               'and whether ordering past replies by observation-image similarity picks better copy sources than text-only keys. '
               'Replies that exactly repeat an earlier reply (agent loops) are reported separately.',
               question='Is visual-retrieval copy drafting a promising, multimodal-specific component worth implementing?',
               inputs={k: str(v) for k, v in SOURCES.items()}, budget=dict(gpu_count=0, model_calls=0, wall_clock_limit=None),
               acceptance='All replies of both source runs simulated; summary per benchmark and phase written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'scripts/method/runs.py']})
    seal(out, run, [str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug', 'smoke'], default='debug')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
