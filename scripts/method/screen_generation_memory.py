"""Offline screening on Gemma 4 12B BALROG trajectories (all tasks solved, no looping replies):
how much could a copy branch drawn from the drafter-side *generation memory* add to EAGLE-3 / DFlash,
and does an observation-image key retrieve better memory entries than recency or text keys?

prepare --run-type debug     archive a run and start it in tmux (CPU only, no model calls)
execute --run-dir DIR        run the analysis (called by the launcher)

Agent frameworks strip the reasoning from past replies, so the prompt history holds only past actions.
The decoder, however, generated those full replies. The generation memory keeps every full output of
earlier turns (same task) and, in the 'cross' variants, of earlier tasks of the same game. For turn t
only turns < t of the same task and tasks with a lower rank are visible (no future information).

Input: the with-image condition of the frozen BALROG image-ablation replay (1051 turns, 100 tasks).
The AR outputs give the memory; EAGLE-3 and DFlash records give the outputs to predict and the
per-cycle drafter traces for the hybrid estimate. Orders:
  recent   same-task memory, most recent turn first
  text     same-task memory ordered by user-text similarity to the current turn
  visual   same-task memory ordered by observation-image similarity
  visual+cross   same-task memory, then earlier tasks of the same game, all ordered by image similarity
  text+cross     the same with the text key
  prompt   only the current request text, no memory (prompt lookup)
'hybrid' takes per cycle the longer of the drafter acceptance (from its trace) and the copy acceptance.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from scripts.method.screen_copy_sources import image_similarity, lcp, hivis_profile as drafter_profile, text_similarity

SOURCE = ROOT / 'outputs/experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc'
TOKENIZER = ROOT / 'models/gemma-4-12B-it'
METHODS = ('eagle3', 'dflash')
ORDERS = ('prompt', 'recent', 'text', 'visual', 'text+cross', 'visual+cross')
COPY_LEN = 8
KS = (8, 6, 4, 3, 2, 1)
TIE_MATCH = 3
CROSS_LIMIT = 40  # earlier-task entries kept per turn after ranking (bounded memory scan)
REQ = re.compile(r':(?P<task>[^:]+):(?P<turn>\d+)/with_image$')


class Index:
    """k-gram -> first position, for one token sequence."""
    def __init__(self, ids):
        self.ids, self.grams = ids, {}
        for k in KS:
            table = {}
            for pos in range(len(ids) - k):
                table.setdefault(tuple(ids[pos:pos + k]), pos)
            self.grams[k] = table

    def match(self, prefix):
        for k in KS:
            if len(prefix) >= k:
                pos = self.grams[k].get(tuple(prefix[-k:]))
                if pos is not None:
                    return k, self.ids[pos + k:pos + k + COPY_LEN]
        return 0, []


def propose(prefix, indexes):
    if not indexes:
        return []
    if not prefix:
        return indexes[0].ids[:COPY_LEN]
    best = None
    for rank, index in enumerate(indexes):
        k, cont = index.match(prefix)
        if k and cont:
            key = (min(k, TIE_MATCH), -rank)
            if best is None or key > best[0]:
                best = (key, cont)
            if k >= TIE_MATCH:
                break  # later sources cannot beat a capped match at a better rank
    return best[1] if best else []


def simulate(out, indexes, h=None):
    p = 1 if h is not None else 0
    cycles = accepted = 0
    while p < len(out):
        a = lcp(propose(out[:p], indexes), out[p:])
        if h is not None and p < len(h):
            a = max(a, h[p])
        a = min(a, len(out) - p - 1)
        cycles += 1
        accepted += a
        p += a + 1
    return cycles, accepted


def user_parts(request):
    user = [m for m in request['messages'] if m['role'] == 'user'][-1]
    text = ' '.join(b.get('text', '') for b in user['content'] if b.get('type') == 'text')
    image = next((b.get('path') for b in user['content'] if b.get('type') == 'image'), None)
    return text, image


def load(method):
    rows = {}
    for path in sorted((SOURCE / 'results').glob(f'group*-{method}-attempt*.jsonl')):
        for line in path.open():
            r = json.loads(line)
            req = r['response']['request']
            m = REQ.search(req['request_id'])
            if m is None or r['response'].get('status') != 'ok':
                continue
            rows[(m['task'], int(m['turn']))] = r
    return rows


def analyze(out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    ar = load('ar')
    tasks = sorted({t for t, _ in ar})
    rank = {t: i for i, t in enumerate(tasks)}
    game = {t: '-'.join(t.split('-')[:2]) for t in tasks}
    info = {}
    for key, r in ar.items():
        text, image = user_parts(r['response']['request'])
        info[key] = dict(text=text, image=image, index=Index(r['response']['output_token_ids']))
    rows, totals = [], defaultdict(lambda: defaultdict(float))
    for method in METHODS:
        for (task, turn), r in sorted(load(method).items()):
            cur = info.get((task, turn))
            if cur is None or cur['image'] is None:
                continue
            output = r['response']['output_token_ids']
            if len(output) < 2:
                continue
            same = [k for k in info if k[0] == task and k[1] < turn]
            cross = [k for k in info if game[k[0]] == game[task] and rank[k[0]] < rank[task]]
            vis = lambda k: -image_similarity(info[k]['image'], cur['image'])
            txt = lambda k: -text_similarity(info[k]['text'], cur['text'])
            orders = {
                'prompt': [Index(tok.encode(cur['text'], add_special_tokens=False))],
                'recent': [info[k]['index'] for k in sorted(same, key=lambda k: -k[1])],
                'text': [info[k]['index'] for k in sorted(same, key=lambda k: (txt(k), -k[1]))],
                'visual': [info[k]['index'] for k in sorted(same, key=lambda k: (vis(k), -k[1]))],
                'text+cross': [info[k]['index'] for k in sorted(same, key=lambda k: (txt(k), -k[1]))]
                              + [info[k]['index'] for k in sorted(cross, key=txt)[:CROSS_LIMIT]],
                'visual+cross': [info[k]['index'] for k in sorted(same, key=lambda k: (vis(k), -k[1]))]
                                + [info[k]['index'] for k in sorted(cross, key=vis)[:CROSS_LIMIT]],
            }
            h = drafter_profile(r, len(output))
            m = r['response']['metrics']
            row = dict(method=method, task_id=task, turn=turn, output_tokens=len(output), memory_turns=len(same),
                       drafter=dict(cycles=m['verification_cycle_count'], accepted=m['accepted_committed']))
            for kind, indexes in orders.items():
                c, a = simulate(output, indexes)
                hc, ha = simulate(output, indexes, h)
                row[kind] = dict(copy_cycles=c, copy_accepted=a, hybrid_cycles=hc, hybrid_accepted=ha)
            rows.append(row)
            for stratum in ('all', 'first_turn' if turn == 0 else 'later_turns'):
                t = totals[(method, stratum)]
                t['replies'] += 1
                t['output_tokens'] += len(output)
                t['drafter_cycles'] += row['drafter']['cycles']
                t['drafter_accepted'] += row['drafter']['accepted']
                for kind in orders:
                    for f in ('copy_cycles', 'copy_accepted', 'hybrid_cycles', 'hybrid_accepted'):
                        t[f'{kind}/{f}'] += row[kind][f]
    summary = {}
    for (method, stratum), t in sorted(totals.items()):
        s = dict(replies=int(t['replies']), output_tokens=int(t['output_tokens']),
                 drafter_accepted_length=t['drafter_accepted'] / t['drafter_cycles'])
        for kind in ORDERS:
            s[kind] = dict(copy_accepted_length=t[f'{kind}/copy_accepted'] / t[f'{kind}/copy_cycles'],
                           hybrid_accepted_length=t[f'{kind}/hybrid_accepted'] / t[f'{kind}/hybrid_cycles'],
                           hybrid_cycle_reduction=1 - t[f'{kind}/hybrid_cycles'] / t['drafter_cycles'])
        summary[f'{method}/{stratum}'] = s
    res = directory(out / 'results', '# results\n\n[per-reply.jsonl](per-reply.jsonl) holds every simulated reply; '
                    '[screen.json](screen.json) aggregates by drafter and turn stratum. No subdirectories.')
    with (res / 'per-reply.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    write(res / 'screen.json', dict(settings=dict(copy_len=COPY_LEN, ks=KS, tie_match=TIE_MATCH, cross_limit=CROSS_LIMIT,
                                                   orders=ORDERS), summary=summary), exclusive=True)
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
    out, run = archive(run_type, 'screen-generation-memory', 'profile')
    run.update(purpose='Screening (CPU, no model calls) on Gemma 4 12B BALROG with-image replays: estimated gain of a copy branch '
               'drawn from the drafter-side generation memory (full past outputs incl. reasoning) for EAGLE-3 and DFlash, '
               'and whether an observation-image key retrieves better entries than recency or text keys.',
               question='Is visually keyed generation-memory drafting a promising multimodal-agent component on non-looping trajectories?',
               inputs=str(SOURCE), budget=dict(gpu_count=0, model_calls=0, wall_clock_limit=None),
               acceptance='All with-image EAGLE-3 and DFlash replies simulated; summary per drafter and stratum written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'scripts/method/runs.py',
                                                                            ROOT / 'scripts/method/screen_copy_sources.py']})
    seal(out, run, [str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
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
