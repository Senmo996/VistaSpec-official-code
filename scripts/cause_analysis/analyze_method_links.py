"""Pilot evidence behind each ReTurn component, from existing results only (CPU, zero model calls).

prepare --run-type formal|debug   archive an analysis run and start it in tmux
execute --run-dir DIR

Paper sections 2.3.5-2.3.7 (docs/research/agent-sd-cause-analysis.md): every method component answers one finding.
A formal run computes the parts whose sources are all formal runs; a debug run computes the part that reads
debug diagnostics, so the two kinds never mix in one summary.

formal
  turn_sources     (C1, turn-aware context) late turns of the draft-window cohorts: share of output n-grams found in
                   the system prompt plus current observation, and after adding the K most recent whole turns,
                   K = 1, 2, 4, 8, all. Shows how much of what the history offers already lies in the latest turns.
  cycle_cost       (C1, drafter cost) HiViS on the same cohorts: AR ms per token, drafting and verification ms per
                   cycle, early versus late; and by sampled turn on the whole-trajectory main-table baselines.
  position_range   (C2, position compaction) share of the drafter's position range taken by pruned image rows
                   (visual tokens plus the three rows HiViS prunes with each image), by cohort, phase and turn.
  copy_miss        (C1, why a long history hurts) per output position, from the recorded draft trees: was the target's token
                   among the drafter's proposals (hit) or not (miss; positions where the tree had no proposal are left
                   out). Positions are grouped by what the history offers for their context (the 4 preceding output
                   tokens): clean = the target's token follows that context in the two most recent turns and no other
                   token follows it anywhere in the history; stale_conflict = another token follows it only in older
                   turns; recent_conflict = another token follows it in the recent turns; novel = the pair is nowhere.
                   Also whether the drafter's first proposal at a miss is such a stale continuation. Late turns of the
                   formal context-policy run (full history, 2k window, recent 2 turns, current turn only) and, by
                   sampled turn, the whole-trajectory baselines.
  attention_shift  (C3, rectifier) calibration requests: target attention mass on past-image tokens outside the
                   two most recent turns (rectifier training signals) against the number of past images and against
                   the relative feature shift |h_full - h_no_past_images| / |h| at output positions.
debug
  gap_closing      (C2) position-compaction diagnostic 4d82aa, full drafter context: drafter top-1 with original
                   positions, with image gaps closed and with past images removed, against the gap share.
  attention_gain   (C3) visual-gate diagnostic 873ea6: the same attention mass against the top-1 gain from removing
                   past images.
"""
import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, now, write

CAUSE, METHOD_F, METHOD_D = ('outputs/experiments/formal/agent-sd-cause-analysis/', 'outputs/experiments/formal/agent-sd-method/',
                             'outputs/experiments/debug/agent-sd-method/')
FORMAL_SOURCES = {
    'balrog_window': CAUSE + '20261106-141918-draft-window-late-balrog-047410',
    'sokoban_window': CAUSE + '20261106-191248-draft-window-sokoban-268739',
    'main_balrog_sokoban': METHOD_F + '20261109-193345-method-screen-main-fee0a7',
    'main_crafter': METHOD_F + '20261109-161124-method-screen-main-13008f',
    'context_policy': METHOD_F + '20261108-012118-method-screen-final-2616c8',
    'rectifier_data': 'outputs/data/rectifier-train/qwen25-recent2/20261111-175902-rectifier-data-qwen25-7708d9',
    'rectifier_data_run': METHOD_F + '20261111-175902-rectifier-data-qwen25-7708d9',
    'calibration_games': METHOD_F + '20261109-011735-feature-offset-calibration-efa445',
    'calibration_crafter': METHOD_F + '20261108-234702-feature-offset-calibration-e09f50',
    'calibration_osworld': METHOD_F + '20261111-020008-feature-offset-calibration-8cad5b',
}
DEBUG_SOURCES = {
    'position_compaction': METHOD_D + '20261111-171347-position-compaction-qwen25-4d82aa',
    'visual_gate': METHOD_D + '20261111-163112-visual-gate-qwen25-873ea6',
}
RECENT = [1, 2, 4, 8]
NGRAMS = [3, 8]


def measurements(run):
    rows, seen = [], set()
    for f in sorted(glob.glob(str(ROOT / run / 'results/group?-measurements.jsonl'))) + glob.glob(str(ROOT / run / 'results/reused-measurements.jsonl')):
        for line in open(f):
            r = json.loads(line)
            k = (r['request_id'], r['variant'])
            if k not in seen:
                seen.add(k)
                rows.append(r)
    return rows


def spearman(x, y):
    """Rank correlation with average ranks for ties; None when either side is constant or n < 3."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r, i = [0.0] * len(v), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    if len(x) < 3:
        return None
    a, b = ranks(x), ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va, vb = sum((u - ma) ** 2 for u in a), sum((u - mb) ** 2 for u in b)
    return sum((u - ma) * (w - mb) for u, w in zip(a, b)) / (va * vb) ** 0.5 if va > 0 and vb > 0 else None


def cohort_requests(run):
    """Full-history requests of a draft-window run by request id (frozen inputs, or the BALROG task files)."""
    run = ROOT / run
    meta = json.loads((run / 'run.json').read_text())
    requests = {}
    if (run / 'inputs.jsonl').exists():
        for line in (run / 'inputs.jsonl').open():
            req = json.loads(line)['item']['conditions']['full_history']
            requests[req['request_id']] = req
    else:
        wanted = {(i['task_id'], i['turn']) for i in meta['items']}
        tasks = {t for t, _ in wanted}
        for t in json.loads(Path(meta['manifest']).read_text())['tasks']:
            if t['task_id'] in tasks:
                for line in open(t['task_file']):
                    req = json.loads(line)['conditions']['full_history']
                    if (t['task_id'], req['turn_id']) in wanted:
                        requests[req['request_id']] = req
    return requests


def turn_sources():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/Qwen2.5-VL-7B-Instruct'))
    cache = {}

    def ids(message):
        text = message['content'] if isinstance(message['content'], str) else '\n'.join(b['text'] for b in message['content'] if b['type'] == 'text')
        if text not in cache:
            cache[text] = tok(text, add_special_tokens=False)['input_ids']
        return cache[text]

    def grams(seq, n):
        return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}

    out = {}
    for name in ('balrog_window', 'sokoban_window'):
        requests = cohort_requests(FORMAL_SOURCES[name])
        scopes = ['current'] + [f'recent{k}' for k in RECENT] + ['all']
        hit = {n: defaultdict(int) for n in NGRAMS}
        total = {n: 0 for n in NGRAMS}
        count, past_turns = 0, 0
        for r in measurements(FORMAL_SOURCES[name]):
            if r['variant'] != 'ar' or r['phase'] != 'late' or r['request_id'] not in requests:
                continue
            messages = requests[r['request_id']]['messages']
            system = [m for m in messages if m['role'] == 'system']
            turns = [m for m in messages if m['role'] != 'system']  # user, assistant, ..., current user
            current, past = turns[-1], turns[:-1]
            pairs = [past[i:i + 2] for i in range(0, len(past), 2)]  # whole past turns: observation and reply
            count += 1
            past_turns += len(pairs)
            output = r['output_token_ids']
            for n in NGRAMS:
                base = set().union(*[grams(ids(m), n) for m in system + [current]])
                per_turn = [set().union(*[grams(ids(m), n) for m in pair]) for pair in pairs]
                sets = {'current': base, 'all': base.union(*per_turn) if per_turn else base}
                for k in RECENT:
                    sets[f'recent{k}'] = base.union(*per_turn[-k:]) if per_turn else base
                for i in range(n - 1, len(output)):
                    g = tuple(output[i - n + 1:i + 1])
                    total[n] += 1
                    for s in scopes:
                        hit[n][s] += g in sets[s]
        out[name] = dict(source=FORMAL_SOURCES[name], late_requests=count, mean_past_turns=past_turns / count,
                         coverage={f'{n}gram': dict(output_ngrams=total[n], share={s: hit[n][s] / total[n] for s in scopes},
                                                    of_full_history={s: hit[n][s] / hit[n]['all'] for s in scopes})
                                   for n in NGRAMS})
    return dict(note='Share of output n-grams (token n-grams ending at each output position) found in the text the scope contains; '
                'current = system prompt and current observation; recentK adds the K most recent whole turns (observation and reply); '
                'of_full_history divides by the share found with the whole history.', cohorts=out)


CONTEXT = 4
GROUPS = ('clean', 'stale_conflict', 'recent_conflict', 'old_only', 'novel')


def position_labels(cycles):
    """Per output position: ('first' | 'hit' | 'miss' | 'none', drafter's first proposal at a miss)."""
    out, prev = [], None
    for c in cycles:
        if c['proposal_kind'] != 'tree':
            return None
        if prev is None:
            out.append(('first', None))
        else:  # this cycle's root is the target's token after the previous cycle's accepted path
            tree, children = prev['tree_token_ids'], defaultdict(set)
            for row in prev['retrieve_indices']:
                for a, b in zip(row, row[1:]):
                    if b >= 0:
                        children[a].add(b)
            node = 0
            for t in prev['accepted_token_ids']:
                node = next((ch for ch in sorted(children[node]) if tree[ch] == t), None)
                if node is None:
                    return None
            proposals = sorted(children[node])  # siblings are stored in the drafter's score order
            out.append(('miss', tree[proposals[0]]) if proposals else ('none', None))
        out += [('hit', None)] * (len(c['committed_token_ids']) - 1)
        prev = c
    return out


def copy_miss():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/Qwen2.5-VL-7B-Instruct'))
    cache = {}

    def ids(message):
        text = message['content'] if isinstance(message['content'], str) else '\n'.join(b['text'] for b in message['content'] if b['type'] == 'text')
        if text not in cache:
            cache[text] = tok(text, add_special_tokens=False)['input_ids']
        return cache[text]

    def followers(messages):
        d = defaultdict(set)
        for m in messages:
            s = ids(m)
            for i in range(len(s) - CONTEXT):
                d[tuple(s[i:i + CONTEXT])].add(s[i + CONTEXT])
        return d

    def run_stats(source, variants, key):
        run = ROOT / source
        maps = {}
        for line in (run / 'inputs.jsonl').open():
            x = json.loads(line)
            bench = x['key'].split('/')[0]
            if bench == 'gui-odyssey':
                continue
            q = x['item']['conditions']['full_history']
            rest = [m for m in q['messages'] if m['role'] != 'system']
            past = rest[:-1]
            maps[q['request_id']] = (bench, x['turn'], followers([m for m in q['messages'] if m['role'] == 'system'] + [rest[-1]] + past[-4:]),
                                     followers(past[:-4]))
        stats, unreadable = defaultdict(lambda: defaultdict(int)), 0
        for f in sorted(glob.glob(str(run / 'results/group?-*.jsonl'))):
            variant = Path(f).stem.split('-', 1)[1]
            if variant not in variants:
                continue
            for line in open(f):
                rec = json.loads(line)
                rid = rec['response']['request_id']
                if rid not in maps:
                    continue
                bench, turn, recent, older = maps[rid]
                output, labels = rec['response']['output_token_ids'], position_labels(rec['cycles'])
                if labels is None or len(labels) != len(output):
                    unreadable += 1
                    continue
                g = stats[key(bench, variant, turn)]
                for i in range(CONTEXT, len(output)):
                    kind, proposal = labels[i]
                    if kind in ('first', 'none'):
                        continue
                    ctx, t = tuple(output[i - CONTEXT:i]), output[i]
                    r, a = recent.get(ctx, set()), older.get(ctx, set())
                    group = (('recent_conflict' if r - {t} else 'stale_conflict' if a - {t} else 'clean') if t in r
                             else 'old_only' if t in a else 'novel')
                    g[f'{group}/{kind}'] += 1
                    if kind == 'miss' and proposal in a and proposal not in r:
                        g[f'{group}/stale_proposal'] += 1
        out = {}
        for k, g in sorted(stats.items()):
            total = sum(g[f'{grp}/{kind}'] for grp in GROUPS for kind in ('hit', 'miss'))
            misses = sum(g[f'{grp}/miss'] for grp in GROUPS)
            row = dict(positions=total, miss_rate=misses / total, stale_proposals_among_misses=sum(g[f'{grp}/stale_proposal'] for grp in GROUPS) / max(misses, 1))
            for grp in GROUPS:
                n = g[f'{grp}/hit'] + g[f'{grp}/miss']
                row[grp] = dict(share=n / total, miss_rate=g[f'{grp}/miss'] / n if n else None)
            out['/'.join(map(str, k))] = row
        return out, unreadable

    late, bad1 = run_stats(FORMAL_SOURCES['context_policy'], {'hivis', 'window2k', 'recent2', 'current'}, lambda b, v, t: (b, v))
    by_turn = {}
    bad2 = 0
    for name in ('main_balrog_sokoban', 'main_crafter'):
        part, bad = run_stats(FORMAL_SOURCES[name], {'hivis'}, lambda b, v, t: (b, f'{t:03d}'))
        by_turn.update(part)
        bad2 += bad
    return dict(note=f'Context = the {CONTEXT} preceding output tokens; recent = system prompt, current observation and the two most recent whole turns; '
                'older = every earlier turn. A miss is an output position where the draft tree had proposals and none matched the target; '
                'positions without a proposal (tree leaf) and the first token of a reply are left out. Variants of the context-policy run: '
                'hivis = full history, window2k = 2k position window, recent2 = two most recent whole turns, current = current turn only.',
                late_turns_by_context=late, full_history_by_turn=by_turn, unreadable_records=bad1 + bad2)


def cost(rows, key):
    ar = {r['request_id']: r for r in rows if r['variant'] == 'ar'}
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        a = ar.get(r['request_id'])
        if r['variant'] != 'hivis' or a is None or not r.get('verification_cycle_count'):
            continue
        g = agg[key(r)]
        for k, v in (('requests', 1), ('input_tokens', r['input_tokens']), ('cycles', r['verification_cycle_count']), ('draft', r['draft_seconds']),
                     ('verify', r['verify_seconds']), ('decode', r['decode_seconds']), ('accepted', r['accepted_committed']),
                     ('ar_decode', a['decode_seconds']), ('ar_tokens', a['output_tokens']),
                     ('pruned_rows', r['visual_tokens'] + 3 * r['image_count'])):
            g[k] += v
    out = {}
    for k, g in sorted(agg.items()):
        step = g['ar_decode'] / g['ar_tokens']
        out['/'.join(map(str, k)) if isinstance(k, tuple) else str(k)] = dict(
            requests=int(g['requests']), mean_input_tokens=g['input_tokens'] / g['requests'], ar_ms_per_token=1000 * step,
            draft_ms_per_cycle=1000 * g['draft'] / g['cycles'], verify_ms_per_cycle=1000 * g['verify'] / g['cycles'],
            draft_in_ar_steps=g['draft'] / g['cycles'] / step, cycle_in_ar_steps=g['decode'] / g['cycles'] / step,
            accepted_length=g['accepted'] / g['cycles'], decode_speedup=g['ar_decode'] / g['decode'],
            pruned_image_row_share=g['pruned_rows'] / g['input_tokens'])
    return out


def cycle_cost_and_positions():
    cohorts = {name: cost(measurements(FORMAL_SOURCES[name]), lambda r: r['phase']) for name in ('balrog_window', 'sokoban_window')}
    main = [r for name in ('main_balrog_sokoban', 'main_crafter') for r in measurements(FORMAL_SOURCES[name]) if r['benchmark'] != 'gui-odyssey']
    by_turn = cost(main, lambda r: (r['benchmark'], f"{r['turn']:03d}"))
    note = ('HiViS with the full drafter context. draft_in_ar_steps = drafting seconds per cycle / AR seconds per token. '
            'pruned_image_row_share = (visual tokens + 3 rows per image that HiViS prunes with them) / input tokens: the share of the '
            "drafter's position range that is gaps.")
    return dict(note=note, cohorts=cohorts, main_table_baselines_by_turn=by_turn)


def attention_shift():
    import torch
    data = ROOT / FORMAL_SOURCES['rectifier_data']
    signals = {}
    for line in (data / 'index.jsonl').open():
        x = json.loads(line)
        s = torch.load(data / x['file'], map_location='cpu')['signals']
        signals[(x['benchmark'], x['task_id'], x['turn'])] = dict(past_images=x['past_images'],
            alpha_image=float(s['hidden_image'].mean()), alpha_text=float(s['hidden_text'].mean()))
    rows = []
    for name in ('calibration_games', 'calibration_crafter', 'calibration_osworld'):
        for path in sorted((ROOT / FORMAL_SOURCES[name] / 'results/pairs').glob('*.pt')):
            p = torch.load(path, map_location='cpu')
            key = (p['benchmark'], p['task_id'], p['turn'])
            if key not in signals:
                continue
            full, d = p['full'].float(), p['full'].float() - p['no_past_images'].float()
            rows.append(dict(benchmark=key[0], task_id=key[1], turn=key[2], **signals[key],
                             relative_shift=float(d.norm(dim=-1).mean() / full.norm(dim=-1).mean())))
    out = {}
    for b in sorted({r['benchmark'] for r in rows}):
        own = [r for r in rows if r['benchmark'] == b]
        by_images = defaultdict(list)
        for r in own:
            by_images[r['past_images']].append(r)
        out[b] = dict(requests=len(own),
                      spearman_alpha_image_vs_relative_shift=spearman([r['alpha_image'] for r in own], [r['relative_shift'] for r in own]),
                      spearman_past_images_vs_alpha_image=spearman([r['past_images'] for r in own], [r['alpha_image'] for r in own]),
                      spearman_past_images_vs_relative_shift=spearman([r['past_images'] for r in own], [r['relative_shift'] for r in own]),
                      by_past_images=[dict(past_images=n, requests=len(v), alpha_image=sum(r['alpha_image'] for r in v) / len(v),
                                           alpha_text=sum(r['alpha_text'] for r in v) / len(v),
                                           relative_shift=sum(r['relative_shift'] for r in v) / len(v))
                                      for n, v in sorted(by_images.items())])
    return dict(note='alpha_image / alpha_text: attention mass of the last prompt row of the target on image / text tokens outside the two '
                'most recent turns, mean over layers and heads (the rectifier training signals). relative_shift: mean |h_full - '
                'h_no_past_images| / mean |h_full| over output positions (calibration pairs). Requests present in both sources.',
                requests=len(rows), benchmarks=out, per_request=rows)


def gap_closing():
    items = [json.loads(l) for l in (ROOT / DEBUG_SOURCES['position_compaction'] / 'results/per-item.jsonl').open()]
    out = {}
    for b in sorted({r['benchmark'] for r in items}):
        own = [r for r in items if r['benchmark'] == b]
        w = sum(r['scored_tokens'] for r in own)
        mean = lambda k: sum(r[k] * r['scored_tokens'] for r in own) / w
        out[b] = dict(items=len(own), scored_tokens=w, gap_share=sum(1 - r['rows'] / (r['max_position'] + 1) for r in own) / len(own),
                      top1_original_positions=mean('full_orig'), top1_image_gaps_closed=mean('full_image'), top1_past_images_removed=mean('B_full'),
                      spearman_gap_share_vs_gain=spearman([1 - r['rows'] / (r['max_position'] + 1) for r in own], [r['full_image'] - r['full_orig'] for r in own]))
    return dict(source=DEBUG_SOURCES['position_compaction'], note='Full drafter context, teacher-forced top-1 of the HiViS drafter, token weighted. '
                'gap_share = 1 - drafter rows / position range. Debug diagnostic on rectifier validation items; not a formal result.', benchmarks=out)


def attention_gain():
    items = [json.loads(l) for l in (ROOT / DEBUG_SOURCES['visual_gate'] / 'results/per-item.jsonl').open()]
    out = {}
    for b in sorted({r['benchmark'] for r in items}):
        own = [r for r in items if r['benchmark'] == b]
        out[b] = dict(items=len(own), mean_alpha_image=sum(r['alpha_hidden_image'] for r in own) / len(own),
                      spearman_alpha_image_vs_gain_from_removing_past_images=spearman([r['alpha_hidden_image'] for r in own], [r['drift'] for r in own]))
    return dict(source=DEBUG_SOURCES['visual_gate'], note='drift = drafter top-1 with past images removed minus with the full history (recent-2 drafter '
                'context), per validation item. Debug diagnostic; not a formal result.', benchmarks=out)


PARTS = {'formal': {'turn-sources': turn_sources, 'copy-miss': copy_miss, 'cycle-cost-and-positions': cycle_cost_and_positions, 'attention-shift': attention_shift},
         'debug': {'gap-closing': gap_closing, 'attention-gain': attention_gain}}


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, done = 1, None, []
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        for name, part in PARTS[run['run_type']].items():
            write(out / 'results' / (name + '.json'), part(), exclusive=True)
            done.append(name)
            print(name, 'done', flush=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, analyses_written=done,
          workload=run['workload'], raw_results=str(out / 'results')))
    return code


def prepare(run_type):
    sources = FORMAL_SOURCES if run_type == 'formal' else DEBUG_SOURCES
    for path in sources.values():
        record = ROOT / path / 'run.json'
        if record.exists() and json.loads(record.read_text())['run_type'] != run_type:
            raise ValueError(f'{path} is not a {run_type} run')
    out, run = archive(run_type, 'method-links', 'profile')
    directory(out / 'results', '# results\n\nOne JSON per analysis: ' + ', '.join(f'[{n}.json]({n}.json)' for n in PARTS[run_type])
              + '. Meaning of each: scripts/cause_analysis/analyze_method_links.py; write-up: docs/research/agent-sd-cause-analysis.md 2.3.5-2.3.7. No subdirectories.')
    run.update(purpose='Pilot evidence behind each ReTurn component from existing ' + run_type + ' results (CPU, zero model calls): '
               + ', '.join(PARTS[run_type]) + '.',
               question='Does each method component (turn-aware context, position compaction, rectifier) answer a finding of the cause analysis?',
               sources={k: str(ROOT / v) for k, v in sources.items()}, workload='existing results only; no model calls',
               seed=None, budget=dict(gpu_count=0, model_calls=0, wall_clock_limit=None, retries=0),
               acceptance='Every analysis of this run type written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'scripts/cause_analysis/runs.py']})
    seal(out, run, ['env', 'CUDA_VISIBLE_DEVICES=', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['formal', 'debug'], default='formal')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
