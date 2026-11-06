"""Sokoban late turns with past images removed from the request (text history and the current image kept).

prepare --run-type smoke|formal   freeze inputs, archive a run and start it in tmux
execute --run-dir DIR             run all GPU-pair lanes and summarize (called by the launcher)

Same 40 tasks and late turns (28-31) as the Sokoban draft-window run. Comparing with that run isolates the
effect of accumulated visual history on drafting: the HiViS drafter never sees visual tokens, but it reads
target features computed over them. Replies that stay token-identical to the full-history reply allow a
comparison with the output held fixed. Variants: AR, HiViS, HiViS with the 2k draft-only window.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis import run_draft_window_sokoban as base
from scripts.cause_analysis.run_draft_window import SOURCE_RUN, VARIANTS
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, write

FULL_HISTORY_RUN = ROOT / 'outputs/experiments/formal/agent-sd-cause-analysis/20261106-191248-draft-window-sokoban-268739'
USED = ['ar', 'hivis', 'hivis_window2048']


def strip_past_images(request):
    """Remove image blocks from every user message except the last one; keep all text."""
    request = deepcopy(request)
    users = [i for i, m in enumerate(request['messages']) if m['role'] == 'user']
    removed = 0
    for i in users[:-1]:
        content = request['messages'][i]['content']
        if isinstance(content, list):
            kept = [b for b in content if b.get('type') not in ('image', 'image_url')]
            removed += len(content) - len(kept)
            request['messages'][i]['content'] = kept or [{'type': 'text', 'text': ''}]
    request['request_id'] += '/past_images_removed'
    return request, removed


def freeze_inputs(out, run_type):
    source = json.loads((FULL_HISTORY_RUN / 'run.json').read_text())
    tasks = json.loads((FULL_HISTORY_RUN / 'tasks.json').read_text())
    if run_type == 'smoke':
        tasks = tasks[:4]
    keep = {t['task_id'] for t in tasks}
    late = {(i['task_id'], i['turn']) for i in source['items'] if i['phase'] == 'late' and i['task_id'] in keep}
    if run_type == 'smoke':
        late = {k for k in late if k[1] == 30}
    items, removed_total = [], 0
    with (out / 'inputs.jsonl').open('x') as stream:
        for line in (FULL_HISTORY_RUN / 'inputs.jsonl').open():
            rec = json.loads(line)
            if (rec['task_id'], rec['turn']) not in late:
                continue
            request, removed = strip_past_images(rec['item']['conditions']['full_history'])
            removed_total += removed
            item = dict(rec['item'], conditions={'full_history': request})
            stream.write(json.dumps(dict(task_id=rec['task_id'], turn=rec['turn'], item=item, past_images_removed=removed)) + '\n')
            items.append(dict(task_id=rec['task_id'], turn=rec['turn'], phase='late', variants=list(USED)))
    write(out / 'tasks.json', tasks, exclusive=True)
    return tasks, items, removed_total


def finalize(out, run):
    rows = [json.loads(l) for p in sorted((out / 'results').glob('group?-measurements.jsonl')) for l in p.open()]
    failures = [json.loads(l) for p in sorted((out / 'results').glob('group?-failures.jsonl')) for l in p.open()]
    full = [json.loads(l) for p in sorted((FULL_HISTORY_RUN / 'results').glob('group?-measurements.jsonl')) for l in p.open()]
    stripped, original = defaultdict(dict), defaultdict(dict)
    for r in rows:
        stripped[(r['task_id'], r['turn'])][r['variant']] = r
    for r in full:
        if r['phase'] == 'late':
            original[(r['task_id'], r['turn'])][r['variant']] = r
    lossless = {v: dict(compared=0, identical=0) for v in USED if v != 'ar'}
    for cells in stripped.values():
        for v in lossless:
            if 'ar' in cells and v in cells:
                lossless[v]['compared'] += 1
                lossless[v]['identical'] += cells[v]['output_token_ids'] == cells['ar']['output_token_ids']

    def summary(keys, table, variant):
        sel = [table[k][variant] for k in keys]
        ar = [table[k]['ar'] for k in keys]
        return dict(turns=len(sel), accepted_length=sum(r['accepted_committed'] for r in sel) / max(1, sum(r['verification_cycle_count'] for r in sel)),
                    decode_speedup=math.fsum(r['decode_seconds'] for r in ar) / math.fsum(r['decode_seconds'] for r in sel),
                    mean_input_tokens=sum(r['input_tokens'] for r in sel) / max(1, len(sel)))
    both = [k for k in stripped if all(v in stripped[k] for v in USED) and all(v in original.get(k, {}) for v in USED)]
    same = [k for k in both if stripped[k]['ar']['output_token_ids'] == original[k]['ar']['output_token_ids']]
    metrics = {}
    for name, keys in (('all', both), ('same_output', same)):
        for v in USED[1:]:
            metrics[f'{name}/full_history/{v}'] = summary(keys, original, v)
            metrics[f'{name}/past_images_removed/{v}'] = summary(keys, stripped, v)
    result = dict(completed=len(rows), planned=sum(len(i['variants']) for i in run['items']), failures=len(failures),
                  lossless=lossless, paired_turns=len(both), same_output_turns=len(same), metrics=metrics)
    write(out / 'results/comparison.json', result, exclusive=True)
    return result


def prepare(run_type):
    source = json.loads((SOURCE_RUN / 'run.json').read_text())
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    busy = {u for u, m in (l.split(', ') for l in usage.strip().splitlines()) if int(m) > 500}
    pairs = [p for p in source['gpu_pairs'] if not set(p) & busy]
    if not pairs:
        raise RuntimeError('No free GPU pair')
    out, run = archive(run_type, 'sokoban-past-images-removed' + ('-smoke' if run_type == 'smoke' else ''), 'profile')
    directory(out / 'workers', '# workers\n\nSame AR/HiViS/draft-window worker settings as the Sokoban draft-window run.')
    directory(out / 'results', '# results\n\nRaw worker traces, per-response measurements, failures and the comparison summary.')
    tasks, items, removed = freeze_inputs(out, run_type)
    for variant in USED:
        method, window = VARIANTS[variant]
        config = dict(source['workers'][method], cross_turn_cache=False)
        if window is not None:
            config['draft_attention_window'] = window
        write(out / 'workers' / (variant + '.json'), config, exclusive=True)
    paths = [Path(__file__), ROOT / 'scripts/cause_analysis/run_draft_window_sokoban.py', ROOT / 'scripts/cause_analysis/run_draft_window.py',
             ROOT / 'scripts/multimodal_transfer/stage2_history.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=('Smoke: ' if run_type == 'smoke' else '') +
               'Sokoban late turns with past images removed from the request (text history and current image kept), '
               'AR/HiViS/HiViS+2k draft window: does accumulated visual history drive the drafter decline that the window does not fix?',
               question='With the output held fixed, does removing past images restore HiViS acceptance on late Sokoban turns?',
               full_history_run=str(FULL_HISTORY_RUN), inputs=str(out / 'inputs.jsonl'), past_images_removed=removed,
               warmups=source['warmups'], gpu_pairs=pairs, task_order=[t['task_id'] for t in tasks], items=items,
               variant_orders=[USED[i % 3:] + USED[:i % 3] for i in range(len(pairs))],
               variants={k: dict(method=VARIANTS[k][0], draft_attention_window=VARIANTS[k][1]) for k in USED},
               budget=dict(gpu_count=2 * len(pairs), request_timeout=3600 if run_type == 'formal' else 1800,
                           wall_clock_limit=None, retries=0, responses=sum(len(i['variants']) for i in items)),
               failure_policy='A failed request is recorded and skipped; a lost worker skips the rest of that variant on its lane.',
               acceptance='All planned responses measured; HiViS variants identical to AR on the same request.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
               input_hashes={str(out / 'inputs.jsonl'): digest(out / 'inputs.jsonl')})
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'],
                          responses=run['budget']['responses'], gpu_pairs=len(pairs), past_images_removed=removed)))
    return 0


def execute(out):
    base.finalize = finalize  # lanes are shared with the draft-window runner; only the summary differs
    return base.execute(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
