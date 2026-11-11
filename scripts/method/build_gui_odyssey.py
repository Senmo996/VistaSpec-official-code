"""Build frozen long-horizon GUI-agent requests from GUI-Odyssey (offline mobile GUI episodes).

prepare [--run-type debug|formal] [--eval N] [--calibration M]   archive a run and start it in tmux
execute --run-dir DIR                                           select, download screenshots, freeze requests

Selection: episodes with at least MIN_STEPS steps (the long tail of the dataset), stratified by category,
fixed seed; evaluation and calibration episodes are disjoint. Only their screenshots are downloaded (the
repository stores them in 100 shard folders, so the file list is fetched once to map names to paths) and they are
fetched in parallel (Hugging Face through the proxy, mirror as fallback), each verified against the pinned size and SHA-256.

Request format, one per measured step: a system prompt describing the phone, the normalized [0, 1000]
coordinate system and the action space; then, for every earlier step, the task with that step's
screenshot followed by an assistant message holding the annotated action as a final line; then the task
with the current screenshot. The measured reply is generated greedily by the target with a visible
explanation and a final action, as in the BALROG and Sokoban experiments. Measured steps: the four steps
before the final COMPLETE/IMPOSSIBLE step (evaluation) or steps spread over the episode (calibration).
"""
import argparse
import ast
import json
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from sdbench.multimodal_stage2 import OUTPUT_INSTRUCTION

REPO = 'OpenGVLab/GUI-Odyssey'
MIN_STEPS = 30
SEED = 20261108
MAX_NEW_TOKENS = 2048
SYSTEM = (
    'You are an agent operating an Android phone to complete the user\'s task. At every step you see the task and the '
    'current screenshot, and you choose exactly one action. Screen coordinates are normalized to [0, 1000] on both axes, '
    'x from the left edge and y from the top edge. Available actions:\n'
    'CLICK(x, y): tap the point.\nLONG_PRESS(x, y): press and hold the point.\n'
    'SCROLL(direction): swipe the screen; direction is up, down, left or right.\nTYPE(text): enter the text.\n'
    'HOME: go to the home screen.\nBACK: go back.\nRECENT: show recent apps.\n'
    'COMPLETE: the task is finished.\nIMPOSSIBLE: the task cannot be completed.\n'
    'Your earlier actions in this episode are shown after their screenshots.\n\n') + OUTPUT_INSTRUCTION


def steps_of(episode):
    s = episode['steps']
    return s if isinstance(s, list) else ast.literal_eval(s)


def action_text(step):
    """Render an annotated GUI-Odyssey action in the prompt's action syntax."""
    a, info = step['action'], step['info']
    keys = {'KEY_HOME': 'HOME', 'KEY_BACK': 'BACK', 'KEY_APPSELECT': 'RECENT'}
    if a == 'CLICK' and isinstance(info, str):  # system keys are recorded as clicks on a key name
        if info not in keys:
            raise ValueError(f'unknown key {info}')
        return keys[info]
    if a == 'INCOMPLETE':
        return 'IMPOSSIBLE'
    if a in ('CLICK', 'LONG_PRESS'):
        (x, y), _ = info
        return f'{a}({int(x)}, {int(y)})'
    if a == 'SCROLL':
        (x0, y0), (x1, y1) = info
        dx, dy = x1 - x0, y1 - y0
        direction = ('left' if dx < 0 else 'right') if abs(dx) > abs(dy) else ('up' if dy < 0 else 'down')
        return f'SCROLL({direction})'
    if a == 'TEXT':
        return f'TYPE({info})'
    if a in ('HOME', 'BACK', 'RECENT', 'COMPLETE', 'IMPOSSIBLE'):
        return a
    raise ValueError(f'unknown action {a}')


def user_block(instruction, image, step):
    return {'role': 'user', 'content': [{'type': 'text', 'text': f'Task: {instruction}\nStep {step} screenshot:'},
                                        {'type': 'image', 'path': str(image)}]}


def requests_for(episode, shots, turns):
    steps = steps_of(episode)
    out = []
    for turn in turns:
        messages = [{'role': 'system', 'content': SYSTEM}]
        for k in range(turn):
            messages.append(user_block(episode['instruction'], shots[steps[k]['screenshot']], k))
            messages.append({'role': 'assistant', 'content': f'<|FINAL|>{action_text(steps[k])}<|END|>'})
        messages.append(user_block(episode['instruction'], shots[steps[turn]['screenshot']], turn))
        out.append(dict(request_id=f"gui-odyssey/{episode['episode_id']}/turn-{turn:03d}", benchmark='gui-odyssey',
                        task_id=f"gui-odyssey-{episode['episode_id']}", turn_id=turn, messages=messages,
                        generation=dict(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, repetition_penalty=1.0),
                        reference_action=action_text(steps[turn])))
    return out


def select(episodes, n_eval, n_cal):
    long = sorted((e for e in episodes if int(e['step_length']) >= MIN_STEPS), key=lambda e: e['episode_id'])
    rng = random.Random(SEED)
    by_cat = {}
    for e in long:
        by_cat.setdefault(e['category'], []).append(e)
    for v in by_cat.values():
        rng.shuffle(v)
    order = []  # round-robin over categories, so small categories are represented
    while any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c]:
                order.append(by_cat[c].pop())
    return order[:n_eval], order[n_eval:n_eval + n_cal], len(long)


def build(out, run):
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi
    from scripts.method.fetch_resources import MIRROR, fetch_file
    base = Path(run['data_dir'])
    episodes = json.loads((base / 'raw' / 'all_anno.json').read_text())
    evaluation, calibration, eligible = select(episodes, run['eval'], run['calibration'])
    chosen = evaluation + calibration
    needed = {s['screenshot'] for e in chosen for s in steps_of(e)}
    api = HfApi()
    names = {}  # file name -> (repository path, pinned size and hashes)
    for f in api.list_repo_tree(REPO, repo_type='dataset', revision=run['revision'], path_in_repo='screenshots', recursive=True):
        name = f.path.rsplit('/', 1)[-1]
        if name in needed and getattr(f, 'size', None) is not None:
            names[name] = (f.path, dict(size=f.size, sha256=f.lfs.sha256 if f.lfs else None, git_oid=f.blob_id))
    missing = sorted(needed - set(names))
    if missing:
        raise ValueError(f'{len(missing)} screenshots not found upstream, e.g. {missing[:3]}')
    # Hugging Face over the proxy first (about 0.2 MB/s in total), the mirror as fallback (it throttles this
    # dataset to about 50 KB/s with resets); every file is verified against the pinned hashes.
    def one(item):
        name, (path, expected) = item
        local = base / 'raw' / path
        fetch_file([f'https://huggingface.co/datasets/{REPO}/resolve/{run["revision"]}/{path}',
                    f'{MIRROR}/datasets/{REPO}/resolve/{run["revision"]}/{path}'], local, expected)
        return name, local
    shots = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (name, local) in enumerate(pool.map(one, sorted(names.items()))):
            shots[name] = local
            if i % 200 == 0:
                write(out / 'results' / 'live.json', dict(at=now(), downloaded=i, total=len(names)))
    version = directory(base / 'derived' / run['version'], f'# {run["version"]}\n\nFrozen GUI-Odyssey agent requests built by '
                        f'[build_gui_odyssey.py](../../../../../../scripts/method/build_gui_odyssey.py) from run {out.name}: '
                        '[evaluation.jsonl](evaluation.jsonl) and [calibration.jsonl](calibration.jsonl) hold one request per measured '
                        'step; [selection.json](selection.json) lists the episodes. Screenshots stay in ../../raw/screenshots/.')
    stats = {}
    for split, group in (('evaluation', evaluation), ('calibration', calibration)):
        rows = []
        for e in group:
            L = int(e['step_length'])
            # Evaluation: the four steps before the final step; calibration: steps spread over the episode.
            turns = list(range(L - 5, L - 1)) if split == 'evaluation' else sorted({8, 16, 24, L - 2})
            rows += requests_for(e, shots, turns)
        with (version / f'{split}.jsonl').open('x') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        stats[split] = dict(episodes=len(group), requests=len(rows), steps=[int(e['step_length']) for e in group],
                            categories=sorted({e['category'] for e in group}))
    write(version / 'selection.json', dict(repo=REPO, revision=run['revision'], min_steps=MIN_STEPS, seed=SEED, eligible=eligible,
          evaluation=[e['episode_id'] for e in evaluation], calibration=[e['episode_id'] for e in calibration],
          screenshots=len(shots), built_by=out.name, built_at=now()), exclusive=True)
    return dict(eligible_long_episodes=eligible, screenshots=len(shots), derived=str(version.relative_to(ROOT)), **stats)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        result = build(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, **result))
    print(json.dumps({k: v for k, v in result.items() if k not in ('evaluation', 'calibration')}, indent=1))
    return code


def prepare(run_type, n_eval, n_cal):
    data = sorted((ROOT / 'outputs/data/gui-odyssey').glob('*/provenance.json'))
    if not data:
        raise RuntimeError('GUI-Odyssey annotations not downloaded yet (scripts/method/fetch_resources.py)')
    provenance = json.loads(data[-1].read_text())
    out, run = archive(run_type, 'build-gui-odyssey', 'data')
    directory(out / 'results', '# results\n\nlive.json tracks the screenshot download; the built requests live in outputs/data/gui-odyssey/.')
    run.update(purpose=f'Build frozen long-horizon GUI-Odyssey requests: {n_eval} evaluation and {n_cal} disjoint calibration episodes with '
               f'at least {MIN_STEPS} steps, stratified by category; download only their screenshots.',
               data_dir=str(data[-1].parent), revision=provenance['revision'], eval=n_eval, calibration=n_cal,
               version=f'v1-min{MIN_STEPS}-seed{SEED}', budget=dict(gpu_count=0, download_gb='about 2', wall_clock_limit=None),
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'sdbench/multimodal_stage2.py',
                                                                             ROOT / 'scripts/method/fetch_resources.py']})
    seal(out, run, ['env', 'HF_HUB_OFFLINE=0', str(ROOT / 'envs/gemma/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug', 'formal'], default='formal')
    parser.add_argument('--eval', type=int, default=60)
    parser.add_argument('--calibration', type=int, default=12)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.eval, args.calibration) if args.action == 'prepare' else execute(args.run_dir))
