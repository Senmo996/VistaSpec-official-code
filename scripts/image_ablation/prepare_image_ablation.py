#!/usr/bin/env python3
"""Freeze with-image and text-only BALROG replay inputs; CPU only, zero model calls.

prepare [--development]   create and launch an archived data run
execute --run-dir DIR     (called by the launcher) build and verify the inputs
Run with envs/balrog-games/bin/python so legal action spaces come from the games.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.image_ablation.ablation_runs import archive, seal, launch
from scripts.image_ablation.image_ablation import CONDITIONS, METHODS, conditions

DIAGNOSIS = ROOT / 'outputs/experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907'
DEVELOPMENT_SOURCE = ROOT / 'outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21'
DEVELOPMENT_GAMES = ('babyai-goto', 'babyai-pickup', 'babyai-open', 'baba-goto')
DEVELOPMENT_TURNS = 2


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_record(path, offset, expected_sha=None):
    with open(path, 'rb') as stream:
        stream.seek(offset)
        line = stream.readline()
    if expected_sha is not None and sha256_bytes(line.rstrip(b'\n')) != expected_sha and sha256_bytes(line) != expected_sha:
        raise ValueError(f'Raw worker line changed: {path}@{offset}')
    return json.loads(line)


def find_record(path, request_id):
    """Locate a raw worker record by exact request ID; it must be unique."""
    needle = json.dumps(request_id).encode()
    hits = []
    with open(path, 'rb') as stream:
        offset = 0
        for line in stream:
            if needle in line:
                record = json.loads(line)
                if record['response']['request_id'] == request_id:
                    hits.append((offset, record))
            offset += len(line)
    if len(hits) != 1:
        raise ValueError(f'Expected one worker record for {request_id}, found {len(hits)}')
    return hits[0]


def image_hashes(request, cache):
    for message in request['messages']:
        if isinstance(message['content'], list):
            for block in message['content']:
                if block['type'] == 'image':
                    path = block['path']
                    if path not in cache:
                        cache[path] = digest(path)
                    if block.get('sha256') not in (None, cache[path]):
                        raise ValueError('Image bytes differ from the recorded request: ' + path)


def action_spaces():
    from sdbench.balrog_games import open_game
    spaces = {}
    for game in sorted({*DEVELOPMENT_GAMES, 'baba-make-win'}):
        env, _, meta = open_game(game, seed=42)
        env.close()
        spaces[game] = meta['actions']
    return spaces


def formal_sources():
    summary = json.loads((DIAGNOSIS / 'summary.json').read_text())
    if summary.get('exit_code') != 0 or not summary.get('check_passed'):
        raise ValueError('Source diagnosis run did not pass')
    tasks = [t for t in json.loads((DIAGNOSIS / 'results/tasks.json').read_text()) if t['benchmark'] == 'balrog']
    rows = [json.loads(line) for line in (DIAGNOSIS / 'results/requests.jsonl').open()]
    by_task = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row['benchmark'] == 'balrog':
            by_task[row['task_id']][row['method']][row['position']] = row
    out = []
    for task in sorted(tasks, key=lambda t: t['task_id']):
        methods = by_task[task['task_id']]
        positions = sorted(methods['ar'])
        if positions != list(range(len(positions))) or any(sorted(methods[m]) != positions for m in METHODS):
            raise ValueError('Incomplete source turns for ' + task['task_id'])
        for p in positions:
            if len({methods[m][p]['output_token_sha256'] for m in METHODS}) != 1:
                raise ValueError('Source methods disagree at ' + task['task_id'] + f' turn {p}')
        records = []
        for p in positions:
            row = methods['ar'][p]
            records.append(dict(source_file=row['source_file'], byte_offset=row['byte_offset'],
                                record=read_record(row['source_file'], row['byte_offset'], row['raw_line_sha256'])))
        out.append(dict(task_id=task['task_id'], game=task['stratum'], origin=task['origin'],
                        source_success=True, records=records))
    if len(out) != 100:
        raise ValueError(f'Expected 100 fixed BALROG tasks, found {len(out)}')
    return out, [str(DIAGNOSIS / 'results/tasks.json'), str(DIAGNOSIS / 'results/requests.jsonl')]


def development_sources():
    cohort = {t['task_id'] for t in json.loads((DIAGNOSIS / 'results/tasks.json').read_text()) if t['benchmark'] == 'balrog'}
    episodes = DEVELOPMENT_SOURCE / 'results/episodes/ar'
    out = []
    for game in DEVELOPMENT_GAMES:
        for folder in sorted(p for p in episodes.iterdir() if p.is_dir() and p.name.startswith(game + '-')):
            if folder.name in cohort:
                continue
            responses = [json.loads(line) for line in (folder / 'responses.jsonl').open()]
            if len(responses) < DEVELOPMENT_TURNS:
                continue
            records = []
            for response in responses[:DEVELOPMENT_TURNS]:
                offset, record = find_record(response['worker_output'], response['request_id'])
                records.append(dict(source_file=response['worker_output'], byte_offset=offset, record=record))
            out.append(dict(task_id=folder.name, game=game, origin='development_noncohort',
                            source_success=None, records=records))
            break
        else:
            raise ValueError('No development task for ' + game)
    return out, [str(episodes)]


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Preparation source changed: ' + name)
        spaces = action_spaces()
        sources, source_files = development_sources() if run['development'] else formal_sources()
        task_dir = directory(out / 'results/tasks', '# Frozen tasks\n\nOne JSONL per task; each line is one source turn '
                             'with both conditions and the source output tokens.')
        images, manifest_tasks, removed = {}, [], Counter()
        for rank, source in enumerate(sources):
            path = task_dir / (source['task_id'] + '.jsonl')
            with path.open('x') as stream:
                for turn, entry in enumerate(source['records']):
                    response = entry['record']['response']
                    request = response['request']
                    if request['turn_id'] != turn or request['task_id'] != source['task_id']:
                        raise ValueError('Source turn order differs for ' + source['task_id'])
                    image_hashes(request, images)
                    pair, count = conditions(request)
                    removed[source['game']] += count
                    meta = response['metadata']
                    stream.write(json.dumps(dict(
                        source_request_id=request['request_id'], turn=turn, conditions=pair, images_removed=count,
                        source_output=dict(token_ids=response['output_token_ids'], stop_reason=response['stop_reason']),
                        source_input=dict(input_tokens=meta['input_token_count'], image_count=meta['image_count'],
                                          visual_tokens=meta['visual_token_count']),
                        source_record=dict(file=entry['source_file'], byte_offset=entry['byte_offset'])),
                        allow_nan=False) + '\n')
            manifest_tasks.append(dict(task_id=source['task_id'], game=source['game'], rank=rank,
                origin=source['origin'], source_success=source['source_success'], turns=len(source['records']),
                allowed_actions=spaces[source['game']], task_file=str(path)))
        turns = sum(t['turns'] for t in manifest_tasks)
        manifest = dict(development=run['development'], task_count=len(manifest_tasks), source_turns=turns,
            conditions=list(CONDITIONS), methods=list(METHODS),
            measured_responses=turns * len(CONDITIONS) * len(METHODS),
            games=dict(Counter(t['game'] for t in manifest_tasks)), images_removed=dict(removed),
            source_files=source_files, tasks=manifest_tasks,
            input_hashes={t['task_file']: digest(t['task_file']) for t in manifest_tasks},
            image_hashes=images, created_at=now())
        write(out / 'results/manifest.json', manifest, exclusive=True)
        result = dict(manifest=str(out / 'results/manifest.json'), task_count=manifest['task_count'],
                      source_turns=turns, measured_responses=manifest['measured_responses'],
                      games=manifest['games'], images=len(images))
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, error=error, finished_at=now(), logs=run['logs'],
        model_calls=0, gpu_calls=0, **result))
    return code


def prepare(development):
    out, run = archive('smoke', 'image-ablation-data-' + ('development' if development else 'fixed100'), purpose='data')
    directory(out / 'results', '# Results\n\n[manifest.json](manifest.json) and per-task frozen inputs under tasks/.')
    sources = [Path(__file__), ROOT / 'scripts/image_ablation/image_ablation.py', ROOT / 'sdbench/contracts.py']
    run.update(development=development,
        purpose=('Development' if development else 'Fixed 100-task') + ' BALROG replay inputs with and without images; zero model calls',
        source=str(DEVELOPMENT_SOURCE if development else DIAGNOSIS),
        selection=(f'First non-cohort AR episode per game {list(DEVELOPMENT_GAMES)}, first {DEVELOPMENT_TURNS} turns'
                   if development else 'All AR source turns of the 100 experiment-one BALROG tasks where all three methods succeeded'),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in sources},
        budget=dict(model_calls=0, gpu_calls=0, network=False),
        acceptance='Every raw source line hash and image hash verified; text identical across conditions; no image left in text_only.')
    seal(out, run, [ROOT / 'envs/balrog-games/bin/python', '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.development) if args.action == 'prepare' else execute(args.run_dir))
