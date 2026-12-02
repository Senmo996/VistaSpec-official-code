"""Freeze task-disjoint calibration prompts before fitting Qwen3.5 ReTurn."""
import json
from pathlib import Path

from scripts.common.alfworld_runs import digest
from scripts.method.qwen35_feasibility import DATA, NOVEL_DATA

SOURCES = dict(DATA, osworld=NOVEL_DATA['osworld'][0])
METHODS = ('eagle3', 'dflash', 'mmflash')


def read(path):
    return json.loads(Path(path).read_text())


def keys(task):
    result = {(k, task[k]) for k in ('task_id', 'layout_sha256', 'initial_signature', 'osworld_id')
              if task.get(k)}
    if 'seed' in task:
        result.add(('game_seed', (task.get('game'), task['seed'])))
    return result


def freeze(base):
    run = read(base/'run.json')
    dev, smoke, frozen = [], [], {}
    for bench, source in SOURCES.items():
        parent = Path(run['jobs'][bench])
        task_list = read(parent/'run.json')['samples']
        excluded = set().union(*(keys(t) for t in task_list))
        manifest_path = Path(source)/'manifest.json'
        picked = []
        for t in read(manifest_path)['tasks']:
            identity = keys(t)
            if identity & excluded or t['turns'] < 13:
                continue
            picked.append(t)
            excluded |= identity
            if len(picked) == 11:
                break
        if len(picked) != 11:
            raise ValueError(f'{bench}: insufficient independent development trajectories')
        for i, task in enumerate(picked):
            path = Path(task['task_file'])
            sha = digest(path)
            if sha != task['task_file_sha256']:
                raise ValueError(f'Archived trajectory changed: {path}')
            limit = task['turns']
            turns = [min(limit-1, (2*j+1)*limit//12) for j in range(6)]
            if i == 10:
                turns = [turns[0], turns[-1]]
            rows = path.read_text().splitlines()
            for turn in turns:
                req = json.loads(rows[turn])['conditions']['full_history']
                if (req['task_id'], req['turn_id']) != (task['task_id'], turn):
                    raise ValueError(f'Task/turn mismatch: {path}, {turn}')
                row = dict(benchmark=bench, task_id=task['task_id'], turn=turn, task_file=str(path),
                           task_file_sha256=sha, split='train' if i < 8 else 'val' if i < 10 else 'smoke')
                (smoke if i == 10 else dev).append(row)
        queries = parent/'results/requests.json'
        rows = read(queries)
        if digest(queries) != run['frozen_sha256'][bench] or len(rows) != 400 or len({
                (r['task_id'], r['turn']) for r in rows}) != 400 or len({r['task_id'] for r in rows}) != 50:
            raise ValueError(f'Frozen evaluation requests changed: {queries}')
        frozen[bench] = dict(path=str(queries), sha256=digest(queries), requests=len(rows),
                             candidate_tasks=len(task_list), development_manifest=str(manifest_path),
                             development_manifest_sha256=digest(manifest_path))
    return dict(development=dev, smoke=smoke, frozen=frozen)
