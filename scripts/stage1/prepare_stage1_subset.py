#!/usr/bin/env python3
"""Export fixed 200-task subsets from existing public inputs, without opening gold."""
from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
COUNT = 200
SOURCES = (
    ('swe-bench-verified', 'instance_id', 500,
     'outputs/data/swe-bench-verified/78f471bf655a-test-formal-v1'),
    ('interlv-level2', 'id', 224,
     'outputs/data/interlv-search/307187ff12ce-level2-formal-v2'),
)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def export(benchmark, id_key, expected_count, source):
    source = ROOT / source
    destination = source.with_name(source.name + '-n200-seed42-v1')
    manifest_bytes = (source / 'manifest.json').read_bytes()
    original = json.loads(manifest_bytes)
    ids = [str(value) for value in original['task_ids']]
    if len(ids) != expected_count or len(set(ids)) != expected_count:
        raise ValueError('unexpected parent task count or duplicate IDs')
    # Stable across Python versions; no question, answer, or model outcome enters selection.
    selected = set(sorted(ids, key=lambda task_id: (
        digest(f'{SEED}\0{benchmark}\0{task_id}'.encode()), task_id))[:COUNT])
    chosen_ids = [task_id for task_id in ids if task_id in selected]
    payloads, tasks = {}, []
    for filename, key in (('requests.jsonl', 'task_id'), ('tasks.jsonl', id_key)):
        raw = (source / filename).read_bytes()
        if digest(raw) != original['files'][filename]['sha256']:
            raise ValueError('parent input differs from its immutable manifest')
        records = {}
        for line in raw.splitlines(keepends=True):
            record = json.loads(line)
            task_id = str(record[key])
            if task_id in records:
                raise ValueError('duplicate input task ID')
            records[task_id] = line
        if set(records) != set(ids):
            raise ValueError('parent input IDs differ from manifest')
        payloads[filename] = b''.join(records[task_id] for task_id in chosen_ids)
        if filename == 'tasks.jsonl':
            tasks = [json.loads(records[task_id]) for task_id in chosen_ids]
    manifest = deepcopy(original)
    manifest.update(version=destination.name, task_count=COUNT, task_ids=chosen_ids,
        created_at=datetime.now().astimezone().isoformat(),
        derived_from={'manifest': str((source / 'manifest.json').relative_to(ROOT)),
                      'sha256': digest(manifest_bytes), 'task_count': expected_count},
        selection={**original['selection'], 'method': 'seeded-sha256-rank-without-replacement',
                   'parent_selection': original['selection'], 'seed': SEED,
                   'parent_task_count': expected_count, 'selected_count': COUNT,
                   'rank_key': 'SHA256(UTF-8(str(seed) + NUL + benchmark + NUL + str(task_id)))',
                   'output_order': 'parent-manifest-order', 'uses_model_outcomes': False},
        preparation={'command': 'python3 -B scripts/stage1/prepare_stage1_subset.py',
                     'script_sha256': digest(Path(__file__).read_bytes()),
                     'model_calls': 0, 'gpu_count': 0, 'network': False},
        files={name: {'sha256': digest(raw), 'bytes': len(raw)} for name, raw in payloads.items()},
        scoring_reference={'path': str((source / 'private/scoring.jsonl').relative_to(ROOT)),
                           **original['files']['private/scoring.jsonl'],
                           'selection': 'join by selected task_ids; evaluation only; not opened during export'})
    if benchmark == 'swe-bench-verified':
        manifest['repo_counts'] = dict(sorted(Counter(task['repo'] for task in tasks).items()))
        manifest['repo_version_counts'] = [
            {'repo': repo, 'version': version, 'count': count}
            for (repo, version), count in sorted(Counter(
                (task['repo'], task['version']) for task in tasks).items())]
    destination.mkdir(exist_ok=False)
    for name, payload in payloads.items():
        path = destination / name
        with path.open('xb') as stream:
            stream.write(payload)
        path.chmod(0o400 if name == 'requests.jsonl' else 0o444)
    (destination / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (destination / 'manifest.json').chmod(0o444)
    (destination / 'README.md').write_text(
        '# Fixed 200-task formal subset\n\n'
        'Seed 42; rank unique IDs by SHA256 and take 200 without replacement, preserving parent order. '
        'All decoding methods use this same task list. No subdirectories.\n\n'
        '- [manifest.json](manifest.json): selected IDs, selection algorithm, source and content hashes.\n'
        '- [requests.jsonl](requests.jsonl): question-only model inputs; do not print their contents.\n'
        '- [tasks.jsonl](tasks.jsonl): environment metadata; not model messages.\n'
        f'- [Parent export](../{source.name}/README.md): unchanged original data and separate scoring.\n\n'
        'Scoring is referenced in the manifest, not copied or opened. The parent development/resource '
        'exclusions still apply. This is a data export, not model evaluation or smoke validation. '
        'New selections require a new version.\n')
    return {'benchmark': benchmark, 'task_count': COUNT, 'directory': str(destination.relative_to(ROOT))}


if __name__ == '__main__':
    # Refuse before any writes if either immutable destination already exists.
    for _, _, _, source in SOURCES:
        path = ROOT / source
        if path.with_name(path.name + '-n200-seed42-v1').exists():
            raise FileExistsError('subset export already exists')
    for specification in SOURCES:
        print(json.dumps(export(*specification)))
