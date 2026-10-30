#!/usr/bin/env python3
"""Freeze stage-one formal inputs without displaying benchmark text or gold."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import stat
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdbench.contracts import validate_request
from sdbench.interlv_data import (LEVEL2_ORIGINAL_SHA256, UPSTREAM_REVISION,
    missing_image_question_filter, validate_image_exclusion_policy, validate_level2)
from scripts.stage1.prepare_benchmark_data import download, run_with_deadline, sha256

SWE_DATASET = 'SWE-bench/SWE-bench_Verified'
SWE_REVISION = '78f471bf655a3137b2e8a75af1501690ec009ec3'
SWE_SOURCE = ROOT / 'outputs/data/swe-bench-verified' / f'{SWE_REVISION[:12]}-test-source-v1'
SWE_EXPORT = ROOT / 'outputs/data/swe-bench-verified' / f'{SWE_REVISION[:12]}-test-formal-v1'
INTERLV_SOURCE = ROOT / 'outputs/data/interlv-search/307187ff12ce-level2-dev-v1'
INTERLV_POLICY = ROOT / 'outputs/data/interlv-search/mkgw-exclusion-v7/manifest.json'
INTERLV_EXPORT_V1 = ROOT / 'outputs/data/interlv-search/307187ff12ce-level2-formal-v1'
INTERLV_FROZEN_SOURCE = ROOT / 'outputs/data/interlv-search/307187ff12ce-level2-source-v2'
INTERLV_EXPORT = ROOT / 'outputs/data/interlv-search/307187ff12ce-level2-formal-v2'
SWE_DEVELOPMENT = ROOT / 'outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/manifest.json'


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'invalid or missing {field}')
    return value


def _request(benchmark, task_id, content):
    return validate_request(dict(request_id=f'{benchmark}:{task_id}:0', benchmark=benchmark,
        task_id=str(task_id), turn_id=0, messages=[dict(role='user', content=content)],
        generation=dict(max_new_tokens=32768, temperature=0.0)))


def build_swe_export(rows, *, expected_count=500, development_ids=()):
    """Allowlist inputs and infrastructure; keep every remaining source field private."""
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError('unexpected SWE source task count')
    requests, tasks, scoring, seen = [], [], [], set()
    fields = ('instance_id', 'repo', 'base_commit', 'version', 'environment_setup_commit')
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('unexpected SWE row schema')
        task = {key: _text(row.get(key), key) for key in fields}
        for key in ('base_commit', 'environment_setup_commit'):
            if not re.fullmatch('[0-9a-f]{40}', task[key]):
                raise ValueError('invalid SWE commit metadata')
        task_id = task['instance_id']
        if task_id in seen or task_id in development_ids:
            raise ValueError('duplicate SWE task or development overlap')
        seen.add(task_id)
        if 'image' in row:
            task['image'] = _text(row['image'], 'image')
        requests.append(_request('swe-bench-verified', task_id,
                                 _text(row.get('problem_statement'), 'problem_statement')))
        tasks.append(task)
        scoring.append({key: value for key, value in row.items()
                        if key == 'instance_id' or key not in set(task) | {'problem_statement'}})
    requests.sort(key=lambda item: item['task_id'])
    tasks.sort(key=lambda item: item['instance_id'])
    scoring.sort(key=lambda item: item['instance_id'])
    repo_versions = Counter((task['repo'], task['version']) for task in tasks)
    return dict(requests=requests, tasks=tasks, scoring=scoring,
        repo_counts=dict(sorted(Counter(task['repo'] for task in tasks).items())),
        repo_version_counts=[dict(repo=repo, version=version, count=count)
                             for (repo, version), count in sorted(repo_versions.items())],
        selection=dict(method='all-official-verified-test-tasks-sorted-by-id',
                       source_count=len(rows), development_overlap=0))


def build_interlv_export(rows, *, expected_filter=None):
    """Reserve fixed dev 169 and apply the existing answer-independent resource rule."""
    validate_level2(rows)
    if sorted(row['id'] for row in rows) != list(range(1, 226)):
        raise ValueError('unexpected Level 2 source IDs')
    selection = missing_image_question_filter(rows)
    if expected_filter is not None and selection != expected_filter:
        raise ValueError('frozen missing-image question filter differs')
    selected_ids = set(selection['eligible_ids']) - {169}
    selected = sorted((row for row in rows if row['id'] in selected_ids), key=lambda row: row['id'])
    return dict(requests=[_request('interlv-level2', row['id'], row['question']) for row in selected],
        tasks=[dict(id=row['id']) for row in selected],
        scoring=[{key: row[key] for key in ('id', 'answer', 'entity_qid')} for row in selected],
        selection=dict(method='all-level2-holdout-after-authorized-resource-filter',
            source_count=len(rows), development_excluded_ids=[169],
            resource_excluded=selection['excluded'],
            runtime_rule=selection['runtime_rule'], indirect_dependencies_complete=False,
            level3_included=False))


def _json(path, value, mode=0o444):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    Path(path).chmod(mode)


def _jsonl(path, rows, mode=0o400):
    with Path(path).open('x', encoding='utf-8') as stream:
        os.chmod(path, mode | 0o200)
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    Path(path).chmod(mode)


def freeze_private_source(original, destination, *, expected_sha256):
    """Copy source bytes to a new inode; never chmod or hardlink a writable origin."""
    original, destination = Path(original), Path(destination)
    payload = original.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('private source hash differs before freezing')
    origin_stat = original.stat()
    destination.mkdir(parents=True, exist_ok=False)
    private = destination / 'private'
    private.mkdir(mode=0o700)
    snapshot = private / 'level2.original.json'
    with snapshot.open('xb') as stream:
        os.chmod(snapshot, 0o600)
        stream.write(payload)
    snapshot.chmod(0o400)
    if ((snapshot.stat().st_dev, snapshot.stat().st_ino) ==
            (origin_stat.st_dev, origin_stat.st_ino)):
        raise ValueError('private source snapshot must have an independent inode')
    record = dict(path=str(snapshot.relative_to(ROOT)), sha256=sha256(snapshot),
                  bytes=snapshot.stat().st_size, mode='0400')
    _validate_private_original(record)
    if sha256(original) != expected_sha256 or original.stat().st_mode != origin_stat.st_mode:
        raise ValueError('origin changed during source freezing')
    _json(destination / 'manifest.json', dict(schema_version=1, version=destination.name,
        upstream_revision=UPSTREAM_REVISION, original=record,
        origin=dict(path=str(original.relative_to(ROOT)), sha256=expected_sha256,
                    mode=f'{stat.S_IMODE(origin_stat.st_mode):04o}'),
        copy_method='independent-byte-copy', historical_origin_modified=False))
    (destination / 'README.md').write_text(
        '# Frozen InterLV Level 2 source v2\n\n'
        '[manifest.json](manifest.json) records the fixed revision, source hash, origin and permissions. '
        '[private/](private/README.md) contains an independent read-only copy of the complete original. '
        'The historical development original remains unchanged. New versions require a new directory.\n')
    (private / 'README.md').write_text(
        '# Private immutable source\n\n[level2.original.json](level2.original.json) contains the complete '
        'original question and scoring data. Directory mode 0700; source mode 0400. '
        'Do not pass this file to models or tools. No subdirectories; derived requests belong in a separate export.\n')
    return record


def _validate_private_original(record):
    if not isinstance(record, dict) or record.get('mode') != '0400':
        raise ValueError('InterLV formal export requires a declared 0400 original')
    path = ROOT / _text(record.get('path'), 'private original path')
    if (path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != 0o400
            or stat.S_IMODE(path.parent.stat().st_mode) != 0o700):
        raise ValueError('InterLV private original permissions differ')
    if sha256(path) != record.get('sha256'):
        raise ValueError('InterLV private original hash differs')


def write_export(destination, payload, *, source, dataset, version=None):
    """Create one immutable version; refusal on existing paths preserves prior runs."""
    if dataset == 'hbhalpha/InterLV-Search-Bench-Level2':
        _validate_private_original(source.get('original'))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    private = destination / 'private'
    private.mkdir(mode=0o700)
    _jsonl(destination / 'requests.jsonl', payload['requests'])
    _jsonl(destination / 'tasks.jsonl', payload['tasks'], mode=0o444)
    _jsonl(private / 'scoring.jsonl', payload['scoring'])
    files = {name: dict(sha256=sha256(destination / name), bytes=(destination / name).stat().st_size)
             for name in ('requests.jsonl', 'tasks.jsonl', 'private/scoring.jsonl')}
    manifest = dict(schema_version=1, dataset=dataset, usage='formal-evaluation-inputs',
        task_count=len(payload['requests']), task_ids=[r['task_id'] for r in payload['requests']],
        source=source, files=files, selection=payload['selection'],
        generation=dict(max_new_tokens=32768, temperature=0.0),
        max_context_tokens=65536,
        input_schema=dict(requests='sdbench.contracts.validate_request',
                          tasks=sorted(payload['tasks'][0]) if payload['tasks'] else []),
        model_input_policy='Only problem_statement/question in user messages; tasks and private are not model inputs',
        scoring_access='evaluation only; no model access or test-based tuning')
    if version is not None:
        manifest['version'] = version
    for key in ('repo_counts', 'repo_version_counts'):
        if key in payload:
            manifest[key] = payload[key]
    _json(destination / 'manifest.json', manifest)
    (destination / 'README.md').write_text(
        f'# {dataset} formal input snapshot\n\n'
        f'{manifest["task_count"]} frozen tasks. This is reusable data, not a completed model evaluation. '
        'Selection and source hashes are in [manifest.json](manifest.json).\n\n'
        '- [requests.jsonl](requests.jsonl): private question-only initial generation requests; do not print or publish contents.\n'
        '- [tasks.jsonl](tasks.jsonl): task IDs and infrastructure metadata; never append these records to model messages.\n'
        '- [private/](private/README.md): isolated scoring records; forbidden as model/tool inputs.\n\n'
        'New transformations belong in a new version; never overwrite this snapshot.\n')
    (private / 'README.md').write_text(
        '# Private evaluation records\n\n[scoring.jsonl](scoring.jsonl) contains evaluation fields only. '
        'Keep separate from inference inputs, tools and logs. Directory permissions 0700; scoring is read-only 0400. '
        'No subdirectories. New versions belong outside this directory.\n')
    return manifest


def freeze_interlv(*, reference_export=None):
    """Freeze InterLV alone, entirely offline; optionally prove v1 artifact equality."""
    original = INTERLV_SOURCE / 'private/level2.original.json'
    if sha256(original) != LEVEL2_ORIGINAL_SHA256:
        raise ValueError('InterLV private original hash differs')
    dev_manifest = json.loads((INTERLV_SOURCE / 'manifest.json').read_text())
    if dev_manifest.get('upstream_revision') != UPSTREAM_REVISION or dev_manifest['split']['dev_ids'] != [169]:
        raise ValueError('InterLV revision or development boundary differs')
    policy = json.loads(INTERLV_POLICY.read_text())['image_exclusion_policy']
    validate_image_exclusion_policy(policy)
    previous = None
    if reference_export is not None:
        reference_export = Path(reference_export)
        previous = json.loads((reference_export / 'manifest.json').read_text())
        if (previous['dataset'] != 'hbhalpha/InterLV-Search-Bench-Level2'
                or previous['source']['original']['sha256'] != LEVEL2_ORIGINAL_SHA256):
            raise ValueError('previous InterLV export identity differs')
        for name, info in previous['files'].items():
            path = reference_export / name
            if sha256(path) != info['sha256'] or path.stat().st_size != info['bytes']:
                raise ValueError('previous InterLV artifact hash differs')
    record = freeze_private_source(original, INTERLV_FROZEN_SOURCE,
                                   expected_sha256=LEVEL2_ORIGINAL_SHA256)
    interlv = build_interlv_export(json.loads((ROOT / record['path']).read_text()),
                                  expected_filter=policy['question_filter'])
    source = dict(revision=UPSTREAM_REVISION, split='level2-holdout', original=record,
        source_snapshot=dict(path=str((INTERLV_FROZEN_SOURCE / 'manifest.json').relative_to(ROOT)),
                             sha256=sha256(INTERLV_FROZEN_SOURCE / 'manifest.json'),
                             version=INTERLV_FROZEN_SOURCE.name),
        development_manifest=dict(path=str((INTERLV_SOURCE / 'manifest.json').relative_to(ROOT)),
                                  sha256=sha256(INTERLV_SOURCE / 'manifest.json')),
        resource_policy=dict(path=str(INTERLV_POLICY.relative_to(ROOT)), sha256=sha256(INTERLV_POLICY)),
        official_accuracy_eligible=False, images='reconstructed-explicit-exclusion-v7',
        retrieval_index='outputs/data/interlv-search/mkgw-qwen3-index-v2/manifest.json')
    if previous is not None:
        source['previous_export'] = dict(path=str((reference_export / 'manifest.json').relative_to(ROOT)),
                                         sha256=sha256(reference_export / 'manifest.json'))
    manifest = write_export(INTERLV_EXPORT, interlv, source=source,
        dataset='hbhalpha/InterLV-Search-Bench-Level2', version=INTERLV_EXPORT.name)
    if previous is not None:
        for name in ('requests.jsonl', 'tasks.jsonl', 'private/scoring.jsonl'):
            if (INTERLV_EXPORT / name).read_bytes() != (reference_export / name).read_bytes():
                raise ValueError('InterLV v2 artifacts differ from v1')
        if previous['selection'] != manifest['selection']:
            raise ValueError('InterLV selection changed while freezing source')
    _validate_private_original(record)
    return manifest


def prepare(run, budget, deadline):
    import pyarrow.parquet as pq

    print('stage=download-pinned-swe device=cpu gpu_count=0', flush=True)
    SWE_SOURCE.mkdir(parents=True, exist_ok=False)
    raw = SWE_SOURCE / 'private'
    raw.mkdir(mode=0o700)
    urls = {
        'source-api.json': f'https://huggingface.co/api/datasets/{SWE_DATASET}/revision/{SWE_REVISION}',
        'README.upstream.md': f'https://huggingface.co/datasets/{SWE_DATASET}/resolve/{SWE_REVISION}/README.md',
        'test.parquet': f'https://huggingface.co/datasets/{SWE_DATASET}/resolve/{SWE_REVISION}/data/test-00000-of-00001.parquet',
    }
    sources = []
    for name, url in urls.items():
        download(url, raw / name, budget, deadline)
        (raw / name).chmod(0o400)
        sources.append(dict(url=url, path=str((raw / name).relative_to(ROOT)),
                            sha256=sha256(raw / name), bytes=(raw / name).stat().st_size))
    source_api = json.loads((raw / 'source-api.json').read_text())
    if source_api.get('sha') != SWE_REVISION or source_api.get('id') != SWE_DATASET:
        raise ValueError('pinned SWE metadata identity differs')
    source = dict(dataset=SWE_DATASET, revision=SWE_REVISION, split='test', files=sources,
                  official_documentation='https://www.swebench.com/SWE-bench/')
    _json(SWE_SOURCE / 'manifest.json', source)
    (SWE_SOURCE / 'README.md').write_text(
        '# Pinned SWE-bench Verified source\n\n[manifest.json](manifest.json) records official URLs, revision and hashes. '
        '[private/](private/README.md) holds immutable upstream parquet, card and API metadata. '
        'The parquet contains gold fields and must not be given to a model. New sources require a new version.\n')
    (raw / 'README.md').write_text(
        '# Private upstream source\n\nFiles are official fixed-revision test.parquet, README.upstream.md and source-api.json. '
        'No subdirectories. The parquet contains gold patches/tests; use only the separate formal request export for inference.\n')
    rows = pq.read_table(raw / 'test.parquet').to_pylist()
    development = json.loads(SWE_DEVELOPMENT.read_text())
    swe = build_swe_export(rows, development_ids=development['task_ids'])
    source['development_manifest'] = dict(path=str(SWE_DEVELOPMENT.relative_to(ROOT)), sha256=sha256(SWE_DEVELOPMENT))
    swe_manifest = write_export(SWE_EXPORT, swe, source=source, dataset=SWE_DATASET)
    print(json.dumps(dict(stage='swe-exported', task_count=swe_manifest['task_count'],
                          metadata_path=str((SWE_EXPORT / 'tasks.jsonl').relative_to(ROOT)))), flush=True)

    interlv_manifest = freeze_interlv()
    return dict(check_conclusion='passed', exit_code=0, swe_count=swe_manifest['task_count'],
        interlv_count=interlv_manifest['task_count'], model_calls=0, gpu_count=0,
        exports=[str(SWE_EXPORT.relative_to(ROOT)), str(INTERLV_EXPORT.relative_to(ROOT))],
        manifests={str(p.relative_to(ROOT)): sha256(p) for p in
                   (SWE_EXPORT / 'manifest.json', INTERLV_EXPORT / 'manifest.json')})


def main():
    offline_interlv = sys.argv[1] == '--freeze-interlv-source'
    run_dir = Path(sys.argv[2] if offline_interlv else sys.argv[1]).resolve()
    run = json.loads((run_dir / 'run.json').read_text())
    if run['run_type'] != 'smoke' or (run_dir / 'summary.json').exists():
        raise ValueError('preparation requires a fresh smoke run')
    start = time.monotonic()
    deadline = start + min(run['budget']['max_seconds'], 180 if offline_interlv else 1800)
    transfer = multiprocessing.get_context('fork').RawValue('Q', 0)
    budget = dict(remaining=min(run['budget'].get('max_new_bytes', 0), 1024 ** 3),
                  transferred=0, transfer_counter=transfer)
    summary = dict(run_tag=run['run_tag'], run_type='smoke', log=run['log'], status=run['status'],
                   started_at=datetime.now().astimezone().isoformat())
    try:
        if offline_interlv:
            manifest = run_with_deadline(lambda: freeze_interlv(reference_export=INTERLV_EXPORT_V1), deadline)
            summary.update(check_conclusion='passed', exit_code=0, interlv_count=manifest['task_count'],
                model_calls=0, gpu_count=0, network=False, derived_files_identical_to_v1=True,
                source_mode='0400', source_path=manifest['source']['original']['path'],
                source_sha256=manifest['source']['original']['sha256'],
                export_path=str(INTERLV_EXPORT.relative_to(ROOT)),
                requests_sha256=manifest['files']['requests.jsonl']['sha256'],
                manifest_sha256=sha256(INTERLV_EXPORT / 'manifest.json'))
        else:
            summary.update(run_with_deadline(lambda: prepare(run, budget, deadline), deadline))
    except Exception as error:
        summary.update(check_conclusion='failed', exit_code=1,
                       error_type=getattr(error, 'error_type', type(error).__name__))
    summary.update(finished_at=datetime.now().astimezone().isoformat(),
                   elapsed_seconds=time.monotonic()-start, downloaded_bytes=transfer.value)
    _json(run_dir / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary['exit_code']


if __name__ == '__main__':
    sys.exit(main())
