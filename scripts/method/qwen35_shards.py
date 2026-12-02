"""Plan and merge cold Qwen3.5 measurements; the queue is the sole allocator."""
import json
import os
from pathlib import Path

from scripts.common.alfworld_runs import digest, directory, write
from scripts.method import runs
from scripts.method.gemma_batch_queue import merge_blocks


def read(path):
    return json.loads(path.read_text())


def prepare_shard(parent, requests, offset, pair, table, python, script):
    base = read(parent/'run.json')
    size = base['matrix']['measurement_shard_requests']
    batch = requests[offset:offset + size]
    if size < 1 or not batch:
        raise ValueError('Empty request shard')
    label = f'qwen35-{base["benchmark"]}-requests-{offset:03d}'
    dest, run = runs.archive(base['run_type'], label, 'eval')
    directory(dest/'results', '# Measurement shard\n\nFrozen requests, rotated method measurements, and progress.')
    write(dest/'results/requests.json', batch, exclusive=True)
    for key in ('matrix','plan','resources','source_hashes','environment','code_version','seed',
                'target_dflash_receipt','benchmark','smoke'):
        run[key] = base[key]
    run.update(purpose=f'Cold paired measurements for {base["benchmark"]} requests starting at global offset {offset}.',
               parent=str(parent), global_offset=offset, input_sha256=digest(dest/'results/requests.json'),
               gpu_indices=list(pair), gpu_uuids=[table[g]['uuid'] for g in pair],
               budget=dict(requests=len(batch), measurements=len(batch)*len(base['matrix']['methods']),
                           gpu_count=2, retries=0, wall_clock_limit=None))
    write(dest/'placement.json', dict(gpu_indices=run['gpu_indices'], gpu_uuids=run['gpu_uuids']), exclusive=True)
    runs.seal(dest, run, [python, '-B', '-u', script, 'measure', '--run-dir', dest])
    return dest, run


def finalize(parent, requests, assignments):
    base = read(parent/'run.json')
    methods = list(base['matrix']['methods'])
    blocks, peaks = [], []
    for offset, dest in sorted(assignments.items()):
        meta = read(dest/'run.json')
        if (meta['parent'] != str(parent) or meta['global_offset'] != offset
                or meta['run_type'] != base['run_type'] or meta['matrix'] != base['matrix']
                or meta['source_hashes'] != base['source_hashes']
                or digest(dest/'results/requests.json') != meta['input_sha256']):
            raise ValueError(f'Shard provenance mismatch: {dest}')
        qs = read(dest/'results/requests.json')
        if qs != requests[offset:offset+len(qs)]:
            raise ValueError(f'Frozen slice mismatch: {dest}')
        with (dest/'results/measurements.jsonl').open() as f:
            rows = [json.loads(line) for line in f]
        blocks.append((qs, rows, {k:meta[k] for k in ('run_tag','gpu_indices','gpu_uuids','global_offset')}))
        peaks.append(read(dest/'results/main-table.json')['peak_gpu_bytes'])
    merged, metrics = merge_blocks(requests, blocks, methods)
    if len(requests) != base['budget']['requests'] or len(merged) != base['budget']['measurements']:
        raise ValueError('Merged benchmark does not meet the frozen budget')
    results = parent/'results'
    tmp = results/'measurements.pending.jsonl'
    if (results/'main-table.json').exists() or (results/'measurements.jsonl').exists():
        raise FileExistsError(f'Measurement outputs already exist: {results}')
    with tmp.open('x') as f:
        for row in merged:
            f.write(json.dumps(row)+'\n')
    os.link(tmp, results/'measurements.jsonl')
    tmp.unlink()
    table = dict(run_type=base['run_type'], run_tag=parent.name, metrics=metrics, dtype='float32',
                 enable_thinking=base['matrix']['enable_thinking'], raw_results='measurements.jsonl',
                 shards='measurement-shards.json', peak_gpu_bytes=[max(values) for values in zip(*peaks)])
    write(results/'main-table.json', table, exclusive=True)
    return table
