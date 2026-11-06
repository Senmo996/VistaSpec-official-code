#!/usr/bin/env python3
"""Freeze existing Qwen trajectories for full-history/no-history paired evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.stage2_history import canonical_request, conditions
from sdbench.contracts import validate_request

DEV = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866'


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, manifest = 1, None, None
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Frozen preparation source changed')
        source = Path(run['source_run'])
        development = run['development']
        if development:
            episodes = sorted((source / 'episodes').glob('*/summary.json'))
            samples = []
            for rank, path in enumerate(episodes):
                summary = json.loads(path.read_text())
                samples.append(dict(rank=rank, task_id=summary['task_id'], game=summary['game'], seed=summary['seed'], source_episode=str(path)))
            raw_files = [source / 'results/agent-live-ar.jsonl']
        else:
            queue = json.loads((source / 'queue.json').read_text())
            if run.get('selection_file'):
                if digest(run['selection_file']) != run['selection_sha256']:
                    raise ValueError('Frozen task selection changed')
                selection = json.loads(Path(run['selection_file']).read_text())
                samples = selection['tasks']
                candidates = {s['task_id']: s for s in json.loads((source / 'candidates.json').read_text())}
                if len(samples) != run['budget']['tasks'] or len({s['task_id'] for s in samples}) != len(samples):
                    raise ValueError('Missing or duplicated selected tasks')
                if any(s != candidates[s['task_id']] for s in samples):
                    raise ValueError('Selected candidate differs from original pool')
            else:
                samples = json.loads((source / 'candidates.json').read_text())[:100]
                if len(samples) != 100 or not all(s.get('source_group') == 'gemma_all_methods_success' for s in samples):
                    raise ValueError('Expected exactly the existing Gemma-success cohort, not a new Qwen success selection')
            for sample in samples:
                sample['source_episode'] = queue['outcomes'][str(sample['rank'])]['episode']
            previous = Path(json.loads((source / 'run.json').read_text())['recovery']['previous_run'])
            raw_files = sorted((previous / 'results').glob('group?.jsonl')) + sorted((source / 'results').glob('group?.jsonl'))
        chosen = {s['task_id'] for s in samples}
        responses, raw_receipts = {}, []
        import hashlib
        for path in raw_files:
            hashed = hashlib.sha256()
            with path.open('rb') as stream:
                offset = 0
                for line in stream:
                    hashed.update(line)
                    row = json.loads(line)
                    r = row['response']
                    if r.get('status') == 'ok' and r.get('request', {}).get('task_id') in chosen:
                        rid = r['request_id']
                        if rid in responses:
                            raise ValueError('Duplicate source response: ' + rid)
                        responses[rid] = dict(token_ids=r['output_token_ids'], text=r['output_text'], stop_reason=r['stop_reason'],
                            request=r['request'], input=r['metadata']['input'], source_file=str(path), byte_offset=offset,
                            raw_line_sha256=hashlib.sha256(line).hexdigest())
                    offset += len(line)
            raw_receipts.append(dict(path=str(path), sha256=hashed.hexdigest(), bytes=offset))
        data = Path(run['data_dir'])
        directory(data, '# Frozen BALROG history inputs\n\n[Manifest](manifest.json) fixes task identities, Qwen source outcomes and input hashes; [tasks/](tasks/README.md) contains pre-generation full-history and no-history requests. Source answers are scoring/audit fields outside requests, never prompts.')
        directory(data / 'tasks', '# Task inputs\n\nOne JSONL per task, one source model turn per line with two derived request conditions and source-response audit evidence. Images are referenced by immutable original paths and SHA256 in the manifest.')
        image_hashes, input_hashes, tasks, response_count = {}, {}, [], 0
        for sample in samples:
            ep = Path(sample['source_episode']).parent
            summary = json.loads((ep / 'summary.json').read_text())
            requests = list(map(json.loads, (ep / 'requests.jsonl').read_text().splitlines()))
            events = list(map(json.loads, (ep / 'events.jsonl').read_text().splitlines()))
            if len(requests) != summary['model_turns'] or len(events) != len(requests):
                raise ValueError('Incomplete source trajectory')
            if summary['termination'] in ('running', 'infrastructure_error', 'context_limit'):
                raise ValueError('Unusable non-terminal source')
            if run.get('selection_file') and (summary['success'] or summary['model_turns'] != 64
                    or summary['termination'] not in ('environment_limit', 'turn_limit')):
                raise ValueError('Selected task must be a complete natural 64-turn failure')
            if sample.get('source_evidence'):
                for evidence in sample['source_evidence'].values():
                    if digest(evidence['path']) != evidence['sha256']:
                        raise ValueError('Gemma selection evidence changed')
            selected_turns = sorted({0, len(requests) - 1}) if development else list(range(len(requests)))
            dest = data / 'tasks' / (sample['task_id'] + '.jsonl')
            source_inputs = {str(p): digest(p) for p in (ep / 'summary.json', ep / 'events.jsonl', ep / 'requests.jsonl')}
            token_total, max_input = 0, 0
            with dest.open('x') as stream:
                for turn, (request, event) in enumerate(zip(requests, events)):
                    request = validate_request(request)
                    expected = responses[request['request_id']]
                    if canonical_request(request, image_hashes) != canonical_request(expected['request'], image_hashes):
                        raise ValueError('Source response and archived prompt differ')
                    if (len(expected['token_ids']) != event['output_tokens'] or expected['text'] != event['output_text']
                            or expected['stop_reason'] != event['stop_reason'] or event['turn'] != turn):
                        raise ValueError('Source response and event differ')
                    if turn:
                        previous = requests[turn - 1]
                        expected_history = previous['messages'] + [{'role': 'assistant', 'content': events[turn - 1]['output_text']}]
                        if request['messages'][:-1] != expected_history:
                            raise ValueError('Trajectory history is not the actual preceding prefix')
                    count = expected['input']['input_token_count']
                    if count + request['generation']['max_new_tokens'] + 7 > 65535:
                        raise ValueError('Source exceeds common total context budget')
                    if turn not in selected_turns:
                        continue
                    pair = conditions(request, summary['public_goal'])
                    if turn == 0 and pair['full_history']['messages'] != pair['no_history']['messages']:
                        raise ValueError('First-turn conditions differ')
                    source_output = {k: v for k, v in expected.items() if k != 'request'}
                    stream.write(json.dumps(dict(source_request_id=request['request_id'], conditions=pair,
                        source_output=source_output, source_event=event), ensure_ascii=False) + '\n')
                    response_count += 1
                    token_total += len(expected['token_ids'])
                    max_input = max(max_input, count)
            task = dict(sample, task_file=str(dest), task_file_sha256=digest(dest), turns=len(selected_turns),
                source_model_turns=len(requests), source_success=summary['success'], source_termination=summary['termination'],
                allowed_actions=summary['metadata']['actions'], public_goal=summary['public_goal'],
                source_inputs=source_inputs, source_output_tokens=token_total, max_full_input_tokens=max_input)
            tasks.append(task)
            input_hashes.update(source_inputs)
            input_hashes[str(dest)] = task['task_file_sha256']
        manifest = dict(created_at=now(), development=development, source_run=str(source), tasks=tasks,
            task_count=len(tasks), source_turns=response_count, requests_per_method=2 * response_count,
            measured_responses_three_methods=6 * response_count,
            source_successes=sum(t['source_success'] for t in tasks),
            source_termination_counts=dict(Counter(t['source_termination'] for t in tasks)),
            selection=(selection['criterion'] if run.get('selection_file') else
                'Fixed existing Gemma-success task IDs, all Qwen outcomes retained; no Qwen success rescreening')
                if not development else 'Five independent seed4242 development tasks, first and last source turns only',
            conditions=['full_history', 'no_history'], image_hashes=image_hashes, input_hashes=input_hashes,
            raw_source_receipts=raw_receipts, no_future_information='Each request ends before the measured answer; source_output/source_event are audit fields never passed to workers',
            source_outcomes_scope='Original actual Qwen/HiViS closed-loop outcomes, not guaranteed independent AR/ViSkip outcomes')
        write(data / 'manifest.json', manifest, exclusive=True)
        append_once(data.parent / 'README.md', '- [' + data.name + '](' + data.name + '/README.md): Frozen two-condition history inputs; ' + str(len(tasks)) + ' tasks, no new model calls.')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error,
        data_dir=run['data_dir'], manifest=None if manifest is None else str(Path(run['data_dir']) / 'manifest.json'),
        task_count=None if manifest is None else manifest['task_count'], source_turns=None if manifest is None else manifest['source_turns'],
        measured_responses_three_methods=None if manifest is None else manifest['measured_responses_three_methods'],
        inference_calls=0, scope='Data/protocol validation only; original formal trajectories remain formal, no smoke measurements converted to formal.'))
    return code


def prepare(source, development, selection_file=None, start=True):
    source = DEV if development else source
    count = len(json.loads(selection_file.read_text())['tasks']) if selection_file else (5 if development else 100)
    out, run = archive('smoke', 'balrog-history-inputs-' + ('development' if development else ('failures' + str(count) if selection_file else 'gemma100')), 'data')
    run.update(purpose='Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories',
        development=development, source_run=str(source), data_dir=str(ROOT / 'outputs/data/balrog' / out.name),
        budget=dict(model_calls=0, gpu_count=0, tasks=count),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / 'scripts/multimodal_transfer/stage2_history.py',
            ROOT / 'sdbench/multimodal_stage2.py', ROOT / 'sdbench/contracts.py']})
    if selection_file:
        run.update(selection_file=str(selection_file), selection_sha256=digest(selection_file))
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    if not start:
        return out
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute'])
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--source-run', type=Path)
    p.add_argument('--development', action='store_true')
    p.add_argument('--selection-file', type=Path)
    a = p.parse_args()
    raise SystemExit(prepare(None if a.source_run is None else a.source_run.absolute(), a.development,
        a.selection_file.absolute() if a.selection_file else None) if a.action == 'prepare' else execute(a.run_dir))
