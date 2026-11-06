"""Frozen BALROG history inputs and compact paired performance measurements."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from sdbench.contracts import validate_request
from sdbench.multimodal_stage2 import replay_conditions, parse_visible_answer

METHODS = ('ar', 'hivis', 'hivis_vskip')
CONDITIONS = ('full_history', 'no_history')
COUNT_KEYS = ('cycle_count', 'verification_cycle_count', 'proposal_count',
              'proposed_path_token_count', 'accepted_committed', 'accepted_verified', 'committed_token_count')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def conditions(request, goal):
    pair = replay_conditions(validate_request(request), public_goal=goal)
    for name, value in pair.items():
        value['request_id'] += '/' + name
        pair[name] = validate_request(value)
    return pair


def canonical_request(request, image_hashes):
    value = deepcopy(validate_request(request))
    for message in value['messages']:
        if isinstance(message['content'], list):
            for block in message['content']:
                if block['type'] == 'image':
                    path = block['path']
                    if path not in image_hashes:
                        image_hashes[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    block['path'] = 'sha256:' + image_hashes[path]
    return value


def measurement(record, item, condition, method, task, lane, worker_label):
    response = record['response']
    request = item['conditions'][condition]
    if response['status'] != 'ok' or response['method'] != method:
        raise ValueError('Invalid measurement response')
    if response['request_fingerprint'] != __import__('sdbench.contracts', fromlist=['request_fingerprint']).request_fingerprint(request):
        raise ValueError('Measured request differs from frozen input')
    tokens = response['output_token_ids']
    if [t for c in record['cycles'] for t in c['committed_token_ids']] != tokens:
        raise ValueError('Committed cycle tokens differ from output')
    inp, times, metrics = response['metadata']['input'], response['timings'], response['metrics']
    if inp['input_token_count'] + request['generation']['max_new_tokens'] + 7 > 65535:
        raise ValueError('Common full-output position budget exceeded')
    parsed, parse_error = None, None
    try:
        parsed = parse_visible_answer(response['output_text'], task['allowed_actions'])
    except ValueError as exc:
        parse_error = str(exc)
    source_match = None
    if condition == 'full_history':
        source_match = tokens == item['source_output']['token_ids'] and response['stop_reason'] == item['source_output']['stop_reason']
    return dict(request_id=request['request_id'], source_request_id=item['source_request_id'],
        task_id=task['task_id'], rank=task['rank'], game=task['game'], turn=request['turn_id'],
        source_success=task['source_success'], source_termination=task['source_termination'],
        condition=condition, method=method, lane=lane, worker_label=worker_label,
        output_token_ids=tokens, output_tokens=len(tokens), stop_reason=response['stop_reason'],
        input_tokens=inp['input_token_count'], image_count=inp['image_count'], visual_tokens=inp['visual_token_count'],
        request_fingerprint=response['request_fingerprint'], comparison_fingerprint=fingerprint(response['metadata']['comparison']),
        source_output_exact=source_match, protocol_valid=parsed is not None and response['stop_reason'] == 'eos',
        final_action=None if parsed is None else parsed.final, parse_error=parse_error,
        prefill_seconds=times['prefill_seconds'], decode_seconds=times['decode_seconds'],
        total_seconds=times['total_seconds'], model_seconds=times['prefill_seconds'] + times['decode_seconds'],
        draft_seconds=metrics['draft_seconds'], verify_seconds=metrics['verify_seconds'],
        cross_turn_cache=response['metadata'].get('execution', {}).get('cross_turn_cache'),
        **{k: metrics[k] for k in COUNT_KEYS})


def compare_measurements(reference, candidate):
    conditions_match = all(reference[k] == candidate[k] for k in
        ('request_id', 'request_fingerprint', 'comparison_fingerprint', 'lane', 'condition'))
    tokens_match = reference['output_token_ids'] == candidate['output_token_ids']
    stop_match = reference['stop_reason'] == candidate['stop_reason']
    first = next((i for i, (a, b) in enumerate(zip(reference['output_token_ids'], candidate['output_token_ids'])) if a != b), None)
    return dict(request_id=reference['request_id'], reference_method=reference['method'], candidate_method=candidate['method'],
        matched=conditions_match and tokens_match and stop_match, conditions_match=conditions_match,
        tokens_match=tokens_match, stop_match=stop_match, first_token_difference=first,
        reference_tokens=reference['output_tokens'], candidate_tokens=candidate['output_tokens'])


def aggregate(rows):
    counters = Counter()
    for row in rows:
        counters.update({k: row[k] for k in COUNT_KEYS})
    times = {key: math.fsum(r[key] for r in rows) for key in
             ('prefill_seconds', 'decode_seconds', 'model_seconds', 'total_seconds')}
    tokens = sum(r['output_tokens'] for r in rows)
    return dict(tasks=len({r['task_id'] for r in rows}), responses=len(rows), output_tokens=tokens,
        timing_seconds=times, decode_counts=dict(counters),
        acceptance_rate=counters['accepted_committed'] / counters['proposed_path_token_count'] if counters['proposed_path_token_count'] else None,
        mean_accepted_length=counters['accepted_committed'] / counters['verification_cycle_count'] if counters['verification_cycle_count'] else None,
        mean_committed_length=counters['committed_token_count'] / counters['cycle_count'] if counters['cycle_count'] else None,
        model_tokens_per_second=tokens / times['model_seconds'] if times['model_seconds'] else None,
        prefill_fraction=times['prefill_seconds'] / times['model_seconds'] if times['model_seconds'] else None,
        protocol_valid=sum(r['protocol_valid'] for r in rows),
        stop_counts=dict(Counter(r['stop_reason'] for r in rows)))


def metric_matrix(rows, conditions=CONDITIONS, methods=METHODS):
    result = {}
    for condition in conditions:
        result[condition] = {m: aggregate([r for r in rows if r['condition'] == condition and r['method'] == m]) for m in methods}
        for method in methods:
            entry = result[condition][method]
            for scope in ('prefill', 'decode', 'model', 'total'):
                seconds = entry['timing_seconds'][scope + '_seconds']
                entry[scope + '_speedup_vs_ar'] = result[condition]['ar']['timing_seconds'][scope + '_seconds'] / seconds if seconds else None
    return result
