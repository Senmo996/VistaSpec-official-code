"""With-image versus text-only BALROG requests and paired Gemma SD measurements."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import random

from sdbench.contracts import request_fingerprint, validate_request
from sdbench.crafter_worker import normalize_worker_record

METHODS = ('ar', 'eagle3', 'dflash')
SD_METHODS = METHODS[1:]
CONDITIONS = ('with_image', 'text_only')
IMAGE_TYPES = ('image', 'image_url')
COUNT_KEYS = ('cycle_count', 'verification_cycle_count', 'proposal_count',
              'proposed_path_token_count', 'accepted_committed', 'accepted_verified', 'committed_token_count')
TIME_KEYS = ('prefill_seconds', 'decode_seconds', 'model_seconds', 'total_seconds')
MAX_CONTEXT = 65536
DRAFT_RESERVE = 7
# Exact-loop stop applied identically to both conditions and all methods (sdbench/repetition.py).
# Fixed on development outputs and experiment-one with-image outputs before any formal text-only data:
# 0 triggers on 1831 naturally finished outputs; see docs/research/balrog-image-ablation.md.
REPETITION_STOP = {'max_period': 256, 'min_repeats': 8, 'min_tokens': 256}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def text_view(request):
    """Every message's role and text, in order; images excluded."""
    view = []
    for message in request['messages']:
        content = message['content']
        texts = [content] if isinstance(content, str) else [b['text'] for b in content if b['type'] == 'text']
        view.append((message['role'], texts))
    return view


def strip_images(request):
    """Remove every image block, keeping all text and message order unchanged."""
    value = deepcopy(request)
    removed = 0
    for index, message in enumerate(value['messages']):
        if isinstance(message['content'], list):
            kept = [b for b in message['content'] if b['type'] not in IMAGE_TYPES]
            removed += len(message['content']) - len(kept)
            if not kept:
                raise ValueError(f'Message {index} would be empty without its image')
            message['content'] = kept
    return value, removed


def conditions(request):
    """Return both validated conditions; their text must be byte-identical."""
    base = validate_request(deepcopy(request))
    with_image = deepcopy(base)
    text_only, removed = strip_images(base)
    if removed == 0:
        raise ValueError('Source request has no image to remove: ' + base['request_id'])
    with_image['request_id'] += '/with_image'
    text_only['request_id'] += '/text_only'
    pair = {'with_image': validate_request(with_image), 'text_only': validate_request(text_only)}
    if text_view(pair['with_image']) != text_view(pair['text_only']):
        raise ValueError('Text changed while removing images')
    return pair, removed


def with_stop_rule(item, rule):
    """Copy of a frozen replay item whose two condition requests carry the same stop rule (None: unchanged)."""
    if rule is None:
        return item
    item = deepcopy(item)
    for condition in CONDITIONS:
        request = deepcopy(item['conditions'][condition])
        request['generation']['repetition_stop'] = dict(rule)
        item['conditions'][condition] = validate_request(request)
    return item


def measurement(record, item, condition, method, task, lane, worker_label):
    """Compact per-response row; validates that the worker answered this exact input."""
    response = record['response']
    request = item['conditions'][condition]
    if response['status'] != 'ok' or response['method'] != method:
        raise ValueError('Invalid measurement response')
    if response['request_fingerprint'] != request_fingerprint(request):
        raise ValueError('Measured request differs from frozen input')
    tokens = response['output_token_ids']
    if [t for c in record['cycles'] for t in c['committed_token_ids']] != tokens:
        raise ValueError('Committed cycle tokens differ from output')
    meta, times, metrics = response['metadata'], response['timings'], response['metrics']
    if meta['input_token_count'] + request['generation']['max_new_tokens'] + DRAFT_RESERVE > MAX_CONTEXT:
        raise ValueError('Common full-output position budget exceeded')
    if condition == 'text_only' and (meta['image_count'] or meta['visual_token_count']):
        raise ValueError('Text-only request reached the model with images')
    normalized = normalize_worker_record(record, times['total_seconds'], task['allowed_actions'])
    source_match = None
    if condition == 'with_image':
        source_match = tokens == item['source_output']['token_ids'] and \
            response['stop_reason'] == item['source_output']['stop_reason']
    model_seconds = times['prefill_seconds'] + times['decode_seconds']
    return dict(request_id=request['request_id'], source_request_id=item['source_request_id'],
        task_id=task['task_id'], rank=task['rank'], game=task['game'], turn=request['turn_id'],
        condition=condition, method=method, lane=lane, worker_label=worker_label,
        output_token_ids=tokens, output_tokens=len(tokens), stop_reason=response['stop_reason'],
        input_tokens=meta['input_token_count'], image_count=meta['image_count'],
        visual_tokens=meta['visual_token_count'],
        request_fingerprint=response['request_fingerprint'],
        comparison_fingerprint=fingerprint(meta['comparison']),
        source_output_exact=source_match,
        protocol_valid=normalized['action'] is not None and response['stop_reason'] == 'eos',
        final_action=normalized['action'],
        prefill_seconds=times['prefill_seconds'], decode_seconds=times['decode_seconds'],
        total_seconds=times['total_seconds'], model_seconds=model_seconds,
        **{k: metrics[k] for k in COUNT_KEYS})


def compare_measurements(reference, candidate):
    """Methods must agree exactly on the same frozen input and physical pair."""
    conditions_match = all(reference[k] == candidate[k] for k in
        ('request_id', 'request_fingerprint', 'comparison_fingerprint', 'lane', 'condition'))
    tokens_match = reference['output_token_ids'] == candidate['output_token_ids']
    stop_match = reference['stop_reason'] == candidate['stop_reason']
    first = next((i for i, (a, b) in enumerate(zip(reference['output_token_ids'], candidate['output_token_ids']))
                  if a != b), None)
    return dict(request_id=reference['request_id'], reference_method=reference['method'],
        candidate_method=candidate['method'], matched=conditions_match and tokens_match and stop_match,
        conditions_match=conditions_match, tokens_match=tokens_match, stop_match=stop_match,
        first_token_difference=first, reference_tokens=reference['output_tokens'],
        candidate_tokens=candidate['output_tokens'])


def analysis_turns(rows, checks, planned_turns):
    """Rows of turns measured in all six condition x method cells with exact method agreement.

    Pairing needs every cell of a turn, so one failed or disagreeing cell removes the whole turn from
    both conditions. Raw rows stay in the result files; the exclusions are returned for reporting.
    """
    cells, source_of = defaultdict(set), {}
    for r in rows:
        cells[r['source_request_id']].add((r['condition'], r['method']))
        source_of[r['request_id']] = r['source_request_id']
    full = {(c, m) for c in CONDITIONS for m in METHODS}
    incomplete = {t for t in planned_turns if cells.get(t, set()) != full}
    mismatched = {source_of[c['request_id']] for c in checks if not c['matched']}
    excluded = incomplete | mismatched
    kept = [r for r in rows if r['source_request_id'] not in excluded]
    return kept, dict(planned_turns=len(planned_turns), analysed_turns=len(set(planned_turns) - excluded),
                      excluded_turns=len(excluded & set(planned_turns)), incomplete_turns=sorted(incomplete),
                      method_mismatch_turns=sorted(mismatched))


def aggregate(rows):
    counters = Counter()
    for row in rows:
        counters.update({k: row[k] for k in COUNT_KEYS})
    times = {key: math.fsum(r[key] for r in rows) for key in TIME_KEYS}
    tokens = sum(r['output_tokens'] for r in rows)
    def ratio(a, b):
        return a / b if b else None
    return dict(tasks=len({r['task_id'] for r in rows}), responses=len(rows), output_tokens=tokens,
        input_tokens=sum(r['input_tokens'] for r in rows), visual_tokens=sum(r['visual_tokens'] for r in rows),
        timing_seconds=times, decode_counts=dict(counters),
        acceptance_rate=ratio(counters['accepted_committed'], counters['proposed_path_token_count']),
        mean_accepted_length=ratio(counters['accepted_committed'], counters['verification_cycle_count']),
        mean_committed_length=ratio(counters['committed_token_count'], counters['cycle_count']),
        model_tokens_per_second=ratio(tokens, times['model_seconds']),
        prefill_fraction=ratio(times['prefill_seconds'], times['model_seconds']),
        protocol_valid=sum(r['protocol_valid'] for r in rows),
        stop_counts=dict(Counter(r['stop_reason'] for r in rows)))


def metric_matrix(rows):
    result = {}
    for condition in CONDITIONS:
        result[condition] = {m: aggregate([r for r in rows if r['condition'] == condition and r['method'] == m])
                             for m in METHODS}
        for method in METHODS:
            entry = result[condition][method]
            for scope in ('prefill', 'decode', 'model', 'total'):
                seconds = entry['timing_seconds'][scope + '_seconds']
                base = result[condition]['ar']['timing_seconds'][scope + '_seconds']
                entry[scope + '_speedup_vs_ar'] = base / seconds if seconds else None
    contrast = {}
    for method in SD_METHODS:
        text, image = result['text_only'][method], result['with_image'][method]
        contrast[method] = dict(
            decode_speedup_ratio=text['decode_speedup_vs_ar'] / image['decode_speedup_vs_ar'],
            model_speedup_ratio=text['model_speedup_vs_ar'] / image['model_speedup_vs_ar'],
            accepted_length_ratio=text['mean_accepted_length'] / image['mean_accepted_length'],
            acceptance_rate_difference=text['acceptance_rate'] - image['acceptance_rate'])
    result['text_vs_image'] = contrast
    return result


def _task_sums(rows):
    """Per task/condition/method sums needed for ratio-of-sums statistics."""
    sums = defaultdict(lambda: defaultdict(float))
    for r in rows:
        s = sums[(r['task_id'], r['condition'], r['method'])]
        s['decode_seconds'] += r['decode_seconds']
        s['model_seconds'] += r['model_seconds']
        s['accepted_committed'] += r['accepted_committed']
        s['verification_cycle_count'] += r['verification_cycle_count']
    return sums


def _contrast(sums, tasks, method):
    def total(condition, m, key):
        return math.fsum(sums[(t, condition, m)][key] for t in tasks)
    out = {}
    for scope in ('decode', 'model'):
        speed = {c: total(c, 'ar', scope + '_seconds') / total(c, method, scope + '_seconds') for c in CONDITIONS}
        out[scope + '_speedup_ratio'] = speed['text_only'] / speed['with_image']
    length = {c: total(c, method, 'accepted_committed') / total(c, method, 'verification_cycle_count') for c in CONDITIONS}
    out['accepted_length_ratio'] = length['text_only'] / length['with_image']
    return out


def paired_bootstrap(rows, task_games, replicates=10000, seed=20261030):
    """Resample tasks within each game; text_only/with_image ratios per SD method."""
    sums = _task_sums(rows)
    tasks = sorted(task_games)
    strata = defaultdict(list)
    for task in tasks:
        strata[task_games[task]].append(task)
    rng = random.Random(seed)
    draws = {m: defaultdict(list) for m in SD_METHODS}
    for _ in range(replicates):
        sample = [rng.choice(members) for members in strata.values() for _ in members]
        for method in SD_METHODS:
            for key, value in _contrast(sums, sample, method).items():
                draws[method][key].append(value)
    result = {}
    for method in SD_METHODS:
        point = _contrast(sums, tasks, method)
        result[method] = {}
        for key, values in draws[method].items():
            values.sort()
            low, high = values[int(0.025 * replicates)], values[int(0.975 * replicates) - 1]
            verdict = 'text_only_better' if low > 1 else 'with_image_better' if high < 1 else 'no_resolved_difference'
            result[method][key] = dict(point=point[key], ci95=[low, high], verdict=verdict)
    return dict(replicates=replicates, seed=seed, strata={g: len(v) for g, v in strata.items()},
                resampling='tasks with replacement within game; ratio of summed times/counts', methods=result)
