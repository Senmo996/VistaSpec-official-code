"""Finite GPU qualification on independent development histories and synthetic long prompts."""
from copy import deepcopy
import json
from pathlib import Path


def exercise(worker, task, long_context=False):
    source = Path(task['source_episode']).parent / 'requests.jsonl'
    requests = [json.loads(line) for line in source.read_text().splitlines()][:3]
    cases = [('development', requests)]
    if long_context:
        base = deepcopy(requests[0])
        base.update(task_id='cache-synthetic-long', turn_id=0)
        base['generation']['max_new_tokens'] = 16
        # Independent synthetic capacity check: 44 repeated development images
        # and enough neutral text to exceed the formal cohort's 28,107-token max.
        observation = deepcopy(base['messages'][-1])
        messages = deepcopy(base['messages'][:1])
        for _ in range(43):
            messages.extend([deepcopy(observation), {'role': 'assistant', 'content': 'Reasoning: inspect the current observation.\nFinal: wait'}])
        messages.append(deepcopy(observation))
        messages[-1]['content'].insert(0, {'type': 'text', 'text': 'Context notes:' + ' neutral' * 30000})
        base['messages'] = messages
        cases.append(('synthetic_long', [base]))
    checks = []
    for label, sequence in cases:
        for index, original in enumerate(sequence):
            request = deepcopy(original)
            request['cache_namespace'] = 'cache_check_hot'
            request['request_id'] = 'cache-check/' + label + '/' + str(index) + '/hot'
            hot = worker.send(request)['response']
            cold_request = deepcopy(request)
            cold_request.update(cache_namespace='cache_check_cold', cache_control='reset',
                                request_id=request['request_id'] + '/reset')
            cold = worker.send(cold_request)['response']
            hs = hot['metadata']['execution']['cross_turn_cache']
            cs = cold['metadata']['execution']['cross_turn_cache']
            if hot['output_token_ids'] != cold['output_token_ids'] or hot['stop_reason'] != cold['stop_reason']:
                raise ValueError('Hot/reset cache outputs differ: ' + request['request_id'])
            if cs['target_reused_tokens'] or cs['draft_reused_tokens']:
                raise ValueError('Reset namespace reused KV')
            if index and (not hs['target_reused_tokens'] or not hs['vision_cache_hits']):
                raise ValueError('Sequential full-history request failed to reuse target/image cache')
            if index and hot['method'] != 'ar' and not hs['draft_reused_tokens']:
                raise ValueError('Sequential request failed to reuse pruned draft KV')
            if label == 'synthetic_long' and hot['metadata']['input']['input_token_count'] < 28107:
                raise ValueError('Synthetic long context does not cover formal input length')
            checks.append(dict(case=label, turn=index, method=hot['method'], matched=True,
                input_tokens=hot['metadata']['input']['input_token_count'],
                image_count=hot['metadata']['input']['image_count'], output_tokens=len(hot['output_token_ids']),
                hot_cache=hs, reset_cache=cs, hot_timings=hot['timings'], reset_timings=cold['timings']))
            if label == 'synthetic_long' and index == 0:
                following = deepcopy(request)
                following.update(turn_id=1)
                following['messages'].extend([{'role': 'assistant', 'content': hot['output_text']}, deepcopy(observation)])
                # Append once: the iterator then validates warm long-context reuse.
                sequence.append(following)
    return checks
