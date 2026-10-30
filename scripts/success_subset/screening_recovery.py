"""Restore interrupted ALFWorld observations without replaying model inference."""
from copy import deepcopy
import json
from pathlib import Path

from scripts.alfworld.alfworld_text import SYSTEM, observation_message, public_observation, signature
from sdbench.balrog_sglang import ACTION_INSTRUCTION


def rows(path):
    raw = Path(path).read_text()
    if raw and not raw.endswith('\n'):
        raise ValueError('Incomplete JSONL archive: ' + str(path))
    return [json.loads(x) for x in raw.splitlines() if x]


def restore_alfworld(source, *, sample, run, method, env, observation):
    source = Path(source).resolve()
    summary = json.loads((source / 'episode-summary.json').read_text())
    for key, value in [('task_id', sample['task_id']), ('method', method), ('seed', sample['seed']),
                       ('split', sample['split']), ('task_type', sample['task_type'])]:
        if summary.get(key) != value:
            raise ValueError('ALFWorld resume identity changed: ' + key)
    if summary['termination'] not in ('infrastructure_error', 'interrupted'):
        raise ValueError('Only interrupted ALFWorld trajectories may be restored')
    requests, responses, events = [rows(source / name) for name in ('requests.jsonl', 'responses.jsonl', 'events.jsonl')]
    pending = requests[-1]
    start = pending['turn_id']
    if not 0 <= start < run['max_turns'] or len(responses) != start or len(requests) != start + 1:
        raise ValueError('ALFWorld replay requires a complete successful prefix and one pending request')
    messages, feedback, event_index, invalid = [{'role': 'system', 'content': SYSTEM}], '', 0, 0
    for turn, request in enumerate(requests):
        messages.append(observation_message(observation, feedback))
        if (request['turn_id'] != turn or request['task_id'] != sample['task_id']
                or request['generation'] != run['generation'] or request['messages'] != messages):
            raise ValueError(f'ALFWorld replay request differs at turn {turn}')
        if turn == start:
            break
        response = responses[turn]
        if response['status'] != 'ok' or response['finish_reason'] != 'eos' or response['request_id'] != request['request_id']:
            raise ValueError('ALFWorld prefix contains a non-successful model response')
        messages.append({'role': 'assistant', 'content': response['content'], 'reasoning_content': response['reasoning']})
        if response['action'] is None:
            invalid += 1
            feedback = 'Your previous answer had no single admissible action. ' + ACTION_INSTRUCTION
        else:
            state, reward, done = env.step(response['action'])
            observation = public_observation(state)
            event = events[event_index]
            if (event['turn'] != turn + 1 or event['action'] != response['action']
                    or event['reward'] != float(reward) or event['done'] != bool(done)
                    or event['won'] != bool(state['won']) or done or state['won']
                    or event['observation_signature'] != signature(observation)):
                raise ValueError(f'ALFWorld replay environment differs at turn {turn}')
            event_index += 1
            feedback = ''
    if event_index != len(events) or invalid != summary['invalid_actions'] or event_index != summary['environment_steps']:
        raise ValueError('ALFWorld replay step or invalid-action counts differ')
    return {'source': str(source), 'source_run_tag': summary['run_tag'], 'start_turn': start,
            'prior_wall_seconds': summary['episode_wall_seconds'], 'requests': requests[:-1],
            'rows': responses, 'events': events, 'messages': deepcopy(messages[:-1]),
            'observation': observation, 'steps': event_index, 'invalid': invalid, 'feedback': feedback,
            'pending_request_id': pending['request_id']}
