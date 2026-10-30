"""Restore interrupted BALROG state by replaying archived actions, without inference."""
from copy import deepcopy
import json
from pathlib import Path


def read_rows(path):
    text = Path(path).read_text()
    if text and not text.endswith('\n'):
        raise ValueError('Cannot resume an incomplete archive record: ' + str(path))
    return [json.loads(line) for line in text.splitlines() if line]


def restore_episode(source, *, sample, config, method, env, observation, signature):
    from PIL import Image
    from sdbench.formal_run import sha256_file
    source = Path(source).resolve()
    summary = json.loads((source / 'episode-summary.json').read_text())
    for key, expected in {'task_id': sample['task_id'], 'seed': sample['seed'], 'game': sample['game'],
                          'method': method, 'max_turns': config['max_turns']}.items():
        if summary.get(key) != expected:
            raise ValueError('Resume identity differs: ' + key)
    if summary['termination'] not in ('infrastructure_error', 'interrupted', 'budget_exhausted'):
        raise ValueError('Only an unfinished episode may be restored')
    requests = read_rows(source / 'requests.jsonl')
    rows = read_rows(source / 'responses.jsonl')
    events = read_rows(source / 'events.jsonl')
    if not requests:
        raise ValueError('No pending request to restore')
    pending = requests[-1]
    start_turn = pending['turn_id']
    if not 0 <= start_turn < config['max_turns']:
        raise ValueError('Pending turn is outside the original budget')
    indexed_requests = {}
    previous_turn = 0
    for request in requests:
        if (request['turn_id'] not in (previous_turn, previous_turn + 1) or request['task_id'] != sample['task_id']
                or request['generation'] != config['generation']):
            raise ValueError('Archived request protocol differs')
        if request['request_id'] in indexed_requests:
            raise ValueError('Duplicate archived request identity')
        indexed_requests[request['request_id']] = request
        previous_turn = request['turn_id']
    if requests[0]['turn_id'] != 0:
        raise ValueError('Archived history does not begin at turn zero')
    successful, response_ids = {}, set()
    for row in rows:
        request = indexed_requests.get(row['request_id'])
        if request is None or row['turn'] != request['turn_id'] + 1 or row['request_id'] in response_ids:
            raise ValueError('Archived response/request identities differ')
        response_ids.add(row['request_id'])
        if row['status'] == 'ok':
            turn = row['turn'] - 1
            if row['finish_reason'] != 'eos' or turn >= start_turn or turn in successful:
                raise ValueError('Pending or repeated turn already has a successful response')
            successful[turn] = row
        elif row['status'] != 'error':
            raise ValueError('Invalid archived response status')
    if set(successful) != set(range(start_turn)):
        raise ValueError('Successful response prefix is incomplete')
    completed = [successful[turn] for turn in range(start_turn)]
    # Check every referenced image before restoring a history that embeds it.
    checked_images = set()
    for message in pending['messages']:
        content = message.get('content')
        if isinstance(content, list):
            for block in content:
                if block.get('type') == 'image' and block['path'] not in checked_images:
                    if sha256_file(block['path']) != block['sha256']:
                        raise ValueError('Archived observation image changed')
                    checked_images.add(block['path'])
    expected_events = [row for row in completed if row['action'] is not None]
    if len(expected_events) != len(events):
        raise ValueError('Archived action/event counts differ')
    success = False
    for row, event in zip(expected_events, events):
        if event['turn'] != row['turn'] or event['action'] != row['action']:
            raise ValueError('Archived action/event sequence differs')
        observation, reward, done, truncated, _ = env.step(row['action'])
        if (float(reward) != event['reward'] or bool(done) != event['terminated']
                or bool(truncated) != event['truncated'] or done or truncated
                or signature(observation) != event['observation_signature']):
            raise ValueError('Seeded game replay differs from archived state')
        success = success or float(reward) > 0
    latest = pending['messages'][-1]
    if latest['role'] != 'user':
        raise ValueError('Pending request has no current observation')
    image_blocks = [b for b in latest['content'] if b.get('type') == 'image']
    if len(image_blocks) != 1:
        raise ValueError('Pending request must contain one current image')
    with Image.open(image_blocks[0]['path']) as image:
        actual = observation['image'].convert('RGB')
        if image.convert('RGB').size != actual.size or image.convert('RGB').tobytes() != actual.tobytes():
            raise ValueError('Restored current image differs')
    feedback = bool(completed and completed[-1]['action'] is None)
    texts = [v for v in observation.get('text', {}).values() if isinstance(v, str) and v]
    from sdbench.balrog_sglang import ACTION_INSTRUCTION
    if feedback:
        texts.append('Your previous answer had no single valid action. ' + ACTION_INSTRUCTION)
    expected_text = 'Current observation:\n' + '\n\n'.join(texts)
    if [b['text'] for b in latest['content'] if b.get('type') == 'text'] != [expected_text]:
        raise ValueError('Restored current observation text differs')
    for row in rows:
        row.setdefault('execution_segment', summary['run_tag'])
    return {'source': str(source), 'start_turn': start_turn, 'rows': rows, 'requests': requests,
            'events': events, 'messages': deepcopy(pending['messages'][:-1]), 'observation': observation,
            'steps': len(events), 'invalid': sum(row['action'] is None for row in completed),
            'success': success, 'feedback': feedback, 'prior_wall_seconds': summary['episode_wall_seconds'],
            'source_run_tag': summary['run_tag'], 'recovery_depth': (summary.get('resume') or {}).get('recovery_depth', 0) + 1}
