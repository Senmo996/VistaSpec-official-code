"""Bridge the bounded Crafter episode to the existing persistent Gemma worker."""
import base64
import copy
import hashlib
from pathlib import Path

from .agent import THOUGHT_OPEN, THOUGHT_CLOSE
from .balrog_sglang import parse_action


def local_messages(messages, images_dir):
    """Resolve only images already archived by the episode; never fetch URLs."""
    paths = {hashlib.sha256(path.read_bytes()).hexdigest(): str(path.resolve())
             for path in sorted(Path(images_dir).glob('observation-*.png'))}
    result = copy.deepcopy(messages)
    for message in result:
        if isinstance(message['content'], str):
            continue
        for index, block in enumerate(message['content']):
            if block['type'] != 'image_url':
                continue
            prefix = 'data:image/png;base64,'
            url = block['image_url']['url']
            if not url.startswith(prefix):
                raise ValueError('Crafter images must be archived PNG data URLs')
            digest = hashlib.sha256(base64.b64decode(url[len(prefix):], validate=True)).hexdigest()
            if digest not in paths:
                raise ValueError('Observation image missing from frozen archive')
            message['content'][index] = {'type': 'image', 'path': paths[digest]}
    return result


def normalize_worker_record(record, elapsed, allowed_actions):
    response = record.get('response') or {}
    text = response.get('output_text', '')
    reasoning, content = '', text
    # Plain user-image turns render a model-turn prefix, not an open thought.
    # Never guess that a marker inside unfinished reasoning is a final action.
    if text.startswith(THOUGHT_OPEN):
        reasoning, separator, content = text[len(THOUGHT_OPEN):].partition(THOUGHT_CLOSE)
        if not separator:
            content = ''
    malformed_channel = '<|channel>' in content or THOUGHT_CLOSE in content
    for ending in ('<|turn>', '<turn|>', '<eos>'):
        content = content.removesuffix(ending)
    # A real Gemma smoke repeatedly omitted the second bar of ACTION. Accept
    # only this explicit alias in the final channel; retain original bytes.
    action_view = content.replace('<|ACTION>', '<|ACTION|>')
    action = None if malformed_channel else parse_action(action_view, allowed_actions)
    tokens = len(response['output_token_ids']) if 'output_token_ids' in response else None
    timings = response.get('timings') or {}
    model_seconds = timings.get('model_seconds')
    return {
        'status': response.get('status', 'error'), 'content': content, 'reasoning': reasoning,
        'action': action,
        'action_parse_policy': ('missing_action_bar_alias' if action and action_view != content
                                else 'strict_final_action'),
        'finish_reason': response.get('stop_reason', 'error'),
        'completion_tokens': tokens, 'prompt_tokens': response.get('metadata', {}).get('input_token_count'),
        'measurement_valid': tokens is not None,
        'request_wall_seconds': elapsed,
        'request_tokens_per_second': tokens / elapsed if tokens is not None and elapsed > 0 else None,
        'model_tokens_per_second': tokens / model_seconds if tokens is not None and model_seconds else None,
        'timings': timings, 'decode_metrics': response.get('metrics'),
        'retry': False, 'raw_worker_record': record,
        'timing_scope': 'send wall includes first-request model loading; worker timings exclude loading',
    }
