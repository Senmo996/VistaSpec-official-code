"""Offline OSWorld episode: the agent writes its own replies over a recorded screenshot sequence.

The observations are the screenshots of a recorded OSWorld-Verified trajectory (scripts/method/build_osworld.py),
taken after each recorded action, so they advance whatever the replayed model answers. The replies form the
history of later requests, as in the BALROG and Sokoban episodes. Replies must reason before acting (observation,
progress, reasoning, then one final action), which gives the long per-turn outputs of agents that think before they
act. The proposed action is parsed and logged but not executed.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

from .multimodal_stage2 import ACTION_LINE_INSTRUCTION, action_value

ROOT = Path(__file__).resolve().parents[1]

TASK_SYSTEM = (
    'You are an agent operating an Ubuntu desktop computer to complete the user\'s task. At every step you see the task and '
    'the current screenshot; your earlier screenshots and replies in this episode are shown before it. Choose exactly one '
    'action per step. Screen coordinates are normalized to [0, 1000] on both axes, x from the left edge and y from the top '
    'edge. Available actions:\n'
    'CLICK(x, y): left click.\nDOUBLE_CLICK(x, y): double click.\nRIGHT_CLICK(x, y): right click.\n'
    'DRAG(x1, y1, x2, y2): drag with the left button held.\nTYPE(text): type the text.\n'
    'HOTKEY(keys): press a key or key combination, for example HOTKEY(ctrl+s) or HOTKEY(enter).\n'
    'SCROLL(direction): scroll up, down, left or right.\nWAIT: wait for the screen to change.\n'
    'DONE: the task is complete.\nFAIL: the task cannot be completed.')
SYSTEM = TASK_SYSTEM + '\n\n' + (
    'Reply in three parts before the action:\n'
    'Observation: describe the current screen in detail: the application and window, open menus or dialogs, visible text, '
    'values and settings relevant to the task, and what changed since the previous screenshot.\n'
    'Progress: summarize what has been done so far and which parts of the task remain.\n'
    'Reasoning: compare the possible next actions, explain which one moves the task forward and where exactly its target '
    'is on the screen.\n'
    'Write at least 200 words in these three parts. Then end with exactly one action in the form <|FINAL|>ACTION<|END|> '
    'and add nothing after it.')
REMINDER = 'Reply with Observation, Progress and Reasoning (at least 200 words in total), then <|FINAL|>ACTION<|END|>.'
FINAL = re.compile(r'<\|FINAL\|>(.*?)<\|END\|>', re.S)
COORD = r'(?:1000|[0-9]{1,3})'
POINT = rf'{COORD}\s*,\s*{COORD}'
PLAIN_ACTION = re.compile(
    rf'(?:WAIT|DONE|FAIL|(?:CLICK|DOUBLE_CLICK|RIGHT_CLICK)\(\s*{POINT}\s*\)'
    rf'|DRAG\(\s*{POINT}\s*,\s*{POINT}\s*\)|SCROLL\(\s*(?:up|down|left|right)\s*\)'
    r'|HOTKEY\([^()\r\n]+\)|TYPE\([^\r\n]*\))', re.I)


def observation_message(instruction, image, turn, *, task_prompt_only=False, final_action_line=False):
    content = [{'type': 'text', 'text': f'Task: {instruction}\nStep {turn} screenshot:'},
               {'type': 'image', 'path': str(image)}]
    if final_action_line:
        content.append({'type': 'text', 'text': ACTION_LINE_INSTRUCTION})
    elif not task_prompt_only:
        content.append({'type': 'text', 'text': REMINDER})
    return {'role': 'user', 'content': content}


def run_episode(sample, infer, out, max_turns=50, max_new_tokens=8192, progress=lambda **kw: None, task_prompt_only=False, final_action_line=False):
    from scripts.common.alfworld_runs import directory, write, digest
    from sdbench.client import WorkerResponseError
    from sdbench.contracts import validate_request
    directory(out, '# OSWorld replay episode\n\nrequests.jsonl (full-history requests), events.jsonl (reply length and parsed action '
              'per turn) and summary.json. Screenshots are the recorded ones under outputs/data/osworld/raw/.')
    messages = [dict(role='system', content=TASK_SYSTEM if task_prompt_only else SYSTEM)]
    termination, requests, records, events = 'running', [], [], []
    info = {k: v for k, v in sample.items() if k != 'steps'}

    def summary():
        value = dict(**info, termination=termination, success=False, model_turns=len(records), attempted_requests=len(requests),
                     recorded_steps=len(sample['steps']), parsed_actions=sum(e.get('action') is not None for e in events),
                     mean_output_tokens=sum(e['output_tokens'] for e in events if 'output_tokens' in e) / max(len(records), 1),
                     metadata=dict(actions=[], replay='observations follow the recorded trajectory; actions are not executed'))
        write(out / 'summary.json', value)
        return value
    try:
        with (out / 'requests.jsonl').open('x') as qf, (out / 'events.jsonl').open('x') as ef:
            for turn, shot in enumerate(sample['steps'][:max_turns]):
                image = ROOT / shot
                messages.append(observation_message(sample['instruction'], image, turn, task_prompt_only=task_prompt_only,
                                                    final_action_line=final_action_line))
                q = validate_request(dict(request_id=f"{sample['task_id']}/turn-{turn:03d}/full_history", benchmark='osworld',
                                          task_id=sample['task_id'], turn_id=turn, cache_namespace='osworld_full',
                                          messages=deepcopy(messages),
                                          generation=dict(max_new_tokens=max_new_tokens, temperature=0., repetition_penalty=1.)))
                requests.append(q)
                qf.write(json.dumps(q) + '\n')
                qf.flush()
                progress(stage='generating', task_id=sample['task_id'], turn=turn)
                event = dict(request_id=q['request_id'], turn=turn, image=shot, image_sha256=digest(image))
                try:
                    record = infer(q)
                except WorkerResponseError as exc:
                    if 'exceeds max_context_tokens' not in str(exc):
                        raise
                    termination, event['error'] = 'context_limit', str(exc)
                    ef.write(json.dumps(event) + '\n')
                    break
                records.append(record)
                r = record['response']
                messages.append(dict(role='assistant', content=r['output_text']))
                if task_prompt_only:
                    text = action_value(r['output_text'], final_action_line=final_action_line)
                    action = text if r['stop_reason'] == 'eos' and text and PLAIN_ACTION.fullmatch(text) else None
                else:
                    found = FINAL.findall(r['output_text'])
                    action = found[-1].strip() if found else None
                event.update(output_tokens=len(r['output_token_ids']), stop_reason=r['stop_reason'],
                             action=action)
                if r['stop_reason'] != 'eos':
                    termination = 'token_limit' if r['stop_reason'] == 'length' else 'generation_stop'
                event['termination'] = termination
                events.append(event)
                ef.write(json.dumps(event) + '\n')
                ef.flush()
                summary()
                progress(stage='generated', task_id=sample['task_id'], turn=turn, output_tokens=event['output_tokens'])
                if termination != 'running':
                    break
            else:
                termination = 'replay_end'
    except BaseException:
        termination = 'infrastructure_error'
        raise
    finally:
        result = summary()
    return dict(summary=result, requests=requests[:len(records)], records=records, events=events)
