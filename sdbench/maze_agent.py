"""Screenshot-only VisGym Maze 2D episodes; hidden states are audit outputs only."""
from copy import deepcopy
import json
from pathlib import Path

from .contracts import validate_request
from .client import WorkerResponseError
from .multimodal_stage2 import OUTPUT_INSTRUCTION, final_line_reminder, parse_visible_answer

PROMPT_VERSION = 'visgym-maze-visible-rationale-v2'
ACTIONS = ('right', 'up', 'left', 'down', 'stop')
ENV_ACTIONS = {name: f"('move', {i})" for i, name in enumerate(ACTIONS[:4])}
ENV_ACTIONS['stop'] = "('stop', 'stop')"
INSTRUCTION = """Navigate the pictured maze one action at a time. Gray cells are walls; white cells are paths. The blue circle is you and the red square is the target. Each direction moves one grid cell. Up is towards the top of the picture; right is towards its right edge. A move into a wall does not change your position. After reaching the target, choose stop to end and submit the task; stopping elsewhere fails. All previous screenshots, feedback and your replies remain available.
""" + OUTPUT_INSTRUCTION + """
In Explanation, include three nonempty sections:
Observation: Describe your current visible position, nearby walls and paths, and the target.
Progress: Explain what changed after the previous action and what remains to reach the goal. On the first turn, describe the starting situation. Use image and feedback evidence instead of assuming a move worked.
Decision: Explain your next direction or stop decision using this evidence.
There is no minimum output length. Use exactly one of right, up, left, down, stop as the final action.
"""


def parse_action(text):
    return parse_visible_answer(text, ACTIONS).final


def observation_message(image, feedback='', turn=0):
    return {'role': 'user', 'content': [
        {'type': 'text', 'text': 'Reach the red target and then stop. Current maze:'},
        {'type': 'image', 'path': str(image)},
        {'type': 'text', 'text': INSTRUCTION + '\n\n'
         + ('This is the first observation. No action has been taken yet.\n' if turn==0 else 'This is the next observation after the preceding reply.\n')
         + ('Environment feedback: ' + feedback + '\n' if feedback else '')
         + 'Start exactly with Explanation: followed by Observation:. Then include Progress: and Decision: in that order. All three sections must contain your own description based on the visible task. '
         + final_line_reminder(ACTIONS)}]}


def open_environment(sample):
    import gymnasium as gym
    env = gym.make('maze_2d/easy').unwrapped
    env.render_mode = 'rgb_array'
    state = json.loads(Path(sample['initial_state']).read_text())
    obs, info = env.reset(seed=sample['episode_seed'], init_state=state)
    return env, obs, info


def run_episode(sample, infer, out, max_turns=20, max_new_tokens=8192, progress=lambda **kw: None):
    from PIL import Image
    from scripts.common.alfworld_runs import directory, write, digest
    directory(out, '# Maze episode\n\nComplete requests, events and outcome; images/ contains raw observations. Hidden state snapshots are audit-only and never part of model messages.')
    directory(out/'images', '# Maze images\n\nUnmodified official RGB renders by model turn; terminal.png records the last state.')
    env, obs, info = open_environment(sample)
    messages = [dict(role='system', content=INSTRUCTION)]
    termination, success, reward, invalid, steps, moved = 'running', False, 0., 0, 0, 0
    requests, records, events = [], [], []
    def summary():
        value = dict(**sample, termination=termination, success=success, raw_reward=float(reward),
            model_turns=len(records), attempted_requests=len(requests), environment_steps=steps,
            invalid_actions=invalid, moved_steps=moved, final_state=env.get_init_state())
        write(out/'summary.json', value); return value
    feedback = ''; invalid_streak = 0
    try:
        with (out/'requests.jsonl').open('x') as qf, (out/'events.jsonl').open('x') as ef:
            for turn in range(max_turns):
                image = out/'images'/f'{turn:03d}.png'; Image.fromarray(obs).save(image)
                messages.append(observation_message(image, feedback, turn))
                q = validate_request(dict(request_id=f"{sample['task_id']}/turn-{turn:03d}/full_history",
                    benchmark='visgym-maze2d-stage2', task_id=sample['task_id'], turn_id=turn,
                    cache_namespace='maze_full', messages=deepcopy(messages),
                    generation=dict(max_new_tokens=max_new_tokens,temperature=0.,repetition_penalty=1.)))
                requests.append(q); qf.write(json.dumps(q)+'\n'); qf.flush()
                progress(stage='generating',task_id=sample['task_id'],turn=turn)
                event = dict(request_id=q['request_id'], turn=turn, image_sha256=digest(image),
                    action=None, state_before=env.get_init_state())
                try: record = infer(q)
                except WorkerResponseError as exc:
                    if 'exceeds max_context_tokens' not in str(exc): raise
                    termination='context_limit';event['error']=str(exc)
                    ef.write(json.dumps(event)+'\n');ef.flush();break
                records.append(record); r=record['response']
                messages.append(dict(role='assistant',content=r['output_text']))
                event.update(output_text=r['output_text'],stop_reason=r['stop_reason'],output_tokens=len(r['output_token_ids']))
                feedback=''
                if r['stop_reason']!='eos':
                    termination='token_limit' if r['stop_reason']=='length' else 'generation_stop'
                else:
                    try: action=parse_action(r['output_text'])
                    except ValueError as exc:
                        invalid+=1;invalid_streak+=1;feedback='No action executed: '+str(exc);event['parse_error']=feedback
                        if invalid_streak>=3:termination='protocol_failure'
                    else:
                        invalid_streak=0
                        obs,reward,done,truncated,info=env.step(ENV_ACTIONS[action]);steps+=1
                        state=env.get_init_state();changed=state['agent_location']!=event['state_before']['agent_location']
                        moved+=int(changed);feedback=info.get('env_feedback','')
                        event.update(action=action,environment_action=ENV_ACTIONS[action],raw_reward=float(reward),
                            done=bool(done),truncated=bool(truncated),feedback=feedback,state_after=state,moved=changed)
                        if done or truncated:
                            success=bool(done and not truncated and reward==1.)
                            termination='environment_success' if success else ('environment_limit' if truncated else 'environment_failure')
                event['termination']=termination;events.append(event);ef.write(json.dumps(event)+'\n');ef.flush();summary()
                progress(stage='generated',task_id=sample['task_id'],turn=turn,termination=termination)
                if termination!='running':break
            else: termination='turn_limit'
        Image.fromarray(obs).save(out/'images/terminal.png')
    except BaseException:
        termination='infrastructure_error';raise
    finally:
        result=summary();env.close()
    return dict(summary=result,requests=requests[:len(records)],records=records,events=events)
