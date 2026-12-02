"""Screenshot-only VAGEN Sokoban episodes; hidden states are audit outputs only."""
from copy import deepcopy
import json
from pathlib import Path

from .contracts import validate_request
from .client import WorkerResponseError
from .multimodal_stage2 import ACTION_LINE_INSTRUCTION, OUTPUT_INSTRUCTION, final_line_reminder, parse_plain_action, parse_visible_answer

PROMPT_VERSION = 'sokoban-visible-explanation-v1'
ACTIONS = ('up', 'down', 'left', 'right')
ENV_ACTIONS = dict(zip(ACTIONS, (1, 2, 3, 4)))
ROOT = Path(__file__).resolve().parents[1]
TASK_INSTRUCTION = """You are a Sokoban solver. Push the box onto the target. In the image, the green figure is you, the yellow/brown crate is the box, the red outlined square is the target, brown bricks are walls, and black cells are floor. You can move up, down, left or right by one grid cell per turn. If a box is in that direction, you push it if the cell beyond is empty. You cannot pull boxes or move through walls. Avoid pushing a box into an unrecoverable corner. The task ends automatically when the box is on its target. All past screenshots and your previous replies remain in the conversation."""
INSTRUCTION = TASK_INSTRUCTION + "\n" + OUTPUT_INSTRUCTION + """
Before the final action, make your decision explanation visible: describe the player, box, target and relevant obstacles in the image, consider the effect of the preceding action if any, and explain why your next move advances the task. There is no minimum token count or fixed response length. The final action must be exactly one of up, down, left, right.
"""


def parse_action(text, *, task_prompt_only=False, final_action_line=False):
    if task_prompt_only:
        return parse_plain_action(text, ACTIONS, final_action_line=final_action_line)
    return parse_visible_answer(text, ACTIONS).final


def observation_message(image, feedback='', turn=0, *, task_prompt_only=False, final_action_line=False):
    observation = [
        {'type':'text','text':'Goal: Push the box onto the target. Current screenshot:'},
        {'type':'image','path':str(image)}]
    status = 'This is the first observation; no previous action has occurred.\n' if turn==0 else ''
    if feedback:
        status += 'Previous action feedback: '+feedback+'\n'
    if task_prompt_only:
        text = (TASK_INSTRUCTION+'\n'+status).rstrip()
    else:
        text = INSTRUCTION+'\n'+status+final_line_reminder(ACTIONS)
    observation.append({'type':'text', 'text':text})
    if final_action_line:
        observation.append({'type':'text', 'text':ACTION_LINE_INSTRUCTION + ' Allowed actions: ' + ', '.join(ACTIONS) + '.'})
    return {'role':'user','content':observation}


def task_only_fixture(request, *, final_action_line=False):
    """Rebuild a legacy Sokoban development prompt from its frozen actions and observations."""
    original = request['messages']
    if original[0] != {'role':'system', 'content':INSTRUCTION}:
        raise ValueError('Unexpected Sokoban development fixture system prompt')
    messages = [{'role':'system', 'content':TASK_INSTRUCTION}]
    for index, message in enumerate(original[1:]):
        turn = index // 2
        if index % 2:
            if message['role'] != 'assistant':
                raise ValueError('Expected a recorded assistant action')
            action = parse_action(message['content'])
            messages.append({'role':'assistant', 'content':f'<|FINAL|>{action}<|END|>' if final_action_line else action})
            continue
        blocks = message['content']
        image = blocks[1]['path']
        text = blocks[-1]['text']
        feedback = ''
        marker = 'Previous action feedback: '
        if marker in text:
            feedback = text.split(marker, 1)[1].removesuffix(final_line_reminder(ACTIONS)).rstrip('\n')
        if message != observation_message(image, feedback, turn):
            raise ValueError('Unexpected Sokoban development observation')
        messages.append(observation_message(image, feedback, turn, task_prompt_only=True, final_action_line=final_action_line))
    return dict(request, messages=messages)


def upstream():
    # Load the unmodified simulator package without importing VAGEN training facades.
    import importlib, sys, types
    name='sdbench._vagen_sokoban'
    if name not in sys.modules:
        mod=types.ModuleType(name);mod.__path__=[str(ROOT/'third_party/VAGEN/vagen/envs/sokoban')]
        sys.modules[name]=mod
    return importlib.import_module(name+'.patch_sokoban_env')


class FrozenSokoban:
    def __init__(self, state):
        import numpy as np
        self.env=upstream().PatchedSokobanEnv(dim_room=(6,6),max_steps=64,num_boxes=1,reset=False)
        self.env.room_fixed=np.asarray(state['room_fixed'],dtype=int)
        self.env.room_state=np.asarray(state['room_state'],dtype=int)
        self.env.player_position=np.argwhere(self.env.room_state==5)[0]
        self.env.box_mapping={};self.env.num_env_steps=0;self.env.reward_last=0;self.env.boxes_on_target=int((self.env.room_state==3).sum())
    def get_init_state(self):
        return dict(room_fixed=self.env.room_fixed.tolist(),room_state=self.env.room_state.tolist(),
            agent_location=self.env.player_position.tolist())
    def render(self):
        return self.env.render(mode='rgb_array')
    def step(self, action):
        obs,reward,done,info=self.env.step(action)
        won=bool(info.get('all_boxes_on_target',False))
        feedback='The box was pushed.' if info['action.moved_box'] else ('You moved one cell.' if info['action.moved_player'] else 'The action was blocked; neither you nor the box moved.')
        return obs,reward,bool(done),bool(done and not won),dict(info,env_feedback=feedback)
    def close(self):self.env.close()


def open_environment(sample):
    env=FrozenSokoban(json.loads(Path(sample['initial_state']).read_text()))
    return env,env.render(),{}


def save_image(obs,path):
    from PIL import Image
    # Pixel-art enlargement is fixed for all methods/turns; preserve raw screenshot too.
    Image.fromarray(obs).save(path.with_suffix('.raw.png'))
    Image.fromarray(obs).resize((384,384),Image.Resampling.NEAREST).save(path)


def run_episode(sample, infer, out, max_turns=64, max_new_tokens=8192, progress=lambda **kw: None, stop_on_protocol_failure=False, task_prompt_only=False, final_action_line=False):
    from PIL import Image
    from scripts.common.alfworld_runs import directory, write, digest
    directory(out, '# Sokoban episode\n\nComplete requests, events and outcome; images/ contains raw observations. Hidden state snapshots are audit-only and never part of model messages.')
    directory(out/'images', '# Sokoban images\n\n*.raw.png are unmodified official96x96renders; matching PNGs are fixed4x nearest-neighbor enlargements used by models. terminal.png records the last state.')
    env, obs, info = open_environment(sample)
    messages = [dict(role='system', content=TASK_INSTRUCTION if task_prompt_only else INSTRUCTION)]
    termination, success, reward, invalid, steps, moved = 'running', False, 0., 0, 0, 0
    requests, records, events = [], [], []
    def summary():
        value = dict(**sample, termination=termination, success=success, raw_reward=float(reward),
            model_turns=len(records), attempted_requests=len(requests), environment_steps=steps,
            invalid_actions=invalid, moved_steps=moved, box_pushes=sum(bool(e.get('pushed_box')) for e in events), final_state=env.get_init_state())
        write(out/'summary.json', value); return value
    feedback = ''; invalid_streak = 0
    try:
        with (out/'requests.jsonl').open('x') as qf, (out/'events.jsonl').open('x') as ef:
            for turn in range(max_turns):
                image = out/'images'/f'{turn:03d}.png'; save_image(obs,image)
                messages.append(observation_message(image, feedback, turn, task_prompt_only=task_prompt_only,
                                                    final_action_line=final_action_line))
                q = validate_request(dict(request_id=f"{sample['task_id']}/turn-{turn:03d}/full_history",
                    benchmark='vagen-sokoban-stage2', task_id=sample['task_id'], turn_id=turn,
                    cache_namespace='sokoban_full', messages=deepcopy(messages),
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
                    try: action=parse_action(r['output_text'], task_prompt_only=task_prompt_only, final_action_line=final_action_line)
                    except ValueError as exc:
                        invalid+=1;invalid_streak+=1;feedback='No action executed: '+str(exc);event['parse_error']=feedback
                        if stop_on_protocol_failure and invalid_streak>=3:termination='protocol_failure'
                    else:
                        invalid_streak=0
                        obs,reward,done,truncated,info=env.step(ENV_ACTIONS[action]);steps+=1
                        state=env.get_init_state();changed=state['agent_location']!=event['state_before']['agent_location']
                        moved+=int(changed);feedback=info.get('env_feedback','')
                        event.update(action=action,environment_action=ENV_ACTIONS[action],raw_reward=float(reward),
                            done=bool(done),truncated=bool(truncated),feedback=feedback,state_after=state,moved=changed,pushed_box=bool(info.get('action.moved_box',False)))
                        if done or truncated:
                            success=bool(done and not truncated and info.get('all_boxes_on_target',False))
                            termination='environment_success' if success else ('environment_limit' if truncated else 'environment_failure')
                event['termination']=termination;events.append(event);ef.write(json.dumps(event)+'\n');ef.flush();summary()
                progress(stage='generated',task_id=sample['task_id'],turn=turn,termination=termination)
                if termination!='running':break
            else: termination='turn_limit'
        save_image(obs,out/'images/terminal.png')
    except BaseException:
        termination='infrastructure_error';raise
    finally:
        result=summary();env.close()
    return dict(summary=result,requests=requests[:len(records)],records=records,events=events)
