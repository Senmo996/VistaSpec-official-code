"""Local screenshot-based MiniWoB actions and auditable complete agent histories.

No model imports. Official webpages, task generation and raw reward are unchanged.
Only the wall-clock deadline is disabled; the caller owns the bounded turn budget.
"""
from copy import deepcopy
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import tempfile
import time

from .contracts import validate_request
from .client import WorkerResponseError
from .multimodal_stage2 import OUTPUT_INSTRUCTION

TASKS = ('click-checkboxes-large', 'form-sequence-2', 'email-inbox-forward', 'navigate-tree')
PROMPT_VERSION = 'visible-observation-progress-decision-v4'
KEYS = ('<Enter>', '<Tab>', '<Backspace>', '<Escape>', '<ArrowUp>', '<ArrowDown>',
        '<ArrowLeft>', '<ArrowRight>', '<Home>', '<End>', 'C-a')
INSTRUCTION = """Operate this local webpage to complete the user's goal. Read the screenshot and take one action at a time. All past screenshots and your past replies remain in the conversation. Screenshot coordinates have the origin at the top left, x to the right, y down; use the stated pixel dimensions.
""" + OUTPUT_INSTRUCTION + """
Make your decision rationale visible in the Explanation section, using these three headings:
Observation: Describe the relevant visible controls or content and their positions in the current screenshot.
Progress: Relate this state to the goal and previous actions. If there is a previous screenshot, say what changed or did not change; do not assume a previous action worked. On the first turn, explain the initial state and what is still needed.
Decision: Explain why your selected next action advances the goal and how you chose its target or coordinates. If earlier attempts did not work, address that evidence before choosing another action. Express uncertainty when the screenshot does not establish something.
Write these descriptions in your own words using the actual task and visible history. There is no minimum token count and no fixed response length. After the explanation, end with exactly one plain-text action between <|FINAL|> and <|END|>, with no text afterwards.
Allowed action syntax:
click X Y (two integer pixel coordinates)
type TEXT (type at the currently focused field; maximum 64 characters; do not add quotation marks)
key KEY where KEY is one of: """ + ', '.join(KEYS) + """
scroll up X Y or scroll down X Y (scroll at the given point).
Do not submit several actions at once. Select or focus a field by clicking it before typing. Finish the task by operating its own submit/send control. Do not claim an action has already happened before seeing the next screenshot."""


def parse_action(text, width, height):
    if text.count('<|FINAL|>') != 1 or text.count('<|END|>') != 1:
        raise ValueError('Require exactly one final marker pair')
    m = re.fullmatch(r'\s*Explanation:\s*(.*?)\s*<\|FINAL\|>(.*?)<\|END\|>\s*', text, re.S)
    if not m or not m[1].strip() or re.search(r'<\|[^\n]*?\|>', m[1]):
        raise ValueError('Require a nonempty Explanation: before one final action')
    final = m[2].strip()
    click = re.fullmatch(r'click (\d+) (\d+)', final)
    scroll = re.fullmatch(r'scroll (up|down) (\d+) (\d+)', final)
    if click:
        action = dict(action='click', x=int(click[1]), y=int(click[2]))
    elif scroll:
        action = dict(action='scroll', direction=scroll[1], x=int(scroll[2]), y=int(scroll[3]))
    elif re.fullmatch(r'type [^\r\n]+', final):
        action = dict(action='type', text=final[5:])
    elif re.fullmatch(r'key [^\r\n]+', final):
        action = dict(action='key', key=final[4:])
    else:
        raise ValueError('Use one allowed plain-text action: click X Y, type TEXT, key KEY, or scroll DIRECTION X Y')
    kind = action.get('action')
    fields = {'click': {'action', 'x', 'y'}, 'type': {'action', 'text'},
              'key': {'action', 'key'}, 'scroll': {'action', 'x', 'y', 'direction'}}
    if not isinstance(kind, str) or kind not in fields or set(action) != fields[kind]:
        raise ValueError('Unsupported action or unexpected/missing fields')
    if kind in ('click', 'scroll') and (type(action['x']) is not int or type(action['y']) is not int
            or not 0 <= action['x'] < width or not 0 <= action['y'] < height):
        raise ValueError('Pixel coordinates must be integers inside the screenshot')
    if kind == 'type' and (not isinstance(action['text'], str) or not 1 <= len(action['text']) <= 64):
        raise ValueError('Typed text must contain 1 to 64 characters')
    if kind == 'key' and action['key'] not in KEYS:
        raise ValueError('Unsupported key')
    if kind == 'scroll' and action['direction'] not in ('up', 'down'):
        raise ValueError('Unsupported scroll direction')
    return action


def observation_message(goal, image, width, height, feedback=''):
    reminder = INSTRUCTION + '\n\nStart your reply with the exact word Explanation:. Include Observation:, Progress:, and Decision: in that section. '
    reminder += 'Then choose ONE final action using one of these complete line patterns:\n'
    reminder += '<|FINAL|>click X Y<|END|>\n<|FINAL|>type TEXT<|END|>\n<|FINAL|>key KEY<|END|>\n<|FINAL|>scroll down X Y<|END|>\n<|FINAL|>scroll up X Y<|END|>\n'
    reminder += 'Replace X and Y with integer coordinates from the current screenshot, TEXT with the text to enter, or KEY with an allowed key. Do not emit the placeholders. Use both complete final markers, with one action only.'
    if feedback:
        reminder += '\nPrevious response was rejected and no action occurred: ' + feedback
    return {'role':'user','content':[
        {'type':'text','text':f'Goal: {goal}\nScreenshot dimensions: {width} by {height} pixels.'},
        {'type':'image','path':str(image)}, {'type':'text','text':reminder}]}


class LocalSite:
    def __init__(self, html_root, log_path):
        self.log = Path(log_path).open('x')
        self.lock = threading.Lock()
        owner = self
        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, format, *args):
                with owner.lock:
                    owner.log.write(json.dumps(dict(at=time.time(), path=self.path, message=format % args)) + '\n')
                    owner.log.flush()
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, directory=str(html_root)))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.base_url = f'http://127.0.0.1:{self.server.server_port}/miniwob/'
    def __enter__(self):
        self.thread.start(); return self
    def __exit__(self, *args):
        self.server.shutdown(); self.server.server_close(); self.thread.join(); self.log.close()


def configure_browser(chrome, driver):
    # Runtime-only options; no edits to upstream source or global proxy settings.
    # Linux AF_UNIX permits at most107 pathname bytes. Chrome appends a random
    # directory and SingletonSocket, so the descriptive archive path is too long.
    # A one-character symlink keeps ALL real scratch files in the owning run.
    target = Path(os.environ['TMPDIR']).resolve()
    root = Path(__file__).resolve().parents[1]
    for letter in 'mnopqrstuvwxyzabcdefghijk':
        alias = root / 'outputs/cache' / letter
        try:
            alias.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            if not alias.is_symlink() or alias.resolve() != target:
                continue
        os.environ['TMPDIR'] = str(alias)
        tempfile.tempdir = str(alias)
        from scripts.common.alfworld_runs import append_once
        append_once(root / 'outputs/cache/README.md',
            f'- [{letter}]({letter}/README.md): Chrome UNIX socket short-path alias to `{target.relative_to(root)}`; actual files remain in the owning run scratch directory.')
        break
    else:
        raise RuntimeError('No free short browser socket alias')
    os.environ['MINIWOB_CHROME_BINARY'] = str(chrome)
    os.environ['MINIWOB_CHROMEDRIVER'] = str(driver)
    for key in ('NO_PROXY', 'no_proxy'):
        os.environ[key] = ','.join(filter(None, (os.environ.get(key, ''), 'localhost', '127.0.0.1')))
    from selenium import webdriver
    if not getattr(webdriver, '_sdbench_options', False):
        original = webdriver.ChromeOptions
        def options():
            value = original()
            value.add_argument('--disable-dev-shm-usage')
            value.add_argument('--disable-background-networking')
            value.add_argument('--proxy-server=direct://')
            value.add_argument('--proxy-bypass-list=*')
            value.set_capability('goog:loggingPrefs', {'browser': 'ALL', 'performance': 'ALL'})
            return value
        webdriver.ChromeOptions = options
        webdriver._sdbench_options = True


def open_environment(name, seed, base_url):
    import gymnasium as gym
    import miniwob
    from miniwob.reward import get_raw_reward
    gym.register_envs(miniwob)
    env = gym.make('miniwob/' + name + '-v1', base_url=base_url, wait_ms=150,
                   reward_processor=get_raw_reward, data_mode='test')
    try:
        driver = env.unwrapped.instance.driver
        driver.set_page_load_timeout(30)
        driver.execute_script('''
            const original = core.startEpisodeReal;
            core.startEpisodeReal = function() {
                original();
                clearTimeout(core.EP_TIMER);
                // Keep the numeric handle: the official endEpisode function uses
                // non-null EP_TIMER as an active-episode guard.
                core.clearTimer();
            };
        ''')
        observation, info = env.reset(seed=seed)
        observation, readiness = settled_observation(env, observation)
        info = dict(info, browser_readiness=readiness)
        if not observation['utterance'] or observation['screenshot'].std() < 1:
            raise ValueError('Empty instruction or blank page screenshot')
        return env, observation, info
    except BaseException:
        env.close(); raise


def settled_observation(env, observation):
    """Wait for HTML/CSS image decoding and paint before freezing the screenshot.

    MiniWoB's fixed wait can finish before CSS content/background icons decode.
    This is an interface check outside model timing, not model-visible DOM data.
    The30s script limit detects a broken page; it is not an experiment deadline.
    """
    driver = env.unwrapped.instance.driver
    driver.set_script_timeout(30)
    readiness = driver.execute_async_script(r'''
      const done = arguments[arguments.length-1];
      (async () => {
        if (document.readyState !== 'complete')
          await new Promise(resolve => window.addEventListener('load', resolve, {once:true}));
        await document.fonts.ready;
        const urls = new Set();
        for (const element of document.querySelectorAll('*')) {
          const style = getComputedStyle(element);
          for (const value of [style.content, style.backgroundImage]) {
            for (const match of value.matchAll(/url\((?:"([^"]*)"|'([^']*)'|([^)]*))\)/g))
              urls.add(match[1] || match[2] || match[3]);
          }
        }
        for (const img of document.images) if (img.currentSrc || img.src)
          urls.add(img.currentSrc || img.src);
        await Promise.all([...urls].map(async url => {
          const img = new Image(); img.src = url; await img.decode();
          if (!img.naturalWidth) throw new Error('Empty image: '+url);
        }));
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return {passed:true, decoded_image_resources:urls.size, document_state:document.readyState};
      })().then(done, error => done({passed:false,error:String(error)}));
    ''')
    if not readiness or not readiness.get('passed'):
        raise RuntimeError('Webpage assets failed to become ready: ' + str(readiness))
    from miniwob.screenshot import get_screenshot, pil_to_numpy_array
    instance = env.unwrapped.instance
    image = get_screenshot(driver, instance.inner_width, instance.inner_height,
                           instance.task_width, instance.task_height)
    return dict(observation, screenshot=pil_to_numpy_array(image)), readiness


def environment_action(env, action):
    from miniwob.action import ActionTypes as A
    kind = action['action']
    if kind == 'click':
        result = env.unwrapped.create_action(A.CLICK_COORDS, coords=[action['x'], action['y']])
    elif kind == 'type':
        result = env.unwrapped.create_action(A.TYPE_TEXT, text=action['text'])
    elif kind == 'key':
        result = env.unwrapped.create_action(A.PRESS_KEY, key=env.unwrapped.action_space_config.allowed_keys.index(action['key']))
    else:
        act = A.SCROLL_UP_COORDS if action['direction'] == 'up' else A.SCROLL_DOWN_COORDS
        result = env.unwrapped.create_action(act, coords=[action['x'], action['y']])
    observation, reward, done, truncated, info = env.step(result)
    if not done and not truncated:
        observation, readiness = settled_observation(env, observation)
        info = dict(info, browser_readiness=readiness)
    return observation, reward, done, truncated, info


def network_evidence(driver):
    responses, failures, external = [], [], []
    for entry in driver.get_log('performance'):
        item = json.loads(entry['message'])['message']; p = item.get('params', {})
        if item['method'] == 'Network.responseReceived':
            response = p['response']
            responses.append(dict(url=response['url'], status=response['status'], type=p['type']))
        elif item['method'] == 'Network.loadingFailed':
            failures.append(p)
        elif item['method'] == 'Network.requestWillBeSent':
            url = p['request']['url']
            if url.startswith(('http:', 'https:')) and not url.startswith('http://127.0.0.1:'):
                external.append(url)
    console = driver.get_log('browser')
    bad = [x for x in responses if x['status'] >= 400 and not x['url'].endswith('/favicon.ico')]
    errors = [x for x in console if x['level'] == 'SEVERE' and 'favicon.ico' not in x['message']]
    return dict(responses=responses, loading_failures=failures, external_requests=external,
                console=console, failed_resources=bad, javascript_errors=errors,
                passed=not (bad or failures or external or errors))


def run_episode(sample, infer, out, base_url, max_turns=64, max_new_tokens=8192, progress=lambda **kw: None):
    from PIL import Image
    from scripts.common.alfworld_runs import directory, write, digest
    directory(out, '# MiniWoB episode\n\nComplete requests.jsonl and events.jsonl, summary.json, and images/ retain the live trajectory. Worker traces are stored at the run level. Success means official raw reward equals 1; partial rewards are retained separately.')
    directory(out / 'images', '# Screenshots\n\nUnmodified RGB browser observations by model turn. terminal.png is the final browser screen when the environment terminates.')
    env, obs, _ = open_environment(sample['task'], sample['seed'], base_url)
    messages = [{'role': 'system', 'content': INSTRUCTION}]
    termination, success, reward, invalid, steps = 'running', False, 0.0, 0, 0
    requests, records, events = [], [], []
    def summary():
        value = dict(**sample, termination=termination, success=success, raw_reward=reward,
                     model_turns=len(records), attempted_requests=len(requests), environment_steps=steps, invalid_actions=invalid)
        write(out / 'summary.json', value); return value
    feedback = ''; invalid_streak = 0
    try:
        with (out / 'requests.jsonl').open('x') as request_file, (out / 'events.jsonl').open('x') as event_file:
            for turn in range(max_turns):
                image = out / 'images' / f'{turn:03d}.png'
                Image.fromarray(obs['screenshot']).save(image)
                h, w = obs['screenshot'].shape[:2]
                messages.append(observation_message(obs['utterance'],image,w,h,feedback))
                request = validate_request(dict(request_id=f"{sample['task_id']}/turn-{turn:03d}/full_history",
                    benchmark='miniwob-stage2', task_id=sample['task_id'], turn_id=turn, cache_namespace='miniwob_full',
                    messages=deepcopy(messages), generation=dict(max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.0)))
                requests.append(request); request_file.write(json.dumps(request) + '\n'); request_file.flush()
                progress(stage='generating', task_id=sample['task_id'], turn=turn)
                event = dict(request_id=request['request_id'], turn=turn, image_sha256=digest(image), action=None)
                try:
                    record = infer(request)
                except WorkerResponseError as exc:
                    if 'exceeds max_context_tokens' not in str(exc):
                        raise
                    termination = 'context_limit'; event['error'] = str(exc)
                    events.append(event); event_file.write(json.dumps(event) + '\n'); event_file.flush(); break
                records.append(record); response = record['response']
                messages.append({'role': 'assistant', 'content': response['output_text']})
                event.update(output_text=response['output_text'], stop_reason=response['stop_reason'], output_tokens=len(response['output_token_ids']))
                feedback = ''
                if response['stop_reason'] != 'eos':
                    termination = 'token_limit' if response['stop_reason'] == 'length' else 'generation_stop'
                else:
                    try:
                        action = parse_action(response['output_text'], w, h)
                    except ValueError as exc:
                        invalid += 1; invalid_streak += 1; feedback = str(exc); event['parse_error'] = feedback
                        if invalid_streak >= 3:
                            termination = 'protocol_failure'
                    else:
                        invalid_streak = 0
                        obs, reward, done, truncated, info = environment_action(env, action)
                        steps += 1; event.update(action=action, raw_reward=float(reward), done=bool(done), truncated=bool(truncated), reason=info.get('reason'))
                        if done or truncated:
                            success = bool(done and not truncated and reward == 1.0)
                            termination = 'environment_success' if success else ('environment_limit' if truncated else 'environment_failure')
                            env.unwrapped.instance.driver.save_screenshot(str(out / 'images/terminal.png'))
                event['termination'] = termination
                events.append(event); event_file.write(json.dumps(event) + '\n'); event_file.flush(); summary()
                progress(stage='generated', task_id=sample['task_id'], turn=turn, termination=termination)
                if termination != 'running':
                    break
            else:
                termination = 'turn_limit'
        network = network_evidence(env.unwrapped.instance.driver)
        write(out / 'network.json', network)
        if not network['passed']:
            raise ValueError('Webpage resource/JavaScript failure; see episode network.json')
    except BaseException:
        termination = 'infrastructure_error'; raise
    finally:
        env.close(); result = summary()
    return dict(summary=result, requests=requests[:len(records)], records=records, events=events)
