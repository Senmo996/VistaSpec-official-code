#!/usr/bin/env python3
"""Real-browser reachability, resource, screenshot and action checks before inference."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.prepare_miniwob import SOURCE, BROWSER
from sdbench.miniwob_agent import TASKS, LocalSite, configure_browser, open_environment, network_evidence, environment_action


def execute(out):
    from PIL import Image
    run = json.loads((out / 'run.json').read_text())
    code, error, checks = 1, None, []
    try:
        for path, sha in run['source_hashes'].items():
            if digest(path) != sha: raise ValueError('Source changed: ' + path)
        configure_browser(BROWSER / 'chrome-linux64/chrome', BROWSER / 'chromedriver-linux64/chromedriver')
        with LocalSite(SOURCE / 'miniwob/html', out / 'results/http.jsonl') as site:
            for task in TASKS:
                for seed in (9901, 9902):
                    label = task + '-' + str(seed)
                    url = site.base_url + task + '.html'
                    # The HTTP check uses a proxy-free localhost connection, just like Chrome.
                    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=10) as r:
                        status = r.status
                    env, obs, _ = open_environment(task, seed, site.base_url)
                    try:
                        image = out / 'results' / (label + '.png')
                        Image.fromarray(obs['screenshot']).save(image)
                        driver = env.unwrapped.instance.driver
                        before = driver.page_source
                        from selenium.webdriver.common.by import By
                        if task == 'form-sequence-2':
                            rect = driver.find_element(By.CSS_SELECTOR, 'input[type=text]').rect
                            environment_action(env, dict(action='click', x=int(rect['x']+5), y=int(rect['y']+5)))
                            environment_action(env, dict(action='type', text='42'))
                            assert driver.find_element(By.CSS_SELECTOR, 'input[type=text]').get_attribute('value') == '42'
                            environment_action(env, dict(action='key', key='C-a'))
                            environment_action(env, dict(action='key', key='<Backspace>'))
                            assert driver.find_element(By.CSS_SELECTOR, 'input[type=text]').get_attribute('value') == ''
                        elif task == 'click-checkboxes-large':
                            element = driver.find_element(By.CSS_SELECTOR, 'input[type=checkbox]'); rect = element.rect
                            old = element.is_selected()
                            environment_action(env, dict(action='click', x=int(rect['x']+rect['width']/2), y=int(rect['y']+rect['height']/2)))
                            assert element.is_selected() != old
                        elif task == 'email-inbox-forward':
                            rect = driver.find_element(By.CSS_SELECTOR, '.email-thread').rect
                            environment_action(env, dict(action='click', x=int(rect['x']+10), y=int(rect['y']+10)))
                            assert driver.find_element(By.ID, 'email').is_displayed()
                            environment_action(env, dict(action='scroll', x=100, y=180, direction='down'))
                        else:
                            # A visible file/folder click must either change the tree or terminate.
                            elements = driver.find_elements(By.CSS_SELECTOR, '#tree li span')
                            element = next(e for e in elements if e.is_displayed())
                            rect = element.rect
                            environment_action(env, dict(action='click', x=int(rect['x']+5), y=int(rect['y']+5)))
                            assert driver.page_source != before or env.unwrapped.instance.get_metadata()['done']
                        evidence = network_evidence(driver)
                        evidence.update(task=task, seed=seed, status=status, url=url, screenshot_sha256=digest(image),
                            screenshot_size=list(obs['screenshot'].shape), public_goal=obs['utterance'], action_feedback_passed=True)
                        write(out / 'results' / (label + '.json'), evidence, exclusive=True)
                        assert evidence['passed'] and status == 200, evidence
                        checks.append(evidence)
                        print(json.dumps(dict(task=task, seed=seed, page_passed=True, resources=len(evidence['responses']))), flush=True)
                    finally:
                        env.close()
            env, obs, _ = open_environment('click-test', 9999, site.base_url)
            try:
                # Wait past the default10s deadline, then prove native completion is still functional.
                time.sleep(11)
                assert not env.unwrapped.instance.get_metadata()['done'], 'Wall clock still ends the task'
                from selenium.webdriver.common.by import By
                rect = env.unwrapped.instance.driver.find_element(By.ID, 'subbtn').rect
                _, reward, done, truncated, _ = environment_action(env, dict(action='click', x=int(rect['x']+20), y=int(rect['y']+20)))
                assert done and not truncated and reward == 1, 'Native reward/termination broken'
                evidence = network_evidence(env.unwrapped.instance.driver)
                assert evidence['passed']
                write(out / 'results/terminal-check.json', dict(waited_seconds=11, raw_reward=reward,
                    done=done, truncated=truncated, deadline_disabled=True, network=evidence), exclusive=True)
            finally:
                env.close()
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
        exit_code=code, check_passed=code == 0, finished_at=now(), logs=run['logs'], error=error,
        completed_pages=len(checks), expected_pages=8, gpu_calls=0,
        task_families=list(TASKS), source=str(SOURCE), browser=str(BROWSER),
        page_results=[dict(task=x['task'], seed=x['seed'], passed=x['passed'], resources=len(x['responses'])) for x in checks]))
    return code


def prepare(environment):
    check = json.loads((environment / 'summary.json').read_text())
    if check.get('exit_code') != 0 or not check.get('check_passed'):
        raise ValueError('Environment preparation is incomplete')
    out, run = archive('smoke', 'miniwob-web-reachability', 'eval')
    directory(out / 'results', '# Real browser evidence\n\nPer-page PNG and JSON retain URL, HTTP status, console/network results and interaction checks; http.jsonl logs localhost requests. terminal-check.json tests the removed wall-clock deadline and unchanged official completion. No subdirectories.')
    run.update(purpose='Verify all four MiniWoB task webpages with Chromium: HTTP200, complete local resources, nonblank screenshots, real interactions, disabled deadline and native successful completion.',
        environment_run=str(environment), tasks=list(TASKS), seeds=[9901,9902],
        budget=dict(gpus=0, task_pages=8, terminal_checks=1, network_timeout=30, wall_clock_limit=None),
        source_hashes={str(p):digest(p) for p in [Path(__file__), ROOT / 'sdbench/miniwob_agent.py']},
        acceptance='All8pages load and interact without missing resources, external network dependencies or JavaScript errors; independent click task still completes correctly after11s.')
    seal(out, run, [ROOT / 'envs/miniwob/bin/python', '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run); print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['prepare','execute'])
    p.add_argument('--run-dir', type=Path); p.add_argument('--environment', type=Path)
    a=p.parse_args(); raise SystemExit(prepare(a.environment.resolve()) if a.action=='prepare' else execute(a.run_dir))
