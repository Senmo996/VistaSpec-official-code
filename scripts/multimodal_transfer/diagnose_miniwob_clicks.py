#!/usr/bin/env python3
"""Audit frozen image/action histories and replay clicks in isolated real pages."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.prepare_miniwob import SOURCE, BROWSER
from sdbench.miniwob_agent import TASKS, configure_browser, LocalSite, open_environment, environment_action, parse_action, network_evidence


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def audit(source):
    records = {}
    for path in (source/'results').glob('group*-attempt*.jsonl'):
        for row in lines(path):
            if 'response' in row:
                response = row['response']
                records[response['request_id']] = response
    rows = []
    for episode in sorted((source/'episodes').glob('miniwob-*')):
        events = lines(episode/'events.jsonl')
        requests = {r['request_id']:r for r in lines(episode/'requests.jsonl')}
        checked = 0
        for event in events:
            if not event.get('output_text'): continue
            q = requests[event['request_id']]; r = records[event['request_id']]
            assert parse_action(event['output_text'],160,210) == event['action']
            assert r['output_text'] == event['output_text']
            images = [b for m in q['messages'] if isinstance(m['content'],list) for b in m['content'] if b['type']=='image']
            provenance = r['metadata']['input']['image_provenance']
            assert len(images) == len(provenance) == event['turn']+1
            for b,p in zip(images,provenance):
                assert digest(b['path']) == p['sha256']
            assert provenance[-1]['sha256'] == event['image_sha256']
            assistants = [m['content'] for m in q['messages'] if m['role']=='assistant']
            assert assistants == [e['output_text'] for e in events[:event['turn']]]
            checked += 1
        first = records[events[0]['request_id']]
        rows.append(dict(task=episode.name,checked_responses=checked,
            distinct_actions=len({json.dumps(e.get('action'),sort_keys=True) for e in events}),
            distinct_images=len({e['image_sha256'] for e in events}),
            distinct_outputs=len({e.get('output_text') for e in events}),
            stop_reasons=dict(Counter(e.get('stop_reason') for e in events)),
            first_action=events[0]['action'],input=first['metadata']['input'],
            processor=first['metadata']['comparison']['processor']))
    return dict(passed=True,responses=sum(r['checked_responses'] for r in rows),episodes=rows,
        scope='Every completed live reply: exact final-action parse, raw output equality, ordered image file hashes, current image, and complete previous assistant replies.')


def describe(driver, element):
    return driver.execute_script('''const e=arguments[0],r=e.getBoundingClientRect();return {
      tag:e.tagName,id:e.id,cls:e.className,text:e.innerText||e.value||'',
      checked:e.checked??null,rect:{x:r.x,y:r.y,width:r.width,height:r.height}};''',element)


def click_center(env, element):
    d=env.unwrapped.instance.driver; x=describe(d,element); r=x['rect']
    action=dict(action='click',x=int(r['x']+r['width']/2),y=int(r['y']+r['height']/2))
    text='Explanation: Diagnostic DOM-derived positive control. <|FINAL|>click %d %d<|END|>'%(action['x'],action['y'])
    assert parse_action(text,160,210)==action
    result=environment_action(env,action)
    return dict(element=x,action=action,reward=float(result[1]),done=bool(result[2]),truncated=bool(result[3])), result


def browser_checks(source,out):
    from PIL import Image
    import numpy as np
    from io import BytesIO
    from selenium.webdriver.common.by import By
    configure_browser(BROWSER/'chrome-linux64/chrome',BROWSER/'chromedriver-linux64/chromedriver')
    rows=[]
    with LocalSite(SOURCE/'miniwob/html',out/'results/http.jsonl') as site:
        for task in TASKS:
            saved=source/'episodes'/('miniwob-'+task+'-s4242')
            events=lines(saved/'events.jsonl')
            env,obs,_=open_environment(task,4242,site.base_url)
            try:
                driver=env.unwrapped.instance.driver
                image=out/'results'/(task+'-initial.png'); Image.fromarray(obs['screenshot']).save(image)
                original=np.asarray(Image.open(saved/'images/000.png'))
                changed=np.any(obs['screenshot']!=original,axis=-1)
                initial_equal=not bool(changed.any())
                yy,xx=np.where(changed)
                initial_difference=dict(pixels=int(changed.sum()),bbox=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if len(xx) else None)
                # Independent renders can differ in hover/async icon paint. Record
                # exact differences instead of conflating them with stale model input.
                original_request=lines(saved/'requests.jsonl')[0]
                assert original_request['messages'][-1]['content'][0]['text'].startswith('Goal: '+obs['utterance']+'\n')
                viewport=driver.execute_script('return {width:innerWidth,height:innerHeight,dpr:devicePixelRatio,scrollX,scrollY};')
                raw=Image.open(BytesIO(driver.get_screenshot_as_png())).convert('RGB')
                crop_equal=np.array_equal(np.asarray(raw.crop((0,0,160,210))),obs['screenshot'])
                # Check geometry on one frozen viewport capture: two successive
                # captures can straddle asynchronous CSS icon decoding.
                from miniwob.screenshot import get_screenshot
                png=driver.get_screenshot_as_png()
                class FrozenViewport:
                    def get_screenshot_as_png(self):return png
                instance=env.unwrapped.instance
                mapped=get_screenshot(FrozenViewport(),instance.inner_width,instance.inner_height,160,210)
                raw=Image.open(BytesIO(png)).convert('RGB')
                same_capture_crop=np.array_equal(np.asarray(mapped),np.asarray(raw.crop((0,0,160,210))))
                assert same_capture_crop and viewport['dpr']==1
                driver.execute_script('''window.__clickAudit=[];document.addEventListener('click',e=>{
                  const r=e.target.getBoundingClientRect();__clickAudit.push({x:e.clientX,y:e.clientY,trusted:e.isTrusted,
                  tag:e.target.tagName,id:e.target.id,cls:e.target.className,text:e.target.innerText||e.target.value||'',
                  rect:{x:r.x,y:r.y,width:r.width,height:r.height}})},true);''')
                replay=[]
                for index,event in enumerate(events[:3]):
                    action=parse_action(event['output_text'],160,210)
                    hit=describe(driver,driver.execute_script('return document.elementFromPoint(arguments[0],arguments[1]);',action['x'],action['y']))
                    obs,reward,done,truncated,_=environment_action(env,action)
                    received=driver.execute_script('return __clickAudit.splice(0);')
                    assert received and (received[0]['x'],received[0]['y'])==(action['x'],action['y']) and received[0]['trusted']
                    Image.fromarray(obs['screenshot']).save(out/'results'/(task+f'-repeat-{index}.png'))
                    expected=saved/'images'/f'{index+1:03d}.png'
                    same=np.array_equal(obs['screenshot'],np.asarray(Image.open(expected)))
                    replay.append(dict(action=action,hit=hit,browser_events=received,next_image_equals_frozen=same,
                        reward=float(reward),done=bool(done),truncated=bool(truncated)))
                controls=[]
                if task=='form-sequence-2':
                    element=driver.find_elements(By.CSS_SELECTOR,'input[type=radio]')[0]
                    value,result=click_center(env,element);controls.append(value);assert element.is_selected()
                    element=driver.find_element(By.ID,'input-1');value,result=click_center(env,element);controls.append(value)
                    environment_action(env,dict(action='type',text='25'));assert element.get_attribute('value')=='25'
                    value,result=click_center(env,driver.find_element(By.ID,'subbtn'));controls.append(value)
                    assert result[1]==1 and result[2]
                elif task=='navigate-tree':
                    element=next(e for e in driver.find_elements(By.CSS_SELECTOR,'#tree span') if e.text=='Briana' and e.is_displayed())
                    value,result=click_center(env,element);controls.append(value);assert result[1]==1 and result[2]
                elif task=='click-checkboxes-large':
                    # Public goal names5K; only diagnostic reads DOM to select its control.
                    element=driver.execute_script("return [...document.querySelectorAll('label')].find(e=>e.textContent.trim()==='5K');")
                    if element is None:
                        element=driver.execute_script("return [...document.querySelectorAll('input[type=checkbox]')].find(e=>e.parentElement.textContent.trim()==='5K');")
                    if element is None: raise ValueError('Cannot identify diagnostic5Kcontrol')
                    before=driver.execute_script("return [...document.querySelectorAll('input[type=checkbox]')].map(e=>e.checked)")
                    value,result=click_center(env,element);controls.append(value)
                    after=driver.execute_script("return [...document.querySelectorAll('input[type=checkbox]')].map(e=>e.checked)")
                    assert before!=after
                else:
                    element=driver.find_element(By.CSS_SELECTOR,'.email-forward')
                    value,result=click_center(env,element);controls.append(value)
                    assert driver.find_element(By.ID,'forward').is_displayed()
                Image.fromarray(result[0]['screenshot']).save(out/'results'/(task+'-corrected.png'))
                network=network_evidence(driver);assert network['passed']
                row=dict(task=task,seed=4242,viewport=viewport,screenshot_size=list(raw.size),
                    successive_viewport_crop_equals_initial_observation=crop_equal,same_capture_upstream_mapping_equals_top_left_crop=same_capture_crop,
                    initial_image_equals_frozen=initial_equal,initial_difference=initial_difference,
                    replay=replay,positive_controls=controls,network=network,passed=True)
                write(out/'results'/(task+'.json'),row,exclusive=True);rows.append(row)
                print(json.dumps(dict(task=task,passed=True,replayed=len(replay),controls=controls)),flush=True)
            finally:env.close()
    return rows


def execute(out):
    run=read(out/'run.json');code=1;error=None;result={}
    try:
        for path,sha in run['input_hashes'].items():
            assert digest(path)==sha,path
        result['frozen_audit']=audit(Path(run['source_run']))
        write(out/'results/frozen-audit.json',result['frozen_audit'],exclusive=True)
        result['browser_checks']=browser_checks(Path(run['source_run']),out)
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='debug',state='completed' if code==0 else 'failed',exit_code=code,
        check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,**result))
    return code


def prepare(source):
    out,run=archive('debug','miniwob-click-chain-audit','eval')
    directory(out/'results','# Click-chain diagnosis\n\nFrozen history audit, four independent real-browser replays, captured trusted click coordinates, before/after screenshots and DOM-derived positive controls. DOM evidence is diagnostic only and is never given to the model. No subdirectories.')
    run.update(purpose='Distinguish image/history corruption, coordinate parsing/execution faults and visual action-choice errors behind repeated MiniWoB clicks.',
        source_run=str(source),budget=dict(gpus=0,pages=4,repeated_clicks_per_page=3,positive_control_actions_at_most=8,automatic_retries=0),
        input_hashes={str(p):digest(p) for p in source.rglob('*') if p.is_file() and p.suffix in ('.jsonl','.png','.json')},
        acceptance='Frozen outputs/actions/image sequence agree; fresh pages have identical public goals and raw viewport crops equal observations; record pixel differences between independent renders without requiring identical async/hover paint; captured trusted browser coordinates equal parsed actions; corrected diagnostic coordinates change state or complete task.',
        limitation='DOM-assisted controls diagnose the interface only, not model task success; same seeds reproduce the bug and are not held-out evaluation.')
    shutil.copyfile(__file__,out/'diagnostic-source.py')
    seal(out,run,[ROOT/'envs/miniwob/bin/python','-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute'])
    p.add_argument('--source-run',type=Path);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    raise SystemExit(prepare(a.source_run.resolve()) if a.action=='prepare' else execute(a.run_dir))
