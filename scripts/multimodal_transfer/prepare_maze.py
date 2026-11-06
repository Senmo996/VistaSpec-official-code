#!/usr/bin/env python3
"""Pinned VisGym Maze 2D assets, isolated CPU environment and transition checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import traceback
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import directory,digest,now,write,append_once
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch

COMMIT='927271d107ad0196ad6aa597095ca57d01c6ddbb'
REVISION='3a95b428e1870c283125bfb05002aa4e5afcf11c'
SOURCE=ROOT/'third_party/visgym'
ENV=ROOT/'envs/visgym-maze'
DATA=ROOT/'outputs/data/visgym'/REVISION
META='test_set_easy/maze_2d__easy/ToyMaze2DEnv-v0__seed1522541__20250922_110306.jsonl'


def fetch(remote, local):
    if local.exists(): return
    data=urllib.request.urlopen('https://huggingface.co/datasets/VisGym/inference-dataset/resolve/'+REVISION+'/'+remote,timeout=60).read()
    with local.open('xb') as f:f.write(data)


def check(out):
    import numpy as np
    from PIL import Image
    from sdbench.maze_agent import open_environment,ENV_ACTIONS
    from gymnasium.envs.maze_2d.maze_solver import MazeSolver,convert_path_to_toymaze2d_actions
    samples=json.loads((DATA/'samples.json').read_text());results=[]
    for sample in samples:
        env,obs,info=open_environment(sample);initial=env.get_init_state()
        assert obs.shape==(225,225,3) and obs.dtype==np.uint8
        image=out/'results'/(sample['task_id']+'.png');Image.fromarray(obs).save(image)
        env2,other,_=open_environment(sample);assert np.array_equal(obs,other);env2.close()
        start=tuple(initial['agent_location']);goal=tuple(initial['target_location'])
        path=MazeSolver().solve(np.array(initial['maze_map']),start,goal)
        assert len(path)>1
        # Probe all directions against the actual grid; do not feed hidden state to models.
        probes=[]
        for name,(dr,dc) in zip(('right','up','left','down'),((0,1),(-1,0),(0,-1),(1,0))):
            env.reset(init_state=initial);nxt=(start[0]+dr,start[1]+dc)
            before=env.render().copy();after,reward,done,trunc,info=env.step(ENV_ACTIONS[name])
            blocked=initial['maze_map'][nxt[0]][nxt[1]]==1
            expected=start if blocked else nxt
            assert tuple(env.get_init_state()['agent_location'])==expected and not done and not trunc
            assert np.array_equal(before,after)==blocked
            if blocked:assert info['env_feedback']=='Cannot move into a wall.'
            probes.append(dict(action=name,blocked=blocked,passed=True))
        env.reset(init_state=initial)
        _,reward,done,_,_=env.step(ENV_ACTIONS['stop']);assert done and reward==0
        env.reset(init_state=initial)
        actions=convert_path_to_toymaze2d_actions(path)
        assert actions[-1]==ENV_ACTIONS['stop'] and actions.count(ENV_ACTIONS['stop'])==1
        for i,action in enumerate(actions):
            obs,reward,done,trunc,info=env.step(action)
            assert done==(i==len(actions)-1) and not trunc
        assert reward==1 and tuple(env.get_init_state()['agent_location'])==goal
        Image.fromarray(obs).save(out/'results'/(sample['task_id']+'-solved.png'));env.close()
        results.append(dict(task_id=sample['task_id'],role=sample['role'],shortest_moves=len(path)-1,
            shortest_actions_including_stop=len(actions),within_easy_budget=len(actions)<=20,
            direction_probes=probes,stop_success=True,initial_image=str(image),image_sha256=digest(image)))
    write(out/'results/transition-checks.json',results,exclusive=True)
    print(json.dumps(results),flush=True)


def execute(out):
    run=json.loads((out/'run.json').read_text());code=1;error=None;result={}
    try:
        actual=subprocess.check_output(['git','-C',SOURCE,'rev-parse','HEAD'],text=True).strip()
        if actual!=COMMIT:raise ValueError('Unexpected upstream revision')
        if subprocess.check_output(['git','-C',SOURCE,'status','--porcelain'],text=True).strip():raise ValueError('Upstream source modified')
        if not (ENV/'bin/python').exists():subprocess.run(['uv','venv','--allow-existing','--python',str(ROOT/'envs/qwen-msd/bin/python'),str(ENV)],check=True)
        subprocess.run(['uv','pip','install','--python',str(ENV/'bin/python'),'numpy==2.2.6','pygame==2.6.1','pillow==11.3.0','cloudpickle==3.1.2','farama-notifications==0.0.4','typing-extensions==4.15.0'],check=True)
        site=subprocess.check_output([ENV/'bin/python','-c','import site;print(site.getsitepackages()[0])'],text=True).strip()
        (Path(site)/'visgym-source.pth').write_text(str(SOURCE)+'\n')
        directory(DATA.parent,'# VisGym data\n\nCommit-named directories retain immutable official evaluation manifests and selected initial states; no task solutions are sent to model workers.')
        directory(DATA,'# Pinned Maze 2D inputs\n\nmanifest.jsonl is the official easy list. states/ contains only selected original initial states. samples.json fixes the first8pilot and next2development episodes without outcome screening.')
        directory(DATA/'states','# Official initial states\n\nOne original JSON per selected episode seed; filenames identify each source episode. Hidden grid data is used only by the simulator and CPU audit.')
        fetch(META,DATA/'manifest.jsonl')
        items=[json.loads(l) for l in (DATA/'manifest.jsonl').read_text().splitlines()];assert len(items)==70
        def item(args):
            i,s=args;path=DATA/'states'/f"{s['episode_seed']}.json"
            remote=f"initial_states_easy/maze_2d__easy/seed{s['seed']}_episode{s['episode_seed']}/initial_state.json"
            fetch(remote,path)
            return dict(**s,rank=i,task_id=f"maze2d-easy-{s['episode_seed']}",initial_state=str(path),source_path=remote,
                initial_state_sha256=digest(path),role='pilot' if i<8 else 'development')
        with ThreadPoolExecutor(max_workers=4) as pool:samples=list(pool.map(item,enumerate(items[:10])))
        write(DATA/'samples.json',samples,exclusive=True)
        write(DATA/'source.json',dict(repository='VisGym/inference-dataset',revision=REVISION,manifest=META,
            manifest_sha256=digest(DATA/'manifest.jsonl'),selection='first8pilot,next2development; no outcome screening'),exclusive=True)
        subprocess.run([ENV/'bin/python','-B',__file__,'check','--run-dir',out],check=True,cwd=ROOT)
        packages=subprocess.check_output(['uv','pip','freeze','--python',str(ENV/'bin/python')],text=True)
        (out/'results/packages.txt').write_text(packages)
        checks=json.loads((out/'results/transition-checks.json').read_text())
        result=dict(source_commit=actual,dataset_revision=REVISION,samples=samples,transition_checks=checks,
            check_count=len(checks),cpu_python=str(ENV/'bin/python'))
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result))
    return code


def prepare():
    out,run=archive('smoke','visgym-maze-environment')
    directory(out/'results','# Maze CPU checks\n\nInitial/solved renders, exact transition probes, solver-only positive controls and environment lock. No GPU inference.')
    directory(ENV,'# VisGym Maze CPU environment\n\nMinimal isolated Python environment with pinned numerical/rendering packages and a .pth to the unmodified VisGym checkout. bin/ and lib/ are package-managed. Model inference remains in qwen-msd.')
    run.update(purpose='Install and verify official Maze2D easy renders, four direction transitions, collision feedback, failed stop and shortest-path success before model inference.',
        source_commit=COMMIT,dataset_revision=REVISION,budget=dict(gpu_count=0,selected_tasks=10,download_retries=0,wall_clock_limit=None),
        selection='First8official easy episodes for pilot, next2for protocol development. No success-based selection.',
        source_hashes={str(p):digest(p) for p in [Path(__file__),ROOT/'sdbench/maze_agent.py']})
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','check']);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='execute':raise SystemExit(execute(a.run_dir))
    else:check(a.run_dir)
