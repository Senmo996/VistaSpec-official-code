#!/usr/bin/env python3
"""Freeze100distinct VAGEN Sokoban rooms and validate simulator/renderer offline."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import directory,digest,now,write,append_once
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch
COMMIT='41df5e7dc4cd6d75b1d38244208d6931382d7bca'
GYM_COMMIT='8e06e44e8bf3bb8bc73eeb1e7f0354508ce3fc89'
SOURCE=ROOT/'third_party/VAGEN'
GYM=ROOT/'third_party/gym-sokoban'
ENV=ROOT/'envs/sokoban'
DATA=ROOT/'outputs/data/sokoban/vagen-6x6-box1-min5-v1'


def check(out):
    import numpy as np
    from sdbench.sokoban_agent import upstream,FrozenSokoban,save_image
    directory(DATA.parent,'# Sokoban data\n\nVersioned generated maps, provenance and independent CPU solutions; model workers receive screenshots only.')
    directory(DATA,'# Frozen VAGEN Sokoban maps\n\nsamples.json fixes100formal and4smoke maps; states/ stores original generated integer grids. provenance.json records generator versions, seeds and layout deduplication. No inference-based selection.')
    directory(DATA/'states','# Sokoban initial states\n\nOne JSON per accepted seed. These grids are simulator inputs, never model text inputs.')
    mod=upstream();seen=set();samples=[];checks=[];excluded=[]
    for role,start,count in [('formal',20000,100),('smoke',90000,4)]:
        n=0
        for seed in range(start,start+500):
            env=mod.PatchedSokobanEnv(dim_room=(6,6),max_steps=64,num_boxes=1,reset=False)
            env.reset(seed=seed,min_solution_steps=(5,64),reset_seed_max_tries=256,min_solution_bfs_max_depth=64)
            state=dict(room_fixed=env.room_fixed.tolist(),room_state=env.room_state.tolist())
            key=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
            if key in seen:
                excluded.append(dict(role=role,seed=seed,reason='duplicate_initial_layout',layout_hash=key));env.close();continue
            path=mod.get_shortest_action_path(env.room_fixed,env.room_state,MAX_DEPTH=64)
            if not 5<=len(path)<=64:raise ValueError('Generator exhausted budget without satisfying difficulty')
            # Generation and restoration must yield byte-identical raw pixels.
            restored=FrozenSokoban(state);raw=restored.render()
            assert raw.shape==(96,96,3) and np.array_equal(raw,env.render(mode='rgb_array'))
            assert not env._check_if_all_boxes_on_target()
            probe=[]
            for a in range(1,5):
                test=FrozenSokoban(state);before=test.get_init_state();_,_,_,_,info=test.step(a)
                after=test.get_init_state();moved=before['agent_location']!=after['agent_location']
                assert moved==bool(info['action.moved_player']);probe.append(dict(action=a,moved=moved,pushed=bool(info['action.moved_box'])));test.close()
            pushes=0
            for i,a in enumerate(path):
                _,reward,done,truncated,info=restored.step(a);pushes+=int(info['action.moved_box'])
                assert done==(i==len(path)-1) and not truncated
            assert done and info['all_boxes_on_target'] and pushes>0
            tid=f'sokoban-s{seed}';statepath=DATA/'states'/(tid+'.json');write(statepath,state,exclusive=True)
            save_image(raw,out/'results'/(tid+'.png'))
            if role=='smoke':save_image(restored.render(),out/'results'/(tid+'-solved.png'))
            item=dict(task_id=tid,seed=seed,rank=n,role=role,initial_state=str(statepath),initial_state_sha256=digest(statepath),layout_sha256=key)
            samples.append(item);checks.append(dict(task_id=tid,role=role,shortest_solution=path,shortest_moves=len(path),pushes=pushes,direction_probes=probe,passed=True))
            seen.add(key);n+=1;env.close();restored.close()
            print(json.dumps(dict(role=role,completed=n,seed=seed,shortest_moves=len(path))),flush=True)
            if n==count:break
        if n!=count:raise ValueError('Candidate map budget exhausted')
    write(DATA/'samples.json',samples,exclusive=True)
    write(DATA/'provenance.json',dict(vagen_commit=COMMIT,gym_sokoban_commit=GYM_COMMIT,dimension=[6,6],boxes=1,
        shortest_solution_range=[5,64],max_steps=64,max_candidate_seeds_per_role=500,generator_retries_per_seed=256,
        seed_selection='ascending seeds from20000formal and90000smoke; distinct initial layouts; no model output filtering',
        excluded=excluded,render=dict(raw=[96,96],model=[384,384],resize='nearest-neighbor4x')),exclusive=True)
    write(out/'results/transition-checks.json',checks,exclusive=True)


def execute(out):
    run=json.loads((out/'run.json').read_text());code=1;error=None;result={}
    try:
        for root,expected in [(SOURCE,COMMIT),(GYM,GYM_COMMIT)]:
            assert subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()==expected
            assert not subprocess.check_output(['git','-C',root,'status','--porcelain'],text=True).strip()
        if not (ENV/'bin/python').exists():subprocess.run(['uv','venv','--allow-existing','--python',ROOT/'envs/qwen-msd/bin/python',ENV],check=True)
        subprocess.run(['uv','pip','install','--python',ENV/'bin/python','numpy==2.2.6','pillow==11.3.0','gym==0.26.2','imageio==2.37.2','setuptools==75.8.0','tqdm==4.67.1','requests==2.32.5'],check=True)
        site=subprocess.check_output([ENV/'bin/python','-c','import site;print(site.getsitepackages()[0])'],text=True).strip()
        (Path(site)/'gym-sokoban-source.pth').write_text(str(GYM)+'\n')
        subprocess.run([ENV/'bin/python','-B','-u',__file__,'check','--run-dir',out],check=True,cwd=ROOT)
        (out/'results/packages.txt').write_text(subprocess.check_output(['uv','pip','freeze','--python',ENV/'bin/python'],text=True))
        checks=json.loads((out/'results/transition-checks.json').read_text());samples=json.loads((DATA/'samples.json').read_text())
        result=dict(samples=samples,check_count=len(checks),formal_maps=100,development_maps=4,
            shortest_moves=dict(min=min(x['shortest_moves'] for x in checks),max=max(x['shortest_moves'] for x in checks)),data_dir=str(DATA))
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',check_passed=code==0,
        exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result))
    return code


def prepare():
    out,run=archive('smoke','sokoban-environment-map100')
    directory(out/'results','# CPU validation\n\n104frozen initial renders and simulator positive controls; solutions are audit-only and not model inputs.')
    directory(ENV,'# Sokoban CPU environment\n\nIsolated dependencies for unmodified gym-sokoban and VAGEN map generation. Package-managed bin/lib; .pth points to gym-sokoban. Model inference stays in qwen-msd.')
    run.update(purpose='Pin VAGEN Sokoban and gym-sokoban; freeze100distinct formal maps and4disjoint development maps, verify rendering, pushes and solved termination without model inference.',
        source_commit=COMMIT,gym_commit=GYM_COMMIT,budget=dict(gpu_count=0,maps=104,candidate_seeds_per_role=500,generator_retries=256,bfs_depth=64,wall_clock_limit=None),
        source_hashes={str(p):digest(p) for p in [Path(__file__),ROOT/'sdbench/sokoban_agent.py']})
    import shutil
    shutil.copyfile(__file__,out/'prepare-source.py')
    shutil.copyfile(ROOT/'sdbench/sokoban_agent.py',out/'agent-source.py')
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','check']);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='execute':raise SystemExit(execute(a.run_dir))
    else:check(a.run_dir)
