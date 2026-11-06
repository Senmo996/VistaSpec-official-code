#!/usr/bin/env python3
"""Start formal100immediately after the separately archived4task smoke succeeds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch

def execute(out):
    run=json.loads((out/'run.json').read_text());code=1;error=None;children={}
    try:
        def start(kind,check=None):
            cmd=[sys.executable,'-B',str(ROOT/'scripts/multimodal_transfer/run_sokoban.py'),'prepare','--run-type',kind,'--environment-check',run['environment_check']]
            if check:cmd+=['--protocol-check',check]
            result=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,check=True)
            print(result.stdout,flush=True)
            return json.loads(result.stdout.strip().splitlines()[-1])
        children['smoke']=start('smoke');write(out/'children.json',children)
        status=Path(children['smoke']['logs']['status'])
        while not status.exists():
            s=subprocess.run(['tmux','has-session','-t',children['smoke']['tmux_session']],capture_output=True)
            if s.returncode and not status.exists():raise RuntimeError('Smoke session vanished without exit status')
            time.sleep(3)
        if 'exit_code=0\n' not in status.read_text():raise RuntimeError('Smoke failed; formal run withheld; see child logs')
        children['formal']=start('formal',children['smoke']['run_dir']);write(out/'children.json',children)
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='formal_launched' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],children=children,error=error,
        note='Orchestration result only; formal completion/metrics live in the formal child summary.'))
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--environment-check',type=Path);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    if a.action=='execute':raise SystemExit(execute(a.run_dir))
    out,run=archive('smoke','sokoban-validate-then-formal100')
    run.update(purpose='User-authorized pipeline:4disjoint development trajectories, then immediately start independent formal100if validation passes; no additional permission or wall-clock limit.',
        environment_check=str(a.environment_check.resolve()),budget=dict(smoke_tasks=4,smoke_turns=8,formal_tasks=100,formal_turns=64,gpu_count=8,methods=['ar','hivis'],max_new_tokens=8192,max_context_tokens=65535,wall_clock_limit=None))
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))
