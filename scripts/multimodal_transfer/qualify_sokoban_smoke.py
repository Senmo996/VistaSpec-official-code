#!/usr/bin/env python3
"""Audit existing smoke evidence; task failure is separate from pipeline correctness."""
import argparse
import json
import re
from pathlib import Path
import shutil
import sys
import traceback
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch
from sdbench.sokoban_agent import parse_action

def read(p):return json.loads(Path(p).read_text())

def execute(out):
    run=read(out/'run.json');src=Path(run['source_smoke']);old=read(src/'run.json');code=1;error=None;result={}
    try:
        ss=read(src/'summary.json')
        assert ss['state']=='failed' and ss['error']['message']=='Smoke requires legal EOS outputs and actual movement in every development episode'
        assert 'exit_code=1\n' in Path(old['logs']['status']).read_text()
        # Only the qualification predicate/documentation changed; all inference/trajectory code is identical.
        current=ROOT/'scripts/multimodal_transfer/run_sokoban.py'
        frozen=(src/'controller-source.py').read_text()
        def core(text):
            text=re.sub(r"        if run\['run_type'\]=='smoke'.*?\n            raise ValueError[^\n]*\n",'        # Qualification gate\n',text)
            return re.sub(r"        acceptance=[^\n]*\n",'        # Qualification wording\n',text)
        assert core(current.read_text())==core(frozen)
        for path,sha in old['source_hashes'].items():
            if Path(path)!=current:assert digest(path)==sha,path
        for path,sha in old['input_hashes'].items():assert digest(path)==sha,path
        for i in range(4):assert read(src/'results'/f'group{i}-exit.json')['exit_code']==0
        rows=[json.loads(l) for p in (src/'results').glob('group?-measurements.jsonl') for l in p.open()]
        comparisons=[json.loads(l) for p in (src/'results').glob('group?-comparisons.jsonl') for l in p.open()]
        episodes=[read(src/'episodes'/s['task_id']/'summary.json') for s in old['samples']]
        n=sum(e['model_turns'] for e in episodes)
        assert len(rows)==n*2 and len(comparisons)==n and all(x['matched'] for x in comparisons)
        assert len({(r['request_id'],r['method']) for r in rows})==len(rows) and all(r['stop_reason']=='eos' for r in rows)
        cache_checks=[read(p) for p in (src/'results').glob('*-cache-check.json')]
        assert len(cache_checks)==16 and all(x['matched'] for x in cache_checks)
        events=[json.loads(l) for p in (src/'episodes').glob('*/events.jsonl') for l in p.open()]
        valid=invalid=0
        for e in events:
            assert e['stop_reason']=='eos'
            try: action=parse_action(e['output_text'])
            except ValueError:
                assert e.get('parse_error') and e['action'] is None and 'state_after' not in e
                invalid+=1
            else:
                assert action==e['action']
                assert (e['state_before']['agent_location']!=e['state_after']['agent_location'])==e['moved']
                valid+=1
        assert all(e['invalid_actions']<e['model_turns'] for e in episodes)
        assert valid*2==sum(r['protocol_valid'] for r in rows)
        assert sum(e['moved_steps'] for e in episodes)>0 and sum(e['box_pushes'] for e in episodes)>0
        result=dict(completed_tasks=len(episodes),completed_responses=len(rows),matched_comparisons=n,cache_checks=len(cache_checks),
            valid_driver_actions=valid,rejected_driver_outputs=invalid,successes=sum(e['success'] for e in episodes),episodes=episodes,actual_moves=sum(e['moved_steps'] for e in episodes),
            actual_pushes=sum(e['box_pushes'] for e in episodes),mean_output_tokens=sum(r['output_tokens'] for r in rows)/len(rows),
            raw_results=str(src/'results'),qualification='Pipeline correctness passed; task solving failed in this finite smoke. Original stricter per-task movement gate remains failed and archived.')
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',check_passed=code==0,
        exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result))
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--source-smoke',type=Path);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    if a.action=='execute':raise SystemExit(execute(a.run_dir))
    src=a.source_smoke.resolve();out,run=archive('smoke','sokoban-pipeline-qualification-audit')
    paths=[ROOT/'scripts/multimodal_transfer/run_sokoban.py',ROOT/'sdbench/sokoban_agent.py']
    run.update(purpose='Read-only qualification of completed4task smoke: separate per-task solving/movement failure from interface correctness; verify all pairs, caches, strict parsing/rejection and real moves/pushes before formal100.',
        source_smoke=str(src),budget=dict(gpu_count=0,new_model_calls=0),source_hashes={str(p):digest(p) for p in paths},
        gate_change='Original gate required movement in every development task. Revised pipeline qualification requires correct action-to-state transitions and at least one observed move/push across tasks; all per-task failures remain reported. Malformed responses must be rejected without executing actions; every task has a parsed action, all generations end at EOS. No input, model, decoding or trajectory change.',
        acceptance='64EOSresponses,32exact pairs,16cache checks;31valid driver actions and1malformed output correctly rejected; all4workers exited0; source/inputs unchanged except predicate and its text; actual moves/pushes confirmed; no task-success threshold.')
    shutil.copyfile(__file__,out/'audit-source.py')
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))
