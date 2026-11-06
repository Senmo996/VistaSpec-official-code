#!/usr/bin/env python3
"""Isolate cold/repeated and previous-turn-restored outputs at a frozen mismatch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import traceback
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import directory,digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch
from sdbench.client import StreamWorkerClient

def read(p):return json.loads(Path(p).read_text())

def execute(out):
    run=read(out/'run.json');code=1;error=None;results=[]
    try:
        for path,sha in {**run['input_hashes'],**run['source_hashes']}.items():
            if digest(path)!=sha:raise ValueError('Frozen input/source changed: '+path)
        original=read(out/'originals.json')
        def group(index):
            spec=run['groups'][index];pair=run['gpu_pairs'][index];rows=[]
            write(out/f'group{index}-live.json',dict(stage='loading',at=now(),**spec))
            with StreamWorkerClient(python='envs/qwen-msd/bin/python',config=out/'workers'/f'group{index}.json',
                gpu_uuid=pair[0],gpu_uuids=pair,cwd=ROOT,request_timeout=None,shutdown_timeout=60,
                log_path=run['logs']['launcher']+f'.group{index}.worker.log',output_path=out/'results'/f'group{index}.jsonl') as worker:
                for i,q in enumerate(read(out/f'group{index}-requests.json')):
                    write(out/f'group{index}-live.json',dict(stage='generating',at=now(),index=i,turn=q['turn_id'],**spec))
                    r=worker.send(q)['response'];tokens=r['output_token_ids'];refs=original[str(q['turn_id'])]
                    row=dict(group=index,condition=spec['condition'],method=spec['method'],index=i,turn=q['turn_id'],
                        tokens=tokens,output=r['output_text'],stop_reason=r['stop_reason'],input_tokens=r['metadata']['input']['input_token_count'],
                        cache=r['metadata']['execution']['cross_turn_cache'],timings=r['timings'],
                        matches_original={m:tokens==v['tokens'] and r['stop_reason']==v['stop_reason'] for m,v in refs.items()})
                    rows.append(row);print(json.dumps({k:v for k,v in row.items() if k not in ['tokens','cache','timings']},ensure_ascii=False),flush=True)
                    write(out/f'group{index}-live.json',dict(stage='generated',at=now(),index=i,turn=q['turn_id'],**spec))
            return rows
        with ThreadPoolExecutor(max_workers=4) as pool:
            fs=[pool.submit(group,i) for i in range(4)]
            for f in fs:results.extend(f.result())
        if len(results)!=8:raise ValueError('Incomplete8request matrix')
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    comparisons=[]
    targets=[r for r in results if r['turn']==53]
    for i,a in enumerate(targets):
        for b in targets[i+1:]:
            comparisons.append(dict(a=[a['group'],a['index']],b=[b['group'],b['index']],
                tokens_equal=a['tokens']==b['tokens'],stop_equal=a['stop_reason']==b['stop_reason']))
    write(out/'summary.json',dict(run_tag=out.name,run_type='debug',state='completed' if code==0 else 'failed',check_passed=code==0,
        exit_code=code,finished_at=now(),logs=run['logs'],error=error,results=results,comparisons=comparisons,issue_resolved=False,
        note='Diagnostic completion is not lossless qualification or approval to resume formal. Restoring turn52 from cold need not reproduce54turn accumulated floating-point history.'))
    return code

def prepare(source):
    previous=read(source/'run.json');out,run=archive('debug','sokoban-output-mismatch-cold-warm')
    directory(out/'results','# Diagnostic responses\n\nRaw responses and cycles for8requests; not formal performance samples.')
    directory(out/'workers','# Diagnostic configs\n\nOriginal AR/HiViS FP32 configs, unchanged8192output and65535context;4separate GPU pairs.')
    qs={q['turn_id']:q for l in (source/'episodes/sokoban-s20030/requests.jsonl').open() if (q:=json.loads(l))['turn_id'] in [52,53]}
    originals={str(i):{} for i in [52,53]}
    for path in (source/'results').glob('group2-*-attempt*.jsonl'):
        for line in path.open():
            if 'sokoban-s20030/turn-05' not in line:continue
            r=json.loads(line)['response'];q=r['request']
            if q['task_id']=='sokoban-s20030' and q['turn_id'] in [52,53]:
                originals[str(q['turn_id'])][r['method']]=dict(tokens=r['output_token_ids'],stop_reason=r['stop_reason'],output=r['output_text'])
    assert all(set(v)=={'ar','hivis'} for v in originals.values())
    write(out/'originals.json',originals,exclusive=True);inputs={};groups=[]
    for i,(method,condition) in enumerate([('ar','cold_repeat'),('hivis','cold_repeat'),('ar','restore_previous'),('hivis','restore_previous')]):
        write(out/'workers'/f'group{i}.json',previous['workers'][method],exclusive=True);items=[]
        for j,turn in enumerate([53,53] if condition=='cold_repeat' else [52,53]):
            q=deepcopy(qs[turn]);q.update(request_id=f'diagnose/group{i}/{j}/turn{turn}',cache_namespace='diagnostic')
            if condition=='cold_repeat':q['cache_control']='reset'
            items.append(q)
            for m in q['messages']:
                for b in m['content'] if isinstance(m['content'],list) else []:
                    if b['type']=='image':inputs[b['path']]=digest(b['path'])
        write(out/f'group{i}-requests.json',items,exclusive=True);groups.append(dict(method=method,condition=condition))
    inputs.update({str(p):digest(p) for p in [out/'originals.json',*out.glob('*-requests.json'),*(out/'workers').glob('*.json')]})
    run.update(purpose='Diagnose the first Sokoban AR/HiViS token mismatch at task20030turn53using unchanged frozen full-history inputs; separate cold repeatability from previous-turn KV restoration.',
        source_run=str(source),groups=groups,gpu_pairs=previous['gpu_pairs'],input_hashes=inputs,
        source_hashes={str(p):digest(p) for p in [Path(__file__),*(ROOT/'sdbench/backends').glob('*.py')]},
        budget=dict(gpu_count=8,requests=8,max_new_tokens=8192,max_context_tokens=65535,automatic_retries=0,request_timeout=None,wall_clock_limit=None),
        acceptance='8complete raw records and pairwise token/stop comparisons, reporting mismatches rather than hiding them; do not overwrite formal records or resume formal automatically.')
    shutil.copyfile(__file__,out/'diagnostic-source.py');seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--source-run',type=Path);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.source_run.resolve())
    else:raise SystemExit(execute(a.run_dir))
