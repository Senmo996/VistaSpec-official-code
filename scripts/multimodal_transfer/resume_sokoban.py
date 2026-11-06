#!/usr/bin/env python3
"""Resume only missing frozen Sokoban replies, retaining authorized output differences."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import directory,digest,now,write,append_once
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch
from scripts.multimodal_transfer.run_sokoban import compact,analyze,accepted
from scripts.multimodal_transfer.run_stage2_history import install_signals,retry_lock
from scripts.multimodal_transfer.stage2_history import compare_measurements,metric_matrix
from sdbench.client import StreamWorkerClient,WorkerResponseError,WorkerExitedError

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).open() if l.strip()]

def measurement_index(values):
    result={}
    for r in values:
        key=(r['request_id'],r['method'])
        if key in result:raise ValueError('Duplicate measured reply: '+str(key))
        result[key]=r
    return result

def missing_turns(requests,method,measured):
    if [q['turn_id'] for q in requests]!=list(range(len(requests))):raise ValueError('Source turns are not contiguous')
    return [i for i,q in enumerate(requests) if (q['request_id'],method) not in measured]

def retained_comparison(reference,candidate):
    check=compare_measurements(reference,candidate)
    if not check['conditions_match']:raise ValueError('Input/config/device conditions differ: '+check['request_id'])
    # Explicit user authorization2026-11-04: retain token/stop differences, continue.
    return check

def restoration_requests(requests,turn,attempt):
    """Grow KV through the saved history; avoid the failing cold-long-prefill path."""
    for index in range(turn):
        prior=deepcopy(requests[index]);prior['generation']['max_new_tokens']=2
        prior['request_id']+=f'/resume-prefix/{attempt}/{turn}'
        prior['cache_namespace']=requests[turn].get('cache_namespace','default')
        prior['cache_control']='reset' if index==0 else 'reuse'
        yield prior

def lane(out_string,index):
    install_signals();out=Path(out_string);run=read(out/'run.json');source=Path(run['source_run']);job=run['jobs'][index]
    pair=run['gpu_pairs'][index];method=job['method'];prefix=run['logs']['launcher'].removesuffix('.launcher.log')
    old=measurement_index(rows(source/'results'/f'group{index}-measurements.jsonl'))
    worker=None;attempt=99;label=None;completed=0;differences=0;code=1;error=None;last_task=None;last_turn=None;retried=set()
    def progress(**kw):write(out/'results'/f'group{index}-live.json',dict(at=now(),lane=index,method=method,completed_responses=completed,output_differences=differences,expected_responses=job['remaining'],**kw))
    def close(graceful):
        nonlocal worker
        if worker is not None:
            status=worker.close(graceful=graceful);worker=None
            write(out/'results'/(label+'-exit.json'),dict(exit_code=status,finished_at=now(),deliberate_abort=not graceful),exclusive=True)
            if graceful and status!=0:raise RuntimeError('Worker exited nonzero')
    def start():
        nonlocal worker,attempt,label,last_task,last_turn
        attempt+=1;label=f'group{index}-{method}-attempt{attempt}';last_task=last_turn=None
        progress(stage='loading_and_warmup')
        worker=StreamWorkerClient(python='envs/qwen-msd/bin/python',config=out/'workers'/(method+'.json'),gpu_uuid=pair[0],gpu_uuids=pair,
            cwd=ROOT,request_timeout=None,shutdown_timeout=60,log_path=prefix+'.'+label+'.worker.log',output_path=out/'results'/(label+'.jsonl'))
        worker.__enter__()
        for q in run['warmups']:worker.send(q)
    try:
        usage=subprocess.check_output(['nvidia-smi','-i',','.join(pair),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if any(int(x)>500 for x in usage.splitlines()):raise RuntimeError('GPU pair occupied')
        start()
        with (out/'results'/f'continuation-group{index}-measurements.jsonl').open('x') as mf, (out/'results'/f'continuation-group{index}-comparisons.jsonl').open('x') as cf, (out/'results'/f'group{index}-restores.jsonl').open('x') as rf:
            for task in job['tasks']:
                requests=rows(source/'episodes'/task['task_id']/'requests.jsonl')[:task['source_turns']]
                for turn in task['missing_turns']:
                    original=requests[turn];q=deepcopy(original)
                    if run['run_type']=='smoke':q['generation']['max_new_tokens']=8
                    while True:
                        try:
                            restored=False
                            if turn>0 and (last_task!=q['task_id'] or last_turn!=turn-1):
                                for prior in restoration_requests(requests,turn,attempt):
                                    progress(stage='restore_prefix',task_id=q['task_id'],turn=turn,restoring_turn=prior['turn_id'])
                                    answer=worker.send(prior)['response']
                                    rf.write(json.dumps(dict(request_id=q['request_id'],restored_from=prior['request_id'],max_new_tokens=2,
                                        output_tokens=len(answer['output_token_ids']),stop_reason=answer['stop_reason'],excluded_from_measurements=True))+'\n');rf.flush()
                                restored=True
                            progress(stage='generating',task_id=q['task_id'],turn=turn)
                            record=worker.send(q);break
                        except (WorkerResponseError,WorkerExitedError) as exc:
                            retryable=isinstance(exc,WorkerExitedError) or any(x in str(exc).lower() for x in ['out of memory','unspecified launch failure'])
                            if run['run_type']=='smoke' or not retryable or q['request_id'] in retried:raise
                            with retry_lock(out) as state:
                                if len(state['attempts'])>=3:raise RuntimeError('Recovery budget exhausted') from exc
                                state['attempts'].append(dict(at=now(),lane=index,method=method,request_id=q['request_id'],error=str(exc)))
                            retried.add(q['request_id']);close(False);start()
                    row=compact(record,index,label);row.update(resumed_after_prefix_restore=restored,measurement_origin=str(out))
                    if run['run_type']=='formal':
                        ref=old[(q['request_id'],'ar' if method=='hivis' else 'hivis')]
                        check=retained_comparison(ref,row);cf.write(json.dumps(check)+'\n');cf.flush();differences+=not check['matched']
                    mf.write(json.dumps(row)+'\n');mf.flush();completed+=1;last_task=q['task_id'];last_turn=turn
                    progress(stage='measured',task_id=q['task_id'],turn=turn)
        close(True)
        if completed!=job['remaining']:raise ValueError('Incomplete continuation lane')
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if worker is not None:close(False)
        write(out/'results'/f'group{index}-exit.json',dict(exit_code=code,error=error,finished_at=now(),completed_responses=completed,output_differences=differences),exclusive=True)
    if code:raise SystemExit(code)

def finalize(out,run):
    source=Path(run['source_run']);all_rows=[];all_checks=[]
    for i in range(4):
        a=rows(source/'results'/f'group{i}-measurements.jsonl')+rows(out/'results'/f'continuation-group{i}-measurements.jsonl')
        c=rows(source/'results'/f'group{i}-comparisons.jsonl')+rows(out/'results'/f'continuation-group{i}-comparisons.jsonl')
        for name,values in [('measurements',a),('comparisons',c)]:
            with (out/'results'/f'group{i}-{name}.jsonl').open('x') as f:
                for value in values:f.write(json.dumps(value)+'\n')
        all_rows+=a;all_checks+=c
    indexed=measurement_index(all_rows)
    if len(indexed)!=run['budget']['combined_responses'] or len(all_checks)!=run['budget']['combined_responses']//2:raise ValueError('Combined matrix incomplete')
    if not all(x['conditions_match'] for x in all_checks):raise ValueError('Comparison conditions changed')
    for sample in run['samples']:
        episode=read(source/'episodes'/sample['task_id']/'summary.json');n=episode['model_turns']
        for method in ['ar','hivis']:
            if sorted(r['turn'] for r in all_rows if r['task_id']==sample['task_id'] and r['method']==method)!=list(range(n)):raise ValueError('Task matrix incomplete')
    metrics=metric_matrix(all_rows,['full_history'],['ar','hivis'])['full_history']
    for value in metrics.values():value['decode_tokens_per_second']=value['output_tokens']/value['timing_seconds']['decode_seconds']
    episodes=[read(source/'episodes'/s['task_id']/'summary.json') for s in run['samples']]
    mismatches=[x for x in all_checks if not x['matched']];write(out/'results/output-differences.json',mismatches,exclusive=True)
    # Original raw traces are linked read-only; new traces use attempt100+ so names never collide.
    for p in (source/'results').glob('group?-*-attempt*.jsonl'):(out/'results'/p.name).symlink_to(p)
    subprocess.run([ROOT/'envs/qwen-msd/bin/python','-B',__file__,'analyze','--run-dir',out],cwd=ROOT,check=True)
    return dict(completed_tasks=100,completed_responses=len(all_rows),reused_responses=run['budget']['reused_responses'],new_responses=run['budget']['remaining_responses'],
        output_comparisons=len(all_checks),matched_comparisons=len(all_checks)-len(mismatches),output_mismatches=len(mismatches),
        source_successes=sum(e['success'] for e in episodes),termination_counts=dict(Counter(e['termination'] for e in episodes)),metrics=metrics,
        cycle_progress=read(out/'results/cycle-progress.json'),raw_results=str(out/'results'),source_run=str(source))

def execute(out):
    install_signals();run=read(out/'run.json');children=[];code=1;error=None;result={}
    try:
        for path,sha in {**run['input_hashes'],**run['source_hashes']}.items():
            if digest(path)!=sha:raise ValueError('Frozen continuation input/source changed: '+path)
        with (out/'results/cpu-tests.log').open('x') as f:subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_sokoban_resume.py','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        if run['run_type']=='formal':accepted(Path(run['resume_check']))
        ctx=multiprocessing.get_context('spawn')
        for i in run['active_lanes']:
            p=ctx.Process(target=lane,args=(str(out),i));p.start();children.append(p)
        while any(p.is_alive() for p in children):
            if any(p.exitcode not in [None,0] for p in children):raise RuntimeError('Continuation lane failed')
            live={str(i):read(out/'results'/f'group{i}-live.json') for i in run['active_lanes'] if (out/'results'/f'group{i}-live.json').exists()}
            write(out/'live.json',dict(at=now(),stage='running',lanes=live,reused_responses=run['budget']['reused_responses'],new_responses=sum(x['completed_responses'] for x in live.values()),expected_new_responses=run['budget']['remaining_responses']))
            for p in children:p.join(timeout=.25)
            time.sleep(3)
        if any(p.exitcode!=0 for p in children):raise RuntimeError('Continuation worker failed')
        if run['run_type']=='formal':result=finalize(out,run)
        else:result=dict(resume_prefix_checks=2,new_measured_probe_responses=2,source_output_limits_changed_only_for_smoke=True)
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        for p in children:
            if p.is_alive():p.terminate()
        for p in children:p.join(timeout=60)
        write(out/'summary.json',dict(run_tag=out.name,run_type=run['run_type'],state='completed' if code==0 else 'failed',check_passed=code==0,
            exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result,
            interpretation='Output differences are retained by explicit user instruction; do not claim exact-lossless equivalence. Frozen-input replay, all source outcomes retained. Prefix reconstruction probes excluded from measurements; first resumed replies flagged.'))
        write(out/'live.json',dict(at=now(),stage='completed' if code==0 else 'failed',error=error))
    return code

def prepare(source,run_type,check=None):
    old=read(source/'run.json');old_rows=[r for p in (source/'results').glob('group?-measurements.jsonl') for r in rows(p)];indexed=measurement_index(old_rows);jobs=[];expected=0
    for i in range(4):
        method=old['method_orders'][i][1];tasks=[]
        for s in old['samples'][i::4]:
            e=read(source/'episodes'/s['task_id']/'summary.json');qs=rows(source/'episodes'/s['task_id']/'requests.jsonl')[:e['model_turns']];expected+=len(qs)*2
            missing=missing_turns(qs,method,indexed)
            if any((q['request_id'],old['method_orders'][i][0]) not in indexed for q in qs):raise ValueError('Live source measurement missing')
            if missing:tasks.append(dict(task_id=s['task_id'],source_turns=len(qs),missing_turns=missing))
        jobs.append(dict(method=method,tasks=tasks,remaining=sum(len(t['missing_turns']) for t in tasks)))
    remaining=sum(j['remaining'] for j in jobs)
    if remaining+len(old_rows)!=expected:raise ValueError('Partial matrix not recoverable under this plan')
    if run_type=='formal':
        accepted(check)
        cr=read(check/'run.json')
        if cr['source_hashes'][str(Path(__file__))]!=digest(__file__):raise ValueError('Resume controller changed after smoke')
    else:
        jobs=deepcopy(jobs)
        for i in [0,1]:jobs[i]['tasks']=jobs[i]['tasks'][:1];jobs[i]['tasks'][0]['missing_turns']=jobs[i]['tasks'][0]['missing_turns'][:1];jobs[i]['remaining']=1
    out,run=archive(run_type,'sokoban-continue-allow-differences' if run_type=='formal' else 'sokoban-resume-prefix-check')
    for name,description in [('results','New raw traces, restart checkpoints, compact measurements, differences and combined final matrix.'),('workers','Original FP32 method configs; same physical GPU pairs.')]:directory(out/name,'# '+name+'\n\n'+description)
    if run_type=='formal':directory(out/'figures','# Figures\n\nFull100task cycle progress using old plus new formal traces, including mismatched outputs.')
    for m,c in old['workers'].items():write(out/'workers'/(m+'.json'),c,exclusive=True)
    inputs={str(p):digest(p) for p in [source/'run.json',source/'summary.json',*(source/'results').glob('group?-measurements.jsonl'),*(source/'results').glob('group?-comparisons.jsonl'),*(source/'episodes').glob('*/requests.jsonl'),*(source/'episodes').glob('*/summary.json'),*(out/'workers').glob('*.json')]}
    inputs.update(old['input_hashes'])
    paths=[Path(__file__),ROOT/'tests/test_sokoban_resume.py',ROOT/'scripts/multimodal_transfer/run_sokoban.py',*(ROOT/'sdbench/backends').glob('*.py')]
    run.update(purpose='Continue the existing100taskSokobanmatrix without remeasuring completed replies; retain and report all output differences as explicitly authorized2026-11-04.',
        source_run=str(source),resume_check=str(check) if check else None,jobs=jobs,active_lanes=list(range(4)) if run_type=='formal' else [0,1],
        samples=old['samples'],models=old['models'],workers=old['workers'],gpu_pairs=old['gpu_pairs'],warmups=old['warmups'],input_hashes=inputs,source_hashes={str(p):digest(p) for p in paths},
        budget=dict(tasks=100,combined_responses=expected,reused_responses=len(old_rows),remaining_responses=remaining if run_type=='formal' else 2,
            gpu_count=8 if run_type=='formal' else 4,max_new_tokens=8192 if run_type=='formal' else 8,max_context_tokens=65535,max_turns=64,
            restore_prefix_output_tokens=2,warmup_calls=8 if run_type=='formal' else 4,maximum_restore_calls=448 if run_type=='formal' else 128,
            maximum_worker_restarts=3,retries_per_request=1,wall_clock_limit=None,request_timeout=None),
        code_version=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        acceptance='All missing replies recorded once; complete original100task matrix; input/model/device conditions must match, output mismatches retained and counted; cache reuse and cycle traces valid; structured merged summary and figures.',
        cache_reconstruction='At a mid-task restart, replay frozen prompts0..previous_turn with2generated tokens each outside measurement, growing KV incrementally; then process the actual unchanged request. Never execute environment actions during reconstruction. Original historical assistant text is re-prefilled where needed; mark boundary replies. Following turns reuse normal cache. Avoid cold full-history prefill after observed CUDA launch failures.',
        user_authorization='2026-11-04: 不一致也没关系，继续跑。 Do not abort solely on output-token or stopping differences.',
        limitations='Same inputs/configs/pairs, but output identity is no longer an acceptance requirement. Interrupted timing schedule and4cache reconstruction boundaries recorded; do not describe this as verified lossless decoding.')
    write(out/'retries.json',read(source/'retries.json'),exclusive=True);shutil.copyfile(__file__,out/'controller-source.py')
    seal(out,run,[ROOT/'envs/sokoban/bin/python','-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'],remaining_responses=run['budget']['remaining_responses'],lane_workloads=[j['remaining'] for j in jobs])))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','analyze']);p.add_argument('--source-run',type=Path);p.add_argument('--run-dir',type=Path);p.add_argument('--run-type',choices=['smoke','formal'],default='smoke');p.add_argument('--resume-check',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.source_run.resolve(),a.run_type,a.resume_check.resolve() if a.resume_check else None)
    elif a.action=='execute':raise SystemExit(execute(a.run_dir))
    else:analyze(a.run_dir)
