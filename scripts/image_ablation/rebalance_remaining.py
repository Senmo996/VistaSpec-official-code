#!/usr/bin/env python3
"""Resume only missing EAGLE-3 cells on four pairs, retaining hardware provenance."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import fcntl
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.image_ablation.ablation_runs import archive, seal, launch
from scripts.image_ablation.image_ablation import (CONDITIONS, METHODS, analysis_turns,
    compare_measurements, measurement, metric_matrix, paired_bootstrap, with_stop_rule)
from scripts.image_ablation.run_image_ablation import (condition_order, install_signals,
    model_identities, select_pairs)
from sdbench.client import StreamWorkerClient, WorkerError, WorkerResponseError


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def source_rows(source):
    run = json.loads((source/'run.json').read_text())
    rows = []
    for p in sorted((source/'results').glob('group?-measurements.jsonl')):
        for number, row in enumerate(read_rows(p), 1):
            row.update(physical_gpu_pair=run['gpu_pairs'][row['lane']], source_run=str(source),
                       source_measurements=str(p), source_line=number, inherited=True)
            rows.append(row)
    index_rows(rows)
    return rows


def index_rows(rows):
    index = {}
    for row in rows:
        key = (row['request_id'], row['method'])
        if key in index:
            raise ValueError('Duplicate measured cell: '+str(key))
        index[key] = row
    return index


def compare_cross_pair(a, b):
    """Input/output checks stay exact; physical-pair differences are explicit."""
    result = compare_measurements(a, b)
    result['conditions_match'] = all(a[k] == b[k] for k in
        ('request_id', 'request_fingerprint', 'comparison_fingerprint', 'condition'))
    result['matched'] = result['conditions_match'] and result['tokens_match'] and result['stop_match']
    result.update(same_physical_pair=a['physical_gpu_pair']==b['physical_gpu_pair'],
                  reference_gpu_pair=a['physical_gpu_pair'], candidate_gpu_pair=b['physical_gpu_pair'])
    return result


def pending_jobs(source, rows):
    run = json.loads((source/'run.json').read_text())
    manifest = json.loads(Path(run['manifest']).read_text())
    index = index_rows(rows)
    factors = {}
    for c in CONDITIONS:
        measured = [r for r in rows if r['method']=='eagle3' and r['condition']==c]
        factors[c] = sum(r['model_seconds'] for r in measured)/sum(
            index[r['request_id'], 'ar']['model_seconds'] for r in measured)
    jobs, planned = [], set()
    for task in manifest['tasks']:
        old_lane = task['rank'] % len(run['gpu_pairs'])
        for item in read_rows(task['task_file']):
            item = with_stop_rule(item, run['repetition_stop'])
            missing, existing_pairs = [], []
            for c in condition_order(task, item['turn'], old_lane):
                rid = item['conditions'][c]['request_id']
                planned.update((rid,m) for m in METHODS)
                if any((rid,m) not in index for m in ('ar','dflash')):
                    raise ValueError('This continuation requires all AR/DFlash cells already measured')
                if (rid,'eagle3') not in index:
                    missing.append(c)
                else:
                    existing_pairs.append(index[rid,'eagle3']['physical_gpu_pair'])
            if missing:
                if len(existing_pairs)>1 and existing_pairs[0]!=existing_pairs[1]:
                    raise ValueError('Existing conditions have different hardware')
                jobs.append(dict(task=task, item=item, conditions=missing, source_lane=old_lane,
                    forced_pair=existing_pairs[0] if existing_pairs else None,
                    predicted_seconds=sum(index[item['conditions'][c]['request_id'],'ar']['model_seconds']*factors[c] for c in missing)))
    if set(index)-planned:
        raise ValueError('Source contains unplanned cells')
    if len(rows)+sum(len(j['conditions']) for j in jobs)!=manifest['measured_responses']:
        raise ValueError('Continuation accounting does not match frozen budget')
    return jobs, manifest


def allocate(jobs, pairs):
    """LPT by already measured AR work, keeping both conditions on one pair."""
    lanes = [[] for _ in pairs]; costs = [0.0]*len(pairs)
    ordered=sorted(jobs,key=lambda j:(j['forced_pair'] is None,-j['predicted_seconds'],j['task']['rank'],j['item']['turn']))
    for job in ordered:
        lane=pairs.index(job['forced_pair']) if job['forced_pair'] is not None else min(range(len(pairs)),key=lambda x:(costs[x],x))
        lanes[lane].append(job); costs[lane]+=job['predicted_seconds']
    for entries in lanes:
        entries.sort(key=lambda j:(j['task']['rank'],j['item']['turn']))
    return lanes,costs


def verify_source(source):
    run=json.loads((source/'run.json').read_text())
    for p,h in run['source_hashes'].items():
        if digest(ROOT/p)!=h: raise ValueError('Source code changed: '+p)
    for p,h in run['input_hashes'].items():
        if digest(p)!=h: raise ValueError('Frozen input changed: '+p)
    if model_identities()!=run['model_identities']: raise ValueError('Model identities changed')
    return run


def worker_lane(out_path, lane):
    install_signals(); out=Path(out_path); run=json.loads((out/'run.json').read_text())
    jobs=json.loads((out/'jobs'/f'group{lane}.json').read_text()); pair=run['gpu_pairs'][lane]
    ref=index_rows(source_rows(Path(run['reference_run'])))
    worker=None; attempt=-1; completed=failed=checks=mismatches=0; code=1; error=None
    prefix=run['logs']['launcher'].removesuffix('.launcher.log')
    def progress(stage, **kwargs):
        write(out/'results'/f'group{lane}-live.json',dict(at=now(),lane=lane,stage=stage,
            completed_responses=completed,failed_cells=failed,comparisons=checks,mismatches=mismatches,**kwargs))
    def close(graceful):
        nonlocal worker
        if worker is not None:
            rc=worker.close(graceful=graceful)
            write(out/'results'/f'group{lane}-eagle3-attempt{attempt}-exit.json',dict(exit_code=rc,finished_at=now(),deliberate_abort=not graceful),exclusive=True)
            worker=None
    def start():
        nonlocal worker,attempt
        attempt+=1; label=f'group{lane}-eagle3-attempt{attempt}'
        progress('loading_and_warmup',worker=label)
        worker=StreamWorkerClient(python='envs/gemma/bin/python',config=out/'workers/eagle3.json',
            gpu_uuid=pair[0],gpu_uuids=pair,cwd=ROOT,request_timeout=run['budget']['request_timeout'],
            shutdown_timeout=60,log_path=prefix+'.'+label+'.worker.log',output_path=out/'results'/(label+'.jsonl'))
        worker.__enter__()
        for i,w in enumerate(run['warmups']):
            w=deepcopy(w); w['request_id']=f'{out.name}:{label}:warmup{i}';worker.send(w)
    def spend_restart(reason):
        with (out/'retry.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((out/'retries.json').read_text())
            if len(state['attempts'])>=run['budget']['maximum_worker_restarts_total']:
                raise RuntimeError('Shared remaining restart budget exhausted')
            state['attempts'].append(dict(at=now(),lane=lane,error=str(reason)[:1000]));write(out/'retries.json',state)
    try:
        usage=subprocess.check_output(['nvidia-smi','-i',','.join(pair),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if any(int(x)>500 for x in usage.split()):raise RuntimeError('Assigned pair is occupied: '+usage)
        start()
        with (out/'results'/f'group{lane}-measurements.jsonl').open('x') as dst, \
             (out/'results'/f'group{lane}-comparisons.jsonl').open('x') as cmp, \
             (out/'results'/f'group{lane}-failures.jsonl').open('x') as fail:
            consecutive=0
            for job in jobs:
                task,item=job['task'],job['item']
                for condition in job['conditions']:
                    request=deepcopy(item['conditions'][condition]); original_id=request['request_id']
                    expected=ref.get((original_id,'eagle3')) if run['run_type']=='smoke' else None
                    if expected is not None:
                        request['generation']['max_new_tokens']=64
                        request['request_id']=f'{out.name}:lane{lane}:'+original_id
                        item=deepcopy(item);item['conditions'][condition]=request
                    progress('generating',task_id=task['task_id'],turn=item['turn'],condition=condition)
                    try:
                        for trial in range(2):
                            try:
                                record=worker.send(request);break
                            except (WorkerError,WorkerResponseError) as exc:
                                recoverable=not isinstance(exc,WorkerResponseError) or 'out of memory' in str(exc).lower()
                                if not recoverable or trial or run['run_type']=='smoke':raise
                                close(False);spend_restart(exc);start()
                        row=measurement(record,item,condition,'eagle3',task,lane,f'group{lane}-eagle3-attempt{attempt}')
                        row.update(physical_gpu_pair=pair,source_lane=job['source_lane'],inherited=False,
                                   source_run=run['source_run'],original_request_id=original_id)
                        if expected is not None:
                            want=expected['output_token_ids'][:64]
                            if row['output_token_ids']!=want:raise ValueError('GPU smoke token prefix differs from passed development run')
                            if row['input_tokens']!=expected['input_tokens'] or row['image_count']!=expected['image_count']:
                                raise ValueError('GPU smoke input dimensions changed')
                            reason=expected['stop_reason'] if len(want)<64 else ('eos' if expected['stop_reason']=='eos' and len(expected['output_token_ids'])==64 else 'length')
                            if row['stop_reason']!=reason:raise ValueError('GPU smoke stop reason differs')
                            row['smoke_prefix_exact']=True
                        else:
                            for method in ('ar','dflash'):
                                check=compare_cross_pair(ref[original_id,method],row)
                                cmp.write(json.dumps(check)+'\n');checks+=1;mismatches+=not check['matched']
                            cmp.flush()
                        dst.write(json.dumps(row)+'\n');dst.flush();completed+=1;consecutive=0
                        progress('measured',task_id=task['task_id'],turn=item['turn'],condition=condition)
                    except Exception as exc:
                        traceback.print_exc();failed+=1;consecutive+=1
                        fail.write(json.dumps(dict(at=now(),request_id=original_id,condition=condition,error=str(exc)))+'\n');fail.flush()
                        if run['run_type']=='smoke' or consecutive>=3 or worker is None:raise
            close(True)
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        close(False)
        write(out/'results'/f'group{lane}-exit.json',dict(exit_code=code,error=error,finished_at=now(),completed_responses=completed,failed_cells=failed),exclusive=True)
        progress('completed' if code==0 else 'failed')
    if code:raise SystemExit(code)


def finalize(out, run, codes):
    rows=source_rows(Path(run['source_run']))
    for p in sorted((out/'results').glob('group?-measurements.jsonl')):rows.extend(read_rows(p))
    index=index_rows(rows); manifest=json.loads(Path(run['manifest']).read_text())
    planned=[];checks=[]
    for task in manifest['tasks']:
        for item in read_rows(task['task_file']):
            planned.append(item['source_request_id'])
            for c in CONDITIONS:
                rid=item['conditions'][c]['request_id']
                for m in ('eagle3','dflash'):
                    if (rid,'ar') in index and (rid,m) in index:
                        checks.append(compare_cross_pair(index[rid,'ar'],index[rid,m]))
    kept,coverage=analysis_turns(rows,checks,planned)
    with (out/'results/combined-measurements.jsonl').open('x') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    with (out/'results/combined-comparisons.jsonl').open('x') as f:
        for c in checks:f.write(json.dumps(c)+'\n')
    by_turn=defaultdict(list)
    for row in kept:by_turn[row['source_request_id']].append(row)
    same_pair={t for t,rs in by_turn.items() if len({tuple(r['physical_gpu_pair']) for r in rs})==1}
    eos={t for t,rs in by_turn.items() if all(r['stop_reason']=='eos' for r in rs if r['method']=='ar')}
    scopes={'all_complete':kept,'same_physical_pair':[r for r in kept if r['source_request_id'] in same_pair],
            'both_ar_eos':[r for r in kept if r['source_request_id'] in eos],
            'same_pair_both_ar_eos':[r for r in kept if r['source_request_id'] in same_pair&eos]}
    statistics={}
    for label, selected in scopes.items():
        if not selected:continue
        games={r['task_id']:r['game'] for r in selected}
        statistics[label]=dict(turns=len({r['source_request_id'] for r in selected}),tasks=len(games),
            metrics=metric_matrix(selected),bootstrap=paired_bootstrap(selected,games,
                replicates=run['statistics']['replicates'],seed=run['statistics']['seed']))
    allowed=math.floor(run['acceptance_thresholds']['max_excluded_turn_fraction']*len(planned))
    good=all(c==0 for c in codes) and coverage['excluded_turns']<=allowed
    write(out/'results/comparison.json',dict(coverage=coverage,allowed_excluded_turns=allowed,
        same_pair_turns=len(same_pair),both_ar_eos_turns=len(eos),statistics=statistics,
        hardware_amendment=run['hardware_amendment'],source_reproduction={m:dict(
            responses=sum(r['method']==m and r['condition']=='with_image' for r in rows),
            exact=sum(r['method']==m and r['source_output_exact'] is True for r in rows)) for m in METHODS}),exclusive=True)
    return dict(state='completed' if good else 'completed_with_gaps',check_passed=good,
        completed_responses=len(rows),expected_responses=run['budget']['total_responses'],
        inherited_responses=run['inherited_responses'],new_responses=len(rows)-run['inherited_responses'],
        coverage=coverage,allowed_excluded_turns=allowed,method_counts=dict(Counter(r['method'] for r in rows)),
        same_pair_turns=len(same_pair),hardware_amendment=run['hardware_amendment'],
        raw_results=str(out/'results'),comparison=str(out/'results/comparison.json'))


def execute(out):
    install_signals();run=json.loads((out/'run.json').read_text());children=[];code=1;error=None;result={}
    try:
        for p,h in run['source_hashes'].items():
            if digest(ROOT/p)!=h:raise ValueError('Continuation code changed: '+p)
        for p,h in run['frozen_hashes'].items():
            if digest(p)!=h:raise ValueError('Frozen continuation input changed: '+p)
        verify_source(Path(run['source_run']))
        if run['run_type']=='smoke':
            subprocess.run([sys.executable,'-B','-m','unittest','tests.test_image_ablation_rebalance','-v'],check=True,cwd=ROOT)
        ctx=multiprocessing.get_context('spawn')
        for i in range(len(run['gpu_pairs'])):
            child=ctx.Process(target=worker_lane,args=(str(out),i));child.start();children.append(child)
        while any(c.is_alive() for c in children):
            snaps={}
            for i in range(len(children)):
                p=out/'results'/f'group{i}-live.json'
                if p.exists():snaps[str(i)]=json.loads(p.read_text())
            complete=sum(s['completed_responses'] for s in snaps.values())
            write(out/'live.json',dict(at=now(),stage='measuring',lanes=snaps,
                lane_exit_codes=[c.exitcode for c in children],new_completed=complete,
                inherited_responses=run['inherited_responses'],measured_responses=complete+run['inherited_responses'],
                expected_responses=run['budget']['total_responses']))
            for c in children:c.join(timeout=.1)
            time.sleep(5)
        codes=[c.exitcode for c in children]
        if run['run_type']=='smoke':
            rows=[r for p in (out/'results').glob('group?-measurements.jsonl') for r in read_rows(p)]
            good=all(c==0 for c in codes) and len(rows)==run['budget']['total_responses'] and all(r['smoke_prefix_exact'] for r in rows)
            result=dict(state='completed' if good else 'failed',check_passed=good,completed_responses=len(rows),
                exact_prefix_checks=sum(r['smoke_prefix_exact'] for r in rows),cpu_checks='tests.test_image_ablation_rebalance')
        else:result=finalize(out,run,codes)
        code=0 if result['check_passed'] else 1
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        for c in children:
            if c.is_alive():c.terminate()
        for c in children:c.join(timeout=90)
        summary=dict(run_tag=out.name,run_type=run['run_type'],state='failed',check_passed=False,
            exit_code=code,error=error,finished_at=now(),logs=run['logs'],lane_exit_codes=[c.exitcode for c in children])
        summary.update(result);write(out/'summary.json',summary)
        write(out/'live.json',dict(at=now(),stage=summary['state'],summary=str(out/'summary.json'),exit_code=code))
        print(json.dumps(summary),flush=True)
    return code


def prepare(source, run_type, check=None):
    base=verify_source(source);pairs=select_pairs()[0]
    if run_type=='smoke':
        reference=Path(base['prerequisites'][-1]);reference_run=json.loads((reference/'run.json').read_text())
        manifest=json.loads(Path(reference_run['manifest']).read_text());task=manifest['tasks'][0]
        item=with_stop_rule(read_rows(task['task_file'])[0],base['repetition_stop'])
        job=dict(task=task,item=item,conditions=list(CONDITIONS),source_lane=0,forced_pair=None,predicted_seconds=0)
        pairs=[p for p in pairs if p!=base['gpu_pairs'][2]]
        lanes=[[deepcopy(job)] for _ in pairs];costs=[0]*len(pairs);inherited=0
        frozen={str(reference/'run.json'):digest(reference/'run.json')}
        for p in (reference/'results').glob('group?-measurements.jsonl'):frozen[str(p)]=digest(p)
        budget_total=len(pairs)*2
    else:
        if check is None:raise ValueError('Passed continuation smoke required')
        cs=json.loads((check/'summary.json').read_text());cr=json.loads((check/'run.json').read_text())
        if cs.get('exit_code')!=0 or not cs.get('check_passed'):raise ValueError('Continuation smoke incomplete')
        if cr['source_hashes'].get(str(Path(__file__).relative_to(ROOT)))!=digest(__file__):
            raise ValueError('Continuation changed since smoke')
        status=Path(base['logs']['status'])
        if not status.exists():raise ValueError('Original run must stop and write its final status before snapshot')
        for p in pairs:
            usage=subprocess.check_output(['nvidia-smi','-i',','.join(p),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            if any(int(x)>500 for x in usage.split()):raise ValueError('Original/all assigned GPUs not yet free')
        rows=source_rows(source);jobs,manifest=pending_jobs(source,rows)
        if not jobs:raise ValueError('No missing EAGLE-3 cells')
        lanes,costs=allocate(jobs,pairs);inherited=len(rows);reference=source;budget_total=manifest['measured_responses']
        frozen={str(source/'run.json'):digest(source/'run.json'),str(source/'summary.json'):digest(source/'summary.json')}
        for p in (source/'results').glob('group?-measurements.jsonl'):frozen[str(p)]=digest(p)
        for p in (source/'results').glob('group?-comparisons.jsonl'):frozen[str(p)]=digest(p)
        for p in (source/'results').glob('group?-failures.jsonl'):frozen[str(p)]=digest(p)
    out,run=archive(run_type,'image-ablation-rebalance-'+('check' if run_type=='smoke' else 'remaining-eagle3'),'eval')
    for name,description in [('results','Raw traces, measurements, comparisons, lane exits and merged final statistics.'),
                              ('workers','Unchanged FP32 EAGLE-3 worker configuration.'),('jobs','Frozen turn-level assignments; both conditions stay together; partial turns remain on their original pair.')]:
        directory(out/name,'# '+name+'\n\n'+description)
    write(out/'workers/eagle3.json',base['workers']['eagle3'],exclusive=True)
    for i,jobs in enumerate(lanes):
        path=out/'jobs'/f'group{i}.json';write(path,jobs,exclusive=True);frozen[str(path)]=digest(path)
    frozen[str(out/'workers/eagle3.json')]=digest(out/'workers/eagle3.json')
    write(out/'retries.json',dict(attempts=[]),exclusive=True)
    source_hashes=dict(base['source_hashes']);source_hashes[str(Path(__file__).relative_to(ROOT))]=digest(__file__)
    source_hashes['tests/test_image_ablation_rebalance.py']=digest(ROOT/'tests/test_image_ablation_rebalance.py')
    run.update(purpose='Validate three spare pairs and missing-cell scheduling' if run_type=='smoke' else 'Complete the authorized fixed-100 image ablation by distributing only missing EAGLE-3 cells across four GPU pairs',
        source_run=str(source),reference_run=str(reference),manifest=base['manifest'],source_hashes=source_hashes,
        frozen_hashes=frozen,runner_check=str(check) if check else None,gpu_pairs=pairs,
        warmups=base['warmups'],statistics=base['statistics'],acceptance_thresholds=base['acceptance_thresholds'],
        inherited_responses=inherited,new_responses=sum(len(j['conditions']) for lane in lanes for j in lane),
        per_lane_responses=[sum(len(j['conditions']) for j in lane) for lane in lanes],
        estimated_model_seconds_per_lane=costs,repetition_stop=base['repetition_stop'],
        schedule='LPT on measured AR model time and observed EAGLE/AR ratios, by whole source turn; keep original condition order; a partially completed turn remains on its original physical pair.',
        hardware_amendment='User authorized all eight GPUs on 2026-11-01. Only missing EAGLE-3 cells move; inherited AR/DFlash remain measured on original hardware. Both conditions of each EAGLE-3 turn use one pair. Physical UUIDs are recorded; report all-complete and strictly same-physical-pair sensitivities separately. Hardware/time effects are not modality effects.',
        budget=dict(gpu_count=2*len(pairs),tasks=100 if run_type=='formal' else 1,
            total_responses=budget_total,new_responses=sum(len(j['conditions']) for lane in lanes for j in lane),
            max_new_tokens=8192 if run_type=='formal' else 64,max_context_tokens=65536,
            request_timeout=3600 if run_type=='formal' else 1800,wall_clock_limit=None,
            maximum_worker_restarts_total=3 if run_type=='formal' else 0,retries_per_request=1,warmups_per_worker=1),
        acceptance='CPU scheduling checks and exact development-prefix checks on each new pair before formal continuation; final 6306-cell accounting, no duplicates, exact output comparisons, at most 10 excluded source turns, genuine lane exits and structured summary.',
        limitation='Post-start scheduling amendment; cross-pair timings explicitly labelled. No rescreening, precision changes, new target tasks, or replacement of earlier measurements.')
    seal(out,run,[sys.executable,'-B','-u',Path(__file__).resolve(),'execute','--run-dir',out])
    append_once(out/'README.md','[Jobs](jobs/README.md), [worker configuration](workers/README.md), [results](results/README.md). Inherited formal results stay in the original run; see source_run and frozen_hashes in run.json.')
    launch(out,run);print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],new_responses=run['new_responses'],per_lane=run['per_lane_responses'],estimated_model_seconds_per_lane=costs)),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','execute'])
    parser.add_argument('--source',type=Path);parser.add_argument('--run-type',choices=['smoke','formal'],default='smoke')
    parser.add_argument('--check',type=Path);parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.source,args.run_type,args.check)
    else:raise SystemExit(execute(args.run_dir))
