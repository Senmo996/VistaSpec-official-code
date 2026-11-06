#!/usr/bin/env python3
"""Eight live MiniWoB screenshot trajectories with paired cached AR/HiViS replay."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
import subprocess
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.prepare_miniwob import SOURCE, BROWSER, COMMIT
from scripts.multimodal_transfer.run_stage2_history import AUDIT, SCREEN, install_signals, retry_lock
from scripts.multimodal_transfer.check_msd_backend import reuse_resource_identity, file_identity
from scripts.multimodal_transfer.stage2_history import COUNT_KEYS, fingerprint, compare_measurements, metric_matrix
from sdbench.client import StreamWorkerClient, WorkerResponseError, WorkerExitedError
from sdbench.miniwob_agent import TASKS, PROMPT_VERSION, LocalSite, configure_browser, run_episode, parse_action


def read(path):
    return json.loads(Path(path).read_text())


def accepted(path):
    s, r = read(path / 'summary.json'), read(path / 'run.json')
    if s.get('exit_code') != 0 or not s.get('check_passed') or 'exit_code=0\n' not in Path(r['logs']['status']).read_text():
        raise ValueError('Prerequisite not accepted: ' + str(path))


def compact(record, lane, label):
    r = record['response']; q = r['request']; inp = r['metadata']['input']; t = r['timings']; m = r['metrics']
    valid = True
    try: parse_action(r['output_text'], 160, 210)
    except ValueError: valid = False
    cache = r['metadata']['execution']['cross_turn_cache']
    if not cache['enabled'] or (q['turn_id'] > 0 and (not cache['target_reused_tokens'] or not cache['vision_cache_hits'])):
        raise ValueError('Sequential trajectory did not reuse target/image caches')
    if q['turn_id'] > 0 and r['method'] == 'hivis' and not cache['draft_reused_tokens']:
        raise ValueError('HiViS did not reuse draft cache')
    return dict(request_id=q['request_id'], task_id=q['task_id'], turn=q['turn_id'], method=r['method'],
        lane=lane, worker_label=label, condition='full_history', output_token_ids=r['output_token_ids'],
        output_tokens=len(r['output_token_ids']), stop_reason=r['stop_reason'], protocol_valid=valid and r['stop_reason']=='eos',
        request_fingerprint=r['request_fingerprint'], comparison_fingerprint=fingerprint(r['metadata']['comparison']),
        input_tokens=inp['input_token_count'], image_count=inp['image_count'], visual_tokens=inp['visual_token_count'],
        cross_turn_cache=cache, prefill_seconds=t['prefill_seconds'], decode_seconds=t['decode_seconds'],
        model_seconds=t['prefill_seconds']+t['decode_seconds'], total_seconds=t['total_seconds'],
        **{k:m[k] for k in COUNT_KEYS})


def lane(out_string, index):
    install_signals(); out=Path(out_string); run=read(out/'run.json')
    pair=run['gpu_pairs'][index]; order=run['method_orders'][index]
    samples=run['samples'][index::4]; prefix=run['logs']['launcher'].removesuffix('.launcher.log')
    worker=None; attempt=-1; label=None; method=None; previous=None
    completed=0; checks=0; live_tasks=0; code=1; error=None; retry_requests=set(); measured={}; sequences={}
    def progress(**kw):
        write(out/'results'/f'group{index}-live.json',dict(at=now(),lane=index,method=method,
            completed_responses=completed,comparisons=checks,completed_live_tasks=live_tasks,**kw))
    def close(graceful):
        nonlocal worker
        if worker is not None:
            status=worker.close(graceful=graceful); worker=None
            write(out/'results'/(label+'-exit.json'),dict(exit_code=status,finished_at=now(),deliberate_abort=not graceful),exclusive=True)
            if graceful and status != 0: raise RuntimeError('Worker exited nonzero')
    def start():
        nonlocal worker, attempt, label
        attempt+=1; label=f'group{index}-{method}-attempt{attempt}'
        progress(stage='loading_and_warmup')
        worker=StreamWorkerClient(python='envs/qwen-msd/bin/python',config=out/'workers'/(method+'.json'),
            gpu_uuid=pair[0],gpu_uuids=pair,cwd=ROOT,request_timeout=None,shutdown_timeout=60,
            log_path=prefix+'.'+label+'.worker.log',output_path=out/'results'/(label+'.jsonl'))
        worker.__enter__()
        for q in run['warmups']: worker.send(q)
    def infer(q):
        nonlocal previous
        while True:
            try:
                record=worker.send(q);break
            except (WorkerResponseError,WorkerExitedError) as exc:
                if (not isinstance(exc,WorkerExitedError) and 'out of memory' not in str(exc).lower()) or q['request_id'] in retry_requests:
                    raise
                with retry_lock(out) as state:
                    if len(state['attempts'])>=3: raise RuntimeError('Restart budget exhausted') from exc
                    state['attempts'].append(dict(at=now(),lane=index,method=method,request_id=q['request_id'],error=str(exc)))
                retry_requests.add(q['request_id']); close(False); start()
                if previous and previous['request']['task_id']==q['task_id']:
                    restored=worker.send(previous['request'])['response']
                    if restored['output_token_ids']!=previous['output_token_ids'] or restored['stop_reason']!=previous['stop_reason']:
                        raise ValueError('Recovered cache output differs')
        previous=record['response']
        return record
    try:
        used=subprocess.check_output(['nvidia-smi','-i',','.join(pair),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if any(int(x)>500 for x in used.splitlines()): raise RuntimeError('GPU pair occupied')
        configure_browser(BROWSER/'chrome-linux64/chrome',BROWSER/'chromedriver-linux64/chromedriver')
        with (out/'results'/f'group{index}-measurements.jsonl').open('x') as mf, \
             (out/'results'/f'group{index}-comparisons.jsonl').open('x') as cf, \
             LocalSite(SOURCE/'miniwob/html',out/'results'/f'group{index}-http.jsonl') as site:
            for method in order:
                attempt=-1; previous=None; start()
                def measured_infer(q):
                    nonlocal completed, checks
                    record=infer(q); row=compact(record,index,label)
                    mf.write(json.dumps(row)+'\n');mf.flush();completed+=1
                    rid=q['request_id']
                    if rid in measured:
                        comparison=compare_measurements(measured[rid],row)
                        cf.write(json.dumps(comparison)+'\n');cf.flush();checks+=1
                        if not comparison['matched']:raise ValueError('AR/HiViS output differs: '+rid)
                    else: measured[rid]=row
                    # Only two short early responses per worker: independent reset namespace
                    # proves hot-cache exactness without disturbing the live namespace.
                    if q['task_id']==samples[0]['task_id'] and q['turn_id']<2:
                        cold=deepcopy(q);cold.update(cache_namespace='miniwob_check',cache_control='reset',request_id=rid+'/cache-check')
                        answer=worker.send(cold)['response']
                        if answer['output_token_ids']!=record['response']['output_token_ids'] or answer['stop_reason']!=record['response']['stop_reason']:
                            raise ValueError('Warm/reset cache output mismatch')
                        cs=answer['metadata']['execution']['cross_turn_cache']
                        if cs['target_reused_tokens'] or cs['draft_reused_tokens']:raise ValueError('Reset cache reused state')
                        write(out/'results'/f'group{index}-{method}-turn{q["turn_id"]}-cache-check.json',
                            dict(request_id=rid,matched=True,hot=row['cross_turn_cache'],cold=cs),exclusive=True)
                    return record
                for sample in samples:
                    if method==order[0]:
                        episode=run_episode(sample,measured_infer,out/'episodes'/sample['task_id'],site.base_url,progress=progress)
                        if episode['summary']['termination']=='protocol_failure':
                            raise ValueError('Three consecutive invalid actions; stop pilot to diagnose prompt protocol')
                        sequences[sample['task_id']]=episode['requests'];live_tasks+=1
                    else:
                        for q in sequences[sample['task_id']]:
                            progress(stage='paired_replay',task_id=q['task_id'],turn=q['turn_id'])
                            measured_infer(q)
                    progress(stage='task_finished',task_id=sample['task_id'])
                close(True)
        if checks*2!=completed: raise ValueError('Paired response matrix incomplete')
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if worker is not None: close(False)
        write(out/'results'/f'group{index}-exit.json',dict(exit_code=code,error=error,finished_at=now(),
            completed_responses=completed,comparisons=checks,completed_live_tasks=live_tasks),exclusive=True)
    if code: raise SystemExit(code)


def analyze(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.multimodal_transfer.analyze_cycle_progress import binned, describe
    run=read(out/'run.json'); tasks={s['task_id']:[] for s in run['samples']};seen=set()
    measured={(r['worker_label'],r['request_id']) for p in (out/'results').glob('group?-measurements.jsonl')
              for line in p.open() if (r:=json.loads(line))['method']=='hivis'}
    for path in sorted((out/'results').glob('group?-hivis-attempt*.jsonl')):
        for line in path.open():
            r=json.loads(line);response=r['response'];rid=response['request_id']
            if (path.stem,rid) not in measured:continue
            if rid in seen:raise ValueError('Duplicate accepted measured trace')
            seen.add(rid);q=response['request'];cs=r['cycles']
            if [t for c in cs for t in c['committed_token_ids']]!=response['output_token_ids']:raise ValueError('Trace differs')
            arr=np.array([[c['accepted_committed'],len(c['proposed_token_ids']),c['accepted_verified'],1,
                int(c['accepted_committed']<c['accepted_verified'])] for c in cs],dtype=float)
            tasks[q['task_id']].append((q['turn_id'],arr))
    for tid,replies in tasks.items():
        replies.sort(key=lambda x:x[0])
        if [x[0] for x in replies]!=list(range(len(replies))) or not replies:raise ValueError('Incomplete task cycles')
    results={};counts={};ids=sorted(tasks)
    for mode,drop in [('all_cycles',False),('omit_each_reply_terminal',True)]:
        arrays=np.stack([binned(tasks[t],drop) for t in ids])
        # Bootstrap only if all resampling draws can have nonempty bins.
        # Very short trials retain raw coverage and task curves without fabricated CIs.
        if np.all(arrays[:,:,1]>0):
            result=describe(arrays,['miniwob']*len(ids))
        else:
            total=arrays.sum(0); bins=[]
            for j,row in enumerate(total):
                bins.append(dict(start_percent=j*10,acceptance_percent=float(100*row[0]/row[1]) if row[1] else None,
                    tasks=int((arrays[:,j,1]>0).sum()),cycles=int(row[3]),accepted=int(row[0]),proposed_path_tokens=int(row[1])))
            early,late=total[:2].sum(0),total[-2:].sum(0)
            a=float(100*early[0]/early[1]) if early[1] else None;b=float(100*late[0]/late[1]) if late[1] else None
            result=dict(bins=bins,early20_percent=a,late20_percent=b,delta_percentage_points=b-a if a is not None and b is not None else None,
                delta_ci95=None,task_count=len(ids),note='Short-trial bin coverage insufficient for ordinary bootstrap; no confidence interval plotted.')
        results[mode]=result;counts[mode]=dict(task_ids=ids,counts=arrays.tolist())
    write(out/'results/cycle-progress.json',results,exclusive=True);write(out/'results/cycle-counts.json',counts,exclusive=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.2,4.6)); rows=results['omit_each_reply_terminal']['bins']
    x=[r['start_percent']+5 for r in rows];y=[r['acceptance_percent'] for r in rows]
    if 'ci95_low' in rows[0]:ax.fill_between(x,[r['ci95_low'] for r in rows],[r['ci95_high'] for r in rows],color='#7865AB',alpha=.15)
    ax.plot(x,y,color='#7865AB',marker='o',linewidth=2,label='MiniWoB++ (8 tasks; smoke pilot)')
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Speculative-cycle progress within a task (%)',ylabel='Committed draft acceptance (%)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.22);ax.legend(frameon=False)
    ax.text(.5,-.24,'Excluding each reply’s final cycle',transform=ax.transAxes,ha='center');fig.subplots_adjust(bottom=.23)
    for ext in ['png','pdf','svg']:fig.savefig(out/'figures'/('cycle-progress.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)


def execute(out):
    install_signals();run=read(out/'run.json');children=[];code=1;error=None;result={}
    try:
        accepted(Path(run['page_check']))
        accepted(Path(run['protocol_check']))
        for path,sha in run['source_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen source changed: '+path)
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen webpage/config changed: '+path)
        receipt=run['reuse_resource_check']
        if digest(receipt['receipt'])!=receipt['receipt_sha256']:raise ValueError('Model receipt changed')
        for path,identity in receipt['files'].items():
            if file_identity(Path(path))!=identity:raise ValueError('Weight identity changed')
        with (out/'results/cpu-tests.log').open('x') as f:
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_miniwob_agent.py','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        context=multiprocessing.get_context('spawn')
        for i in range(4):
            p=context.Process(target=lane,args=(str(out),i),name=f'miniwob-pilot-{i}');p.start();children.append(p)
        while any(p.is_alive() for p in children):
            if any(p.exitcode not in (None,0) for p in children):raise RuntimeError('Pilot lane failed')
            snapshots={str(i):read(out/'results'/f'group{i}-live.json') for i in range(4) if (out/'results'/f'group{i}-live.json').exists()}
            write(out/'live.json',dict(at=now(),stage='running',lanes=snapshots))
            for p in children:p.join(timeout=.25)
            time.sleep(3)
        if any(p.exitcode!=0 for p in children):raise RuntimeError('Pilot lane failed')
        rows=[json.loads(l) for p in (out/'results').glob('group?-measurements.jsonl') for l in p.open()]
        checks=[json.loads(l) for p in (out/'results').glob('group?-comparisons.jsonl') for l in p.open()]
        episodes=[read(out/'episodes'/s['task_id']/'summary.json') for s in run['samples']]
        expected=sum(e['model_turns'] for e in episodes)
        if len(rows)!=expected*2 or len(checks)!=expected or not all(c['matched'] for c in checks):raise ValueError('Pilot matrix incomplete')
        if len({(r['request_id'],r['method']) for r in rows})!=len(rows):raise ValueError('Duplicate measurements')
        metrics=metric_matrix(rows,['full_history'],['ar','hivis'])['full_history']
        for value in metrics.values():value['decode_tokens_per_second']=value['output_tokens']/value['timing_seconds']['decode_seconds']
        subprocess.run([ROOT/'envs/qwen-msd/bin/python','-B',__file__,'analyze','--run-dir',out],cwd=ROOT,check=True)
        result=dict(completed_tasks=len(episodes),completed_responses=len(rows),output_comparisons=len(checks),
            successes=sum(e['success'] for e in episodes),termination_counts=dict(Counter(e['termination'] for e in episodes)),
            episodes=episodes,metrics=metrics,cycle_progress=read(out/'results/cycle-progress.json'),
            retries=read(out/'retries.json'),raw_results=str(out/'results'))
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        for p in children:
            if p.is_alive():p.terminate()
        for p in children:p.join(timeout=60)
        write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',check_passed=code==0,
            exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result))
        write(out/'live.json',dict(at=now(),stage='completed' if code==0 else 'failed',error=error))
    return code


def prepare(pages, protocol):
    accepted(pages);accepted(protocol);source=read(AUDIT/'run.json');screen=read(SCREEN/'run.json')
    if read(protocol/'run.json')['source_hashes']['sdbench/miniwob_agent.py'] != digest(ROOT/'sdbench/miniwob_agent.py'):
        raise ValueError('Agent protocol changed after development validation')
    out,run=archive('smoke','miniwob-cached-rationale-pilot8')
    for name,description in [('workers','Frozen method configs.'),('results','Raw worker cycles, compact metrics, exact-output and cache checks, localhost network logs and cycle statistics.'),
        ('episodes','One subdirectory per frozen task/seed, containing requests, events, raw screenshots and environment outcomes.'),
        ('figures','Standalone PNG/PDF/SVG cycle-progress smoke plots. These8development tasks are not formal benchmark evidence.')]:
        directory(out/name,'# '+name+'\n\n'+description)
    methods=['ar','hivis'];configs={}
    for method in methods:
        c=deepcopy(source['workers']['custom_ar' if method=='ar' else method]);c['cross_turn_cache']=True
        configs[method]=c;write(out/'workers'/(method+'.json'),c,exclusive=True)
    samples=[dict(task_id=f'miniwob-{task}-s{seed}',task=task,seed=seed,rank=i*4+j)
        for i,seed in enumerate([4242,4243]) for j,task in enumerate(TASKS)]
    from scripts.multimodal_transfer.prepare_stage2_history import DEV
    warmups=[]
    for i,path in enumerate(sorted((DEV/'episodes').glob('*/requests.jsonl'))[:2]):
        q=json.loads(path.read_text().splitlines()[0]);q['request_id']='miniwob-warmup-'+str(i);q['generation']['max_new_tokens']=64;warmups.append(q)
    paths=[Path(__file__),ROOT/'sdbench/miniwob_agent.py',ROOT/'tests/test_miniwob_agent.py',
        ROOT/'sdbench/multimodal_stage2.py',ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',*(ROOT/'sdbench/backends').glob('*.py')]
    run.update(purpose='Small screenshot-only MiniWoB pilot with visible observation/progress/decision explanations: verify cached AR/HiViS agreement and inspect task-normalized draft acceptance on8natural trajectories.',
        prompt_version=PROMPT_VERSION,visible_rationale=dict(headings=['Observation','Progress','Decision'],minimum_output_tokens=None,
            shared_protocol='sdbench.multimodal_stage2.OUTPUT_INSTRUCTION',change='Remove terse one-sentence restriction and fixed-coordinate example; ask for screenshot evidence, prior-action effects and next-action rationale.'),
        question='Does the late-task acceptance drop observed in BALROG also appear in this different webpage-agent workload?',
        page_check=str(pages),protocol_check=str(protocol),samples=samples,methods=methods,workers=configs,models=source['models'],seed=[4242,4243],
        gpu_pairs=screen['gpu_pairs'],method_orders=[['ar','hivis'],['hivis','ar'],['ar','hivis'],['hivis','ar']],warmups=warmups,
        source_hashes={str(p):digest(p) for p in paths},source_commit=COMMIT,
        input_hashes={str(p):digest(p) for p in [*(SOURCE/'miniwob/html').rglob('*'),*(out/'workers').glob('*.json')] if p.is_file()},
        reuse_resource_check=reuse_resource_identity(AUDIT,source['models']),
        budget=dict(tasks=8,task_families=4,gpu_count=8,parallel_pairs=4,max_turns=64,max_new_tokens=8192,max_context_tokens=65535,
            maximum_measured_responses=1024,warmups=16,maximum_cache_checks=16,maximum_worker_restarts=3,retries_per_request=1,
            request_timeout=None,wall_clock_limit=None,automatic_formal_expansion=False),
        controls='One live driver per pair with both methods run in rotated order; second method receives exact frozen screenshots/full histories on the same pair. Identical FP32 target, processor, greedy sampling, limits and task-local KV reuse. Model receives no DOM, reward, evaluator state or hints.',
        protocol_adjustment='Disable wall-clock episode timeout while retaining official task transitions/endEpisode and raw reward. Only raw_reward==1 counts as task success.64model-turn cap; no padding to force long trajectories.',
        acceptance='Page reachability and real action checks pass before GPU use; strict plain-text action tests and paired GPU rationale checks on4independent screenshots pass; all8episodes accounted for including natural failures; every generated turn has exact paired outputs and verified real cache reuse; raw cycles and pilot curve archived. Stop and diagnose3consecutive protocol failures.',
        limitations='Smoke only:8development tasks, no screening by success/length/acceptance. Natural short tasks may not cover long-history behavior. No causal/general benchmark claim or automatic100task launch.')
    write(out/'retries.json',dict(attempts=[]),exclusive=True)
    shutil.copyfile(__file__,out/'controller-source.py')
    shutil.copyfile(ROOT/'sdbench/miniwob_agent.py',out/'agent-source.py')
    shutil.copyfile(ROOT/'sdbench/multimodal_stage2.py',out/'shared-protocol-source.py')
    seal(out,run,[ROOT/'envs/miniwob/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    launch(out,run);print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','analyze'])
    p.add_argument('--run-dir',type=Path);p.add_argument('--page-check',type=Path);p.add_argument('--protocol-check',type=Path);a=p.parse_args()
    if a.action=='prepare':raise SystemExit(prepare(a.page_check.resolve(),a.protocol_check.resolve()))
    if a.action=='execute':raise SystemExit(execute(a.run_dir))
    analyze(a.run_dir)
