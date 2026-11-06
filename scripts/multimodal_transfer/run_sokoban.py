#!/usr/bin/env python3
"""Paired VAGEN Sokoban screenshot trajectories with paired cached AR/HiViS replay."""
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
from scripts.multimodal_transfer.prepare_sokoban import SOURCE, GYM, ENV, DATA, COMMIT, GYM_COMMIT
from scripts.multimodal_transfer.run_stage2_history import AUDIT, SCREEN, install_signals, retry_lock
from scripts.multimodal_transfer.check_msd_backend import reuse_resource_identity, file_identity
from scripts.multimodal_transfer.stage2_history import COUNT_KEYS, fingerprint, compare_measurements, metric_matrix
from sdbench.client import StreamWorkerClient, WorkerResponseError, WorkerExitedError
from sdbench.sokoban_agent import PROMPT_VERSION, run_episode, parse_action


def read(path):
    return json.loads(Path(path).read_text())


def accepted(path):
    s, r = read(path / 'summary.json'), read(path / 'run.json')
    if s.get('exit_code') != 0 or not s.get('check_passed') or 'exit_code=0\n' not in Path(r['logs']['status']).read_text():
        raise ValueError('Prerequisite not accepted: ' + str(path))


def compact(record, lane, label):
    r = record['response']; q = r['request']; inp = r['metadata']['input']; t = r['timings']; m = r['metrics']
    valid = True
    try: parse_action(r['output_text'])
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
        with (out/'results'/f'group{index}-measurements.jsonl').open('x') as mf, \
             (out/'results'/f'group{index}-comparisons.jsonl').open('x') as cf:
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
                        cold=deepcopy(q);cold.update(cache_namespace='sokoban_check',cache_control='reset',request_id=rid+'/cache-check')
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
                        episode=run_episode(sample,measured_infer,out/'episodes'/sample['task_id'],max_turns=run['budget']['max_turns'],progress=progress,stop_on_protocol_failure=run['run_type']=='smoke')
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
            result=describe(arrays,['sokoban']*len(ids))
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
    ax.plot(x,y,color='#7865AB',marker='o',linewidth=2,label=f'Sokoban ({len(ids)} tasks)')
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Speculative-cycle progress within a task (%)',ylabel='Committed draft acceptance (%)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.22);ax.legend(frameon=False)
    ax.text(.5,-.24,'Excluding each reply’s final cycle',transform=ax.transAxes,ha='center');fig.subplots_adjust(bottom=.23)
    for ext in ['png','pdf','svg']:fig.savefig(out/'figures'/('cycle-progress.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)


def execute(out):
    install_signals();run=read(out/'run.json');children=[];code=1;error=None;result={}
    try:
        accepted(Path(run['environment_check']))
        if run.get('protocol_check'):accepted(Path(run['protocol_check']))
        for path,sha in run['source_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen source changed: '+path)
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen source/map/config changed: '+path)
        receipt=run['reuse_resource_check']
        if digest(receipt['receipt'])!=receipt['receipt_sha256']:raise ValueError('Model receipt changed')
        for path,identity in receipt['files'].items():
            if file_identity(Path(path))!=identity:raise ValueError('Weight identity changed')
        with (out/'results/cpu-tests.log').open('x') as f:
            subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_sokoban_agent.py','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        context=multiprocessing.get_context('spawn')
        for i in range(4):
            p=context.Process(target=lane,args=(str(out),i),name=f'sokoban-pilot-{i}');p.start();children.append(p)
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
        if run['run_type']=='formal':subprocess.run([ROOT/'envs/qwen-msd/bin/python','-B',__file__,'analyze','--run-dir',out],cwd=ROOT,check=True)
        if run['run_type']=='smoke' and (not all(r['stop_reason']=='eos' for r in rows) or any(e['invalid_actions']==e['model_turns'] for e in episodes) or sum(e['moved_steps'] for e in episodes)==0 or sum(e['box_pushes'] for e in episodes)==0):
            raise ValueError('Smoke requires EOS, at least one parsed action per task, and actual movement/pushing across tasks')
        result=dict(completed_tasks=len(episodes),completed_responses=len(rows),output_comparisons=len(checks),
            successes=sum(e['success'] for e in episodes),termination_counts=dict(Counter(e['termination'] for e in episodes)),
            episodes=episodes,metrics=metrics,cycle_progress=read(out/'results/cycle-progress.json') if run['run_type']=='formal' else None,
            retries=read(out/'retries.json'),raw_results=str(out/'results'))
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        for p in children:
            if p.is_alive():p.terminate()
        for p in children:p.join(timeout=60)
        write(out/'summary.json',dict(run_tag=out.name,run_type=run['run_type'],state='completed' if code==0 else 'failed',check_passed=code==0,
            exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result))
        write(out/'live.json',dict(at=now(),stage='completed' if code==0 else 'failed',error=error))
    return code


def prepare(environment, run_type, protocol=None):
    accepted(environment)
    if run_type=='formal':
        if protocol is None:raise ValueError('Formal run requires a successful independent smoke')
        accepted(protocol)
        pr=read(protocol/'run.json')
        if pr['source_hashes'][str(ROOT/'sdbench/sokoban_agent.py')]!=digest(ROOT/'sdbench/sokoban_agent.py'):
            raise ValueError('Agent changed after smoke')
        if pr['source_hashes'][str(Path(__file__))]!=digest(Path(__file__)):
            raise ValueError('Controller changed after smoke')
    source=read(AUDIT/'run.json');screen=read(SCREEN/'run.json')
    samples=[s for s in read(environment/'summary.json')['samples'] if s['role']==run_type]
    count=100 if run_type=='formal' else 4;assert len(samples)==count
    out,run=archive(run_type,'sokoban-cached-agent-'+str(count))
    for name,description in [('workers','Frozen FP32 AR/HiViS configurations.'),('results','Raw worker cycles, paired metrics, cache checks and per-lane status.'),
        ('episodes','Frozen requests, original/enlarged pixel screenshots, hidden audit state and outcomes per task.')]:directory(out/name,'# '+name+'\n\n'+description)
    if run_type=='formal':directory(out/'figures','# Figures\n\nTask-normalized cycle progress PNG/PDF/SVG with raw counts in results/.')
    configs={}
    for method in ['ar','hivis']:
        c=deepcopy(source['workers']['custom_ar' if method=='ar' else method]);c['cross_turn_cache']=True
        configs[method]=c;write(out/'workers'/(method+'.json'),c,exclusive=True)
    from scripts.multimodal_transfer.prepare_stage2_history import DEV
    warmups=[]
    for i,p in enumerate(sorted((DEV/'episodes').glob('*/requests.jsonl'))[:2]):
        q=json.loads(p.read_text().splitlines()[0]);q['request_id']='sokoban-warmup-'+str(i);q['generation']['max_new_tokens']=64;warmups.append(q)
    paths=[Path(__file__),ROOT/'sdbench/sokoban_agent.py',ROOT/'tests/test_sokoban_agent.py',ROOT/'sdbench/multimodal_stage2.py',
        ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',*(ROOT/'sdbench/backends').glob('*.py')]
    max_turns=64 if run_type=='formal' else 8
    run.update(purpose=f'{run_type}: {count} fixed Sokoban screenshot-agent tasks with visible explanation plus parseable action; full history and cross-turn KV reuse; paired AR/HiViS on the same GPU pairs.',
        question='Does multimodal speculative decoding lose acceptance/throughput along another agent workload under the same history/cache/token/turn limits as BALROG?',
        prompt_version=PROMPT_VERSION,environment_check=str(environment),protocol_check=str(protocol) if protocol else None,
        samples=samples,seed=[s['seed'] for s in samples],conditions=['full_history'],methods=['ar','hivis'],workers=configs,models=source['models'],gpu_pairs=screen['gpu_pairs'],
        method_orders=[['ar','hivis'],['hivis','ar'],['ar','hivis'],['hivis','ar']],warmups=warmups,
        source_hashes={str(p):digest(p) for p in paths},code_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_commit=COMMIT,gym_sokoban_commit=GYM_COMMIT,
        input_hashes={str(p):digest(p) for p in [*(SOURCE/'vagen/envs/sokoban').rglob('*.py'),*(GYM/'gym_sokoban').rglob('*'),*(DATA/'states').glob('*.json'),DATA/'samples.json',DATA/'provenance.json',*(out/'workers').glob('*.json')] if p.is_file() and '__pycache__' not in p.parts},
        reuse_resource_check=reuse_resource_identity(AUDIT,source['models']),
        budget=dict(tasks=count,gpu_count=8,parallel_pairs=4,max_turns=max_turns,max_new_tokens=8192,max_context_tokens=65535,
            maximum_measured_responses=count*max_turns*2,warmups=16,maximum_cache_checks=16,maximum_worker_restarts=3,retries_per_request=1,request_timeout=None,wall_clock_limit=None),
        metrics=['total_model_seconds','prefill_seconds','decode_seconds','decode_tokens_per_second','mean_accepted_draft_length','committed_draft_acceptance','cycle_progress','task_success','termination_counts','output_tokens'],
        controls='Same FP32 target/draft, processor and greedy settings as cached BALROG. One method drives each live environment; other replays exact same images/full histories on same pair with rotated order. Task namespace caches are isolated. No hidden grid, coordinates, solution or reward in model input.',
        token_accounting='Every generated token, including visible Explanation and final-action markers/direction, enters output-token and timing/throughput statistics; warmups and reset-cache probes excluded.',
        protocol_adjustment='VAGEN6x6single-box generator with shortest-solution5..64, unique layouts. Official gym-sokoban transitions/rewards and automatic solved termination. Single direction per reply;64turn formal cap replaces VAGEN multiaction defaults.96px RGB is nearest-neighbor4x enlarged to384px uniformly, raw saved. Greedy output8192/context65535, complete history/cross-turn caches retained. All outcomes retained; no model-success screening.',
        acceptance='CPU104map rendering/transition/solution audit; independent4task smoke with exact paired outputs, strict visible Explanation/action parsing with invalid responses rejected, EOS, actual movement and box pushes across development tasks, and verified target/draft/vision cache reuse; per-task failures retained. Formal100tasks all accounted for with exact comparisons, structured summary and raw cycle trace.',
        limitations='Procedural6x6single-box Sokoban under BALROG-aligned protocol, not the unchanged VAGEN leaderboard. Short solves and failed loops reported separately; no predetermined trend direction or success-only selection.')
    write(out/'retries.json',dict(attempts=[]),exclusive=True)
    for src,dst in [(Path(__file__),'controller-source.py'),(ROOT/'sdbench/sokoban_agent.py','agent-source.py')]:shutil.copyfile(src,out/dst)
    seal(out,run,[ENV/'bin/python','-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','analyze'])
    p.add_argument('--run-dir',type=Path);p.add_argument('--environment-check',type=Path);p.add_argument('--protocol-check',type=Path)
    p.add_argument('--run-type',choices=['smoke','formal'],default='smoke');a=p.parse_args()
    if a.action=='prepare':raise SystemExit(prepare(a.environment_check.resolve(),a.run_type,a.protocol_check.resolve() if a.protocol_check else None))
    if a.action=='execute':raise SystemExit(execute(a.run_dir))
    analyze(a.run_dir)

