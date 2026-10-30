#!/usr/bin/env python3
"""Prepare/run one private frozen-development MMBC AR Agent engineering smoke."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
import re
from pathlib import Path
import shlex
import signal
import sys
import time
import traceback
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sdbench.agent import run_agent
from sdbench.client import StreamWorkerClient
from sdbench.contracts import validate_request
from sdbench.web_tools import WebTools
from sdbench.mmbc_agent import (BUDGET,CODE_PATHS,DATASET,ENVS,SEARCH_PROVIDERS,TOPIC,TOOL_INSTRUCTIONS,
    ToolExecutor,local,now,private_scope,private_write,reserve_execution,resources,
    sha256,trajectory_evidence,validate_config,validate_frozen,write_json)
from scripts.decode.run_decode_matrix import wait_gpu
from scripts.stage1.run_swe_agent_smoke import AssistantTextClient,RENDERING_POLICY,ACTION_PARSING_POLICY


def _paths(tag,launch_id):
    prefix=f'outputs/logs/eval/smoke/{tag}.{launch_id}'
    return {name:prefix+suffix for name,suffix in [('launcher_log','.launcher.log'),
        ('wait_log','.wait.log'),('worker_log','.worker.log'),
        ('worker_status','.worker.status.json'),('status_file','.status')]}


def _mkdir(root,path):
    target=local(root,path,exists=False)
    target.mkdir(parents=True,exist_ok=True,mode=0o700)
    return target



def _publish_summary(run_dir,summary,publications):
    """Publish only a complete private JSON record; retain interrupted attempts."""
    candidate=run_dir/f'summary-publication-{uuid.uuid4().hex}.json'
    publications.append(candidate.name)
    write_json(candidate,summary)
    canonical=run_dir/'summary.json'
    if os.path.lexists(canonical):raise FileExistsError('summary already exists before publication')
    os.replace(candidate,canonical)

def prepare(*,manifest_path,task_id,config_path,gpu_uuid,minimum_free_mib,
            proxy_dns_hosts,root=ROOT):
    """No resources, network, tokenizer or model loading during preparation."""
    root=Path(root).absolute()
    with private_scope():
        initial,inputs,images=validate_frozen(root,manifest_path,task_id)
        hosts=resources(gpu_uuid,minimum_free_mib,proxy_dns_hosts)
        config,worker_python,archive=validate_config(root,config_path)
        inputs.update(archive)
        source_hashes={p:sha256(local(root,p)) for p in CODE_PATHS}
        stamp=datetime.now().strftime('%Y%m%d-%H%M%S')
        tag=f'{stamp}-mmbrowsecomp-agent-{config["backend"]}-ar-{uuid.uuid4().hex[:8]}'
        launch_id=f'{stamp}-{uuid.uuid4().hex[:8]}'
        topic=_mkdir(root,TOPIC)
        if not (topic/'README.md').exists():
            private_write(topic/'README.md',
                '# MMBC development Agent smoke\n\nEach run has private inputs, results and summary. '
                f'execution-budget.lock protects the combined maximum of {BUDGET["max_agent_trajectories"]} SWE/MMBC trajectories; '
                'execution-reservation.json consumes a slot before resource wait, including failures. '
                'Preparation alone consumes no slot. No automatic restarts.\n')
        run_dir=topic/tag;run_dir.mkdir(mode=0o700)
        snapshots=run_dir/'inputs';snapshots.mkdir(mode=0o700)
        private_write(snapshots/'README.md',
            '# Private controller inputs\n\nNumbered snapshots preserve manifests, encrypted dataset, '
            'protocol, review/source evidence, original attachments and decode validation evidence. '
            'run.json maps snapshots to original paths and hashes. These are never model prompts.\n')
        snapshot_records=[]
        for i,(path,digest) in enumerate(sorted(inputs.items())):
            relative=f'inputs/{i:03d}.snapshot'
            data=local(root,path).read_bytes()
            private_write(run_dir/relative,data)
            if sha256(run_dir/relative)!=digest: raise ValueError('input changed during preparation')
            snapshot_records.append({'path':path,'sha256':digest,'snapshot':relative})
        logs=_paths(tag,launch_id)
        _mkdir(root,'outputs/logs/eval/smoke')
        command=['timeout','--signal=TERM','--kill-after=5s','590s',str(root/ENVS['gemma']),
                 '-B','scripts/stage1/run_mmbrowsecomp_agent_smoke.py','--run',str(run_dir.relative_to(root))]
        run={'run_tag':tag,'launch_id':launch_id,'created_at':now(),'run_type':'smoke',
            'mode':'real_agent','purpose':'Check actual model, search/visit/image observations and followup.',
            'manifest_path':str(local(root,manifest_path).relative_to(root)),'task_id':task_id,
            'config_source':str(local(root,config_path).relative_to(root)),
            'config':'ar.config.json','config_snapshot':config,'controller_python':ENVS['gemma'],
            'worker_python':worker_python,'model_path':config['target_path'],
            'gpu_uuid':gpu_uuid,'minimum_free_mib':minimum_free_mib,'proxy_dns_hosts':hosts,
            'budget':deepcopy(BUDGET),'input_snapshots':snapshot_records,'initial_images':images,
            'code_sha256':source_hashes,'tool_instructions':TOOL_INSTRUCTIONS,
            'search_providers':deepcopy(SEARCH_PROVIDERS),
            'assistant_rendering_policy':deepcopy(RENDERING_POLICY),
            'action_parsing_policy':deepcopy(ACTION_PARSING_POLICY),
            'warmup':{'max_new_tokens':0,'task_included':False},
            'temporary_directory':f'outputs/tmp/smoke/{tag}','results':'results',
            'command':command,**logs,'frozen_replay':{'performed':False,
                'requests':'results/requests.jsonl','worker':'results/worker.jsonl',
                'meaning':'Separate replay experiment required; no official task score or formal speed result.'}}
        write_json(run_dir/'run.json',run)
        write_json(run_dir/'ar.config.json',config)
        write_json(run_dir/'initial-request.json',initial)
        launch=['bash','scripts/launch_job.sh',tag,run['status_file'],*command]
        private_write(run_dir/'launch.sh','#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\n'
            'umask 077\ncd '+shlex.quote(str(root))+'\nexec '+shlex.join(launch)
            +' > '+shlex.quote(run['launcher_log'])+' 2>&1\n')
        private_write(run_dir/'README.md',
            '# Private real MMBC Agent smoke\n\n'
            '[run.json](run.json) contains fixed inputs, budgets, environments, hashes and log locations. '
            '[inputs/](inputs/README.md) contains private controller snapshots. '
            '[initial-request.json](initial-request.json) includes only original question/attachments. '
            '[ar.config.json](ar.config.json) preserves archived AR settings with context limit 8192. '
            '[launch.sh](launch.sh) runs through the shared status launcher. '
            'Execution adds results/ for raw worker records, complete requests/events and tools/, '
            'execution-reservation.json and summary.json. Interrupted summary-publication-* and '
            'summary-before-recovery-* records preserve diagnostic evidence. '
            'No official score or formal performance result.\n')
        return run_dir


def _revalidate(root,run_dir,run):
    tag=run.get('run_tag');launch_id=run.get('launch_id')
    if not isinstance(tag,str) or not isinstance(launch_id,str): raise ValueError('invalid run identity')
    if run_dir!=root/TOPIC/tag or run_dir.resolve()!=run_dir:
        raise ValueError('run directory must be the exact prepared real per-run directory')
    if run.get('run_type')!='smoke' or run.get('mode')!='real_agent' or run.get('budget')!=BUDGET:
        raise ValueError('prepared mode or budget differs')
    hosts=resources(run['gpu_uuid'],run['minimum_free_mib'],run['proxy_dns_hosts'])
    if hosts!=run['proxy_dns_hosts'] or any(run.get(k)!=v for k,v in _paths(tag,launch_id).items()):
        raise ValueError('prepared resource or log paths differ')
    for value in _paths(tag,launch_id).values(): local(root,value,exists=False)
    if (run.get('config')!='ar.config.json' or run.get('results')!='results'
            or run.get('controller_python')!=ENVS['gemma']
            or run.get('temporary_directory')!=f'outputs/tmp/smoke/{tag}'
            or run.get('tool_instructions')!=TOOL_INSTRUCTIONS
            or run.get('search_providers')!=SEARCH_PROVIDERS
            or run.get('assistant_rendering_policy')!=RENDERING_POLICY
            or run.get('action_parsing_policy')!=ACTION_PARSING_POLICY):
        raise ValueError('prepared paths or policies differ')
    initial,inputs,images=validate_frozen(root,run['manifest_path'],run['task_id'])
    config,python,archive=validate_config(root,run['config_source']);inputs.update(archive)
    if (config!=run.get('config_snapshot') or python!=run.get('worker_python')
            or run.get('model_path')!=config['target_path'] or images!=run.get('initial_images')):
        raise ValueError('prepared config, environment or original image evidence differs')
    if json.loads(local(run_dir,'ar.config.json').read_text())!=config \
            or json.loads(local(run_dir,'initial-request.json').read_text())!=initial:
        raise ValueError('prepared request or configuration differs')
    records=run.get('input_snapshots')
    if not isinstance(records,list) or len(records)!=len(inputs): raise ValueError('input snapshots differ')
    seen=set()
    for i,record in enumerate(records):
        path=record['path'];seen.add(path)
        if (record['snapshot']!=f'inputs/{i:03d}.snapshot' or inputs.get(path)!=record['sha256']
                or sha256(local(run_dir,record['snapshot']))!=record['sha256']):
            raise ValueError('prepared input snapshot hash differs')
    if seen!=set(inputs): raise ValueError('prepared input set differs')
    if set(run['code_sha256'])!=set(CODE_PATHS): raise ValueError('prepared source list differs')
    for path,digest in run['code_sha256'].items():
        if sha256(local(root,path))!=digest: raise ValueError('source changed since preparation')
    return initial,config


class DriverDeadline(BaseException):
    """Bypass ordinary model/tool Exception handlers when budget expires."""


def _deadline(_sig,_frame): raise DriverDeadline('driver wall clock exhausted')
def _interrupt(_sig,_frame): raise KeyboardInterrupt('operator stop')


def run_prepared(run_dir,*,root=ROOT,client_factory=StreamWorkerClient,
                 tokenizer_loader=None,web_factory=WebTools,gpu_wait=wait_gpu):
    """One persistent matching-environment AR worker, bounded on all exit paths."""
    root=Path(root).absolute();run_dir=local(root,run_dir,exists=False)
    run=json.loads(local(run_dir,'run.json').read_text())
    # No existing evidence may be overwritten by concurrent or repeated --run.
    if (run_dir/'execution-reservation.json').exists() or (run_dir/'summary.json').exists():
        raise FileExistsError('this prepared run was already attempted; create a new run')
    if (run_dir!=root/TOPIC/run.get('run_tag','')
            or not re.fullmatch(r'\d{8}-\d{6}-mmbrowsecomp-agent-(?:gemma|qwen-vispec|qwen-hivis)-ar-[0-9a-f]{8}',run.get('run_tag',''))
            or not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{8}',run.get('launch_id',''))):
        raise ValueError('run directory does not match prepared identity')
    with private_scope():
        private_write(run_dir/'execution-attempt.lock',now()+'\n')
    started=time.monotonic();client=executor=None;agent={};failure=None;warmup_ok=False
    worker={'exit_code':None};results=run_dir/'results';exit_code=1
    previous_env=dict(os.environ);old_umask=os.umask(0o077)
    signals=(signal.SIGALRM,signal.SIGINT,signal.SIGTERM,signal.SIGHUP)
    previous={s:signal.getsignal(s) for s in signals};timer=signal.getitimer(signal.ITIMER_REAL)
    pending=[];stage='revalidate_inputs';failure_record=None;cleanup_failure_record=None
    finalization_failure_record=None;finalization_stage='worker_cleanup';publications=[]
    try:
        signal.signal(signal.SIGALRM,_deadline)
        for s in signals[1:]: signal.signal(s,_interrupt)
        signal.setitimer(signal.ITIMER_REAL,BUDGET['driver_seconds'])
        initial,config=_revalidate(root,run_dir,run)
        stage='reserve_execution';reserve_execution(root,run_dir)
        stage='prepare_paths'
        for p in (results,results/'tools'):
            local(root,p,exists=False);p.mkdir(mode=0o700)
        private_write(results/'README.md',
            '# Private real trajectory\n\nworker.jsonl retains unchanged output IDs, text and traces. '
            'requests.jsonl/events.jsonl retain complete model inputs and actual observations. '
            '[tools/](tools/README.md) contains original download and search evidence.\n')
        private_write(results/'tools/README.md',
            '# Actual tool evidence\n\nRaw bodies, decoded payloads, progress and metadata are '
            'private per-call files. Events reference them; rejected images retain original evidence.\n')
        temporary=_mkdir(root,run['temporary_directory'])
        private_write(temporary/'README.md','# Per-run temporary files\n\nWorker/controller temporary files only.\n')
        cache=_mkdir(root,'outputs/cache/huggingface')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                          HF_HOME=str(cache),TMPDIR=str(temporary))
        # Do not initialize a worker or any network tools until reservation succeeds.
        stage='wait_gpu'
        with os.fdopen(os.open(local(root,run['wait_log'],exists=False),
                              os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as log:
            signal.setitimer(signal.ITIMER_REAL,min(BUDGET['gpu_wait_seconds'],
                             max(0.001,BUDGET['driver_seconds']-(time.monotonic()-started))))
            try: free=gpu_wait(run['gpu_uuid'],run['minimum_free_mib'],BUDGET['gpu_wait_seconds'],log)
            finally: signal.setitimer(signal.ITIMER_REAL,max(0.001,
                            BUDGET['driver_seconds']-(time.monotonic()-started)))
        # Hash inputs again after resource waiting, immediately before model loading.
        stage='post_wait_revalidation'
        initial,config=_revalidate(root,run_dir,run)
        stage='load_tokenizer'
        if tokenizer_loader is None:
            from transformers import AutoTokenizer
            tokenizer_loader=lambda path:AutoTokenizer.from_pretrained(path,local_files_only=True)
        tokenizer=tokenizer_loader(str(root/config['target_path']))
        stage='construct_tools'
        web=web_factory(results/'tools',max_calls=BUDGET['max_tool_calls'],
            max_bytes_per_call=BUDGET['max_bytes_per_call'],max_total_bytes=BUDGET['max_total_bytes'],
            max_redirects=BUDGET['max_redirects'],timeout_seconds=BUDGET['tool_seconds'],
            proxy_dns_hosts=run['proxy_dns_hosts'])
        executor=ToolExecutor(web,run['initial_images'])
        stage='start_worker'
        client=client_factory(python=run['worker_python'],config=run_dir/'ar.config.json',
            gpu_uuid=run['gpu_uuid'],log_path=run['worker_log'],output_path=results/'worker.jsonl',
            cwd=root,request_timeout=max(0.001,BUDGET['driver_seconds']-(time.monotonic()-started)),
            shutdown_timeout=BUDGET['worker_shutdown_seconds'])
        worker.update(started_at=now(),gpu_free_mib_at_launch=free,command=client.command,
                      worker_session=client.worker_session)
        client.__enter__()
        warmup=validate_request({'request_id':f'mmbc-warmup:{run["run_tag"]}',
            'benchmark':'mmbc-warmup','task_id':'load-only','turn_id':0,
            'messages':[{'role':'user','content':'Ready.'}],'generation':{'max_new_tokens':0}})
        stage='warmup'
        write_json(run_dir/'warmup-request.json',warmup);client.send(warmup);warmup_ok=True
        remaining=min(BUDGET['task_seconds'],BUDGET['driver_seconds']-(time.monotonic()-started))
        if remaining<=0: raise DriverDeadline()
        client.request_timeout=remaining
        stage='agent'
        agent=run_agent(AssistantTextClient(client,tokenizer),initial,executor,TOOL_INSTRUCTIONS,
            directory=results,max_turns=BUDGET['max_turns'],max_seconds=remaining)
    except BaseException as error:
        failure_record='failure.json'
        write_json(run_dir/failure_record,{'stage':stage,'type':type(error).__name__,
            'message':str(error),'traceback':traceback.format_exc(),'at':now()})
        failure={'type':type(error).__name__,'stage':stage,'message':'Inspect the private failure record.'}
        exit_code=130 if isinstance(error,KeyboardInterrupt) else 1
    finally:
        # One bounded cleanup window; subsequent operator signals are retained as failure.
        def defer(sig,_frame): pending.append(sig)
        for s in signals[1:]: signal.signal(s,defer)
        signal.setitimer(signal.ITIMER_REAL,12)
        try:
            if client is not None:
                try:
                    worker['exit_code']=client.close(graceful=failure is None)
                    if client.returncode!=worker['exit_code'] or worker['exit_code']!=0:
                        failure=failure or {'type':'WorkerExitError','message':'worker did not exit zero'}
                except BaseException as error:
                    cleanup_failure_record='cleanup-failure.json'
                    write_json(run_dir/cleanup_failure_record,{'stage':'worker_cleanup',
                        'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
                    worker.update(exit_code=client.returncode,cleanup_error_type=type(error).__name__)
                    failure=failure or {'type':'WorkerCleanupError','message':'bounded worker cleanup failed'}
            worker['finished_at']=now()
            # Fixed derived paths prevent run.json from redirecting failure artifacts.
            paths=_paths(run['run_tag'],run['launch_id'])
            finalization_stage='worker_status'
            write_json(local(root,paths['worker_status'],exists=False),worker)
            finalization_stage='trajectory_evidence'
            partial,images=trajectory_evidence(results,executor)
            if not agent: agent=partial
            else:
                # Counters must agree with archived requests/events, including failed attempts.
                for key in ('model_attempts','model_turns','parse_errors','tool_errors'):
                    if agent.get(key)!=partial[key]:
                        failure=failure or {'type':'EvidenceCountError','message':'trajectory counts differ'}
            passed=(failure is None and not pending and warmup_ok and worker['exit_code']==0
                and agent.get('model_turns',0)>0 and agent.get('model_turns')==agent.get('model_attempts')
                and agent.get('parse_errors')==0 and agent.get('tool_errors')==0
                and agent.get('termination') in ('finished','turn_limit')
                and images['delivered_new_payload_images']>=1 and images['image_followup_turns']>=1)
            if passed: exit_code=0
            summary={'run_tag':run['run_tag'],'run_type':'smoke','status':'passed' if passed else 'failed',
                'exit_code':exit_code,'finished_at':now(),'elapsed_seconds':time.monotonic()-started,
                'warmup_ok':warmup_ok,'agent':agent,'worker':worker,'failure':failure,
                'failure_record':failure_record,'cleanup_failure_record':cleanup_failure_record,
                'pending_stop_signals':pending,
                'initial_images':len(run.get('initial_images',[])),**images,
                'tool_stats':executor.web.stats if executor else None,'quality_evaluated':False,
                'official_task_score':None,'formal_speed_result':False,
                'requests':'results/requests.jsonl','events':'results/events.jsonl',
                'raw_worker':'results/worker.jsonl','tools':'results/tools',
                'frozen_replay':run.get('frozen_replay')}
            finalization_stage='summary_write'
            _publish_summary(run_dir,summary,publications)
        except BaseException as error:
            exit_code=1
            # Reserve one bounded second for private diagnostics and fallback summary.
            signal.setitimer(signal.ITIMER_REAL,1)
            # The attempt lock and preflight refusal establish ownership of any
            # canonical summary created here. Preserve it before publishing failure.
            if os.path.lexists(run_dir/'summary.json'):
                preserved=run_dir/f'summary-before-recovery-{uuid.uuid4().hex}.json'
                os.replace(run_dir/'summary.json',preserved);publications.append(preserved.name)
            publication_evidence=[path for path in publications if (run_dir/path).exists()]
            finalization_failure_record='finalization-failure.json'
            write_json(run_dir/finalization_failure_record,{'stage':finalization_stage,
                'type':type(error).__name__,'message':str(error),
                'traceback':traceback.format_exc(),'at':now(),
                'summary_publication_evidence':publication_evidence})
            _publish_summary(run_dir,{'run_tag':run['run_tag'],'run_type':'smoke',
                    'status':'failed','exit_code':1,'error_type':type(error).__name__,
                    'warmup_ok':warmup_ok,'agent':agent,'worker':worker,'finished_at':now(),
                    'failure':failure,'failure_record':failure_record,
                    'cleanup_failure_record':cleanup_failure_record,
                    'finalization_failure_record':finalization_failure_record,
                    'summary_publication_evidence':publication_evidence},publications)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            for s,handler in previous.items():signal.signal(s,handler)
            if timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(0.001,timer[0]-(time.monotonic()-started)),timer[1])
            os.environ.clear();os.environ.update(previous_env);os.umask(old_umask)
    print(json.dumps({'status':'passed' if exit_code==0 else 'failed','exit_code':exit_code}),flush=True)
    return exit_code


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',type=Path)
    for flag in ('manifest','config'):parser.add_argument('--'+flag,type=Path)
    parser.add_argument('--task-id');parser.add_argument('--gpu-uuid')
    parser.add_argument('--minimum-free-mib',type=int)
    parser.add_argument('--proxy-dns-host',action='append',default=[])
    args=parser.parse_args(argv)
    if args.prepare:
        if any(value is None for value in [args.manifest,args.config,args.task_id,args.gpu_uuid,args.minimum_free_mib]):
            parser.error('--prepare requires --manifest --task-id --config --gpu-uuid --minimum-free-mib')
        try:
            run_dir=prepare(manifest_path=args.manifest,task_id=args.task_id,config_path=args.config,
                gpu_uuid=args.gpu_uuid,minimum_free_mib=args.minimum_free_mib,proxy_dns_hosts=args.proxy_dns_host)
        except Exception as error:
            print(json.dumps({'status':'rejected','error_type':type(error).__name__,
                              'error':'Preparation rejected; frozen inputs or explicit settings are invalid.'}))
            return 1
        session='mmbc-'+run_dir.name
        launch_command=shlex.join(['tmux','new-session','-d','-s',session,'-c',str(ROOT),
                          'bash',str(run_dir.relative_to(ROOT)/'launch.sh')])
        run=json.loads((run_dir/'run.json').read_text())
        print(json.dumps({'run_tag':run['run_tag'],'run_dir':str(run_dir.relative_to(ROOT)),
            'tmux_session':session,'launcher_log':run['launcher_log'],'wait_log':run['wait_log'],
            'worker_log':run['worker_log'],'status_file':run['status_file'],'launch_command':launch_command}))
        return 0
    try:return run_prepared(args.run)
    except Exception as error:
        print(json.dumps({'status':'rejected','error_type':type(error).__name__}))
        return 1


if __name__=='__main__':raise SystemExit(main())
