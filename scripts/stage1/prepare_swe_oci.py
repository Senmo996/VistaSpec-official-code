#!/usr/bin/env python3
"""Create/query bounded OCI preparation runs; no model or scoring imports."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sdbench.swe_oci import (Budget, Registry, install_tools, lock, now, pin_from_headers,
                            prepare_environment, sha256, validate_task, write_json)

FORMAL_TASKS = 'outputs/data/swe-bench-verified/78f471bf655a-test-formal-v1/tasks.jsonl'
DEV_MANIFEST = 'outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/manifest.json'
PINS = 'outputs/data/swe-oci/environments-v1/pins.json'
TOOLS = 'outputs/cache/swe-oci-tools'
CACHE = 'outputs/cache/swe-oci-environments-v1'
DEV_ID = 'marshmallow-code__marshmallow-1359'


def pin_tasks(tasks, manifest_path, registry):
    """Checkpoint each HEAD result; reruns retain the original immutable pin."""
    tasks = [validate_task(task) for task in tasks]
    identifiers = [t['instance_id'] for t in tasks]
    if len(set(identifiers)) != len(identifiers): raise ValueError('duplicate instance id')
    manifest_path = Path(manifest_path)
    with lock(manifest_path.with_suffix('.lock')):
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'pins':[]}
        cached = {pin['instance_id']:pin for pin in previous['pins']}
        pins = {}
        for task in tasks:
            existing = cached.get(task['instance_id'])
            if existing:
                if any(existing.get(key) != value for key,value in task.items()):
                    raise ValueError('cached task identity differs from input')
                valid = pin_from_headers(task,{'Docker-Content-Digest':existing['source_digest'],
                                               'Content-Type':existing['source_media_type']})
                if existing.get('source_reference') != valid['source_reference']:
                    raise ValueError('cached immutable reference changed')
                pins[task['instance_id']] = existing
        failures = []
        def checkpoint():
            record = {'schema_version':1,'status':'complete' if len(pins)==len(tasks) else 'partial',
                      'expected_count':len(tasks),'pinned_count':len(pins),'updated_at':now(),
                      'pins':[pins[key] for key in identifiers if key in pins], 'failures':failures,
                      'environment_readiness':'pins_only; no executable readiness implied'}
            write_json(manifest_path,record)
            return record
        checkpoint()
        # Main-thread requests let the outer SIGALRM/SIGTERM interrupt active
        # socket reads, with no executor queue that could continue after cancel.
        for task in tasks:
            if task['instance_id'] in pins: continue
            try:
                pins[task['instance_id']] = registry.pin(task)
            except Exception as error:
                failures.append({'instance_id':task['instance_id'],'error':type(error).__name__,
                                 'detail':str(error),'at':now()})
                checkpoint()
                if isinstance(error,TimeoutError): raise
                if len(failures) >= 3:
                    raise RuntimeError('three registry failures; halted remaining HEAD requests') from error
            checkpoint()
            print(json.dumps({'event':'pin_progress','pinned':len(pins),'expected':len(tasks),
                              'failures':len(failures)}),flush=True)
        result = checkpoint()
        if failures: raise RuntimeError(f'{len(failures)} registry pin requests failed')
        return result


def create_run(action, instance_id):
    timestamp = now()[:19].replace('-','').replace(':','').replace('T','-')
    run_tag = timestamp + '-swe-oci-' + action + '-' + uuid.uuid4().hex[:6]
    launch_id = timestamp + '-' + uuid.uuid4().hex[:6]
    relative = Path('outputs/experiments/smoke/swe-oci-environments')/run_tag
    run = ROOT/relative
    run.mkdir(parents=True)
    log_base = Path('outputs/logs/other/smoke')/(run_tag+'.'+launch_id)
    (ROOT/log_base.parent).mkdir(parents=True,exist_ok=True)
    run_json = relative/'run.json'
    cmd = ['/usr/bin/python3.10','-B','scripts/stage1/prepare_swe_oci.py','--run',str(run_json)]
    status = str(log_base)+'.status'
    log = str(log_base)+'.launcher.log'
    config = {'run_tag':run_tag,'launch_id':launch_id,'run_type':'smoke','action':action,
              'instance_id':instance_id,'purpose':'Bounded official OCI environment infrastructure preparation; no task solving or grading',
              'command':cmd,'log_path':log,'status_path':status,'created_at':now(),
              'budget':{'seconds':1800,'metadata_bytes':20*1024**2,'package_bytes':30*1024**2,
                        'layer_bytes':4*1024**3,'cache_bytes':20*1024**3,'min_free_bytes':100*1024**3},
              'resource_limits':{'gpus':0,'outer_prepare_processes':1,'HEAD_workers':1,'request_retries':1,
                                 'skopeo_internal_concurrency':'upstream default',
                                 'layer_budget_semantics':'sum of selected compressed layer descriptors; retries not included',
                                 'skopeo_retry_transfer_bytes':'not measured'},
              'formal_tasks_path':FORMAL_TASKS,'pins_path':PINS,'tools_path':TOOLS,'cache_path':CACHE,
              'code_sha256':{name:sha256(ROOT/name) for name in ('sdbench/swe_oci.py','scripts/stage1/prepare_swe_oci.py')
                             if (ROOT/name).exists()}}
    if (ROOT/FORMAL_TASKS).exists(): config['formal_tasks_sha256']=sha256(ROOT/FORMAL_TASKS)
    write_json(run/'run.json',config)
    launcher = run/'launcher.sh'
    launcher.write_text('#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd '+shlex.quote(str(ROOT))+
                        '\nexec '+shlex.join(cmd)+' > '+shlex.quote(log)+' 2>&1\n')
    launcher.chmod(0o755)
    (run/'README.md').write_text('# SWE OCI preparation smoke\n\n[run.json](run.json) fixes the purpose, command and budget. '
                               '[launcher.sh](launcher.sh) runs one recorded launch. summary.json is written on exit. '
                               'This is infrastructure preparation; no benchmark score is produced.\n')
    session='swe-oci-'+run_tag
    launch=shlex.join(['tmux','new-session','-d','-s',session,'-c',str(ROOT),'bash',str(launcher)])
    return {'run_tag':run_tag,'run_json':str(run_json),'tmux_session':session,'launch_command':launch,
            'log_path':log,'status_path':status,'result_directory':str(relative)}


def execute(path):
    path=Path(path).absolute()
    config=json.loads(path.read_text())
    if config['run_type'] != 'smoke': raise ValueError('this preparation entrypoint only runs infrastructure smoke')
    status=ROOT/config['status_path']
    if status.exists() or status.is_symlink(): raise FileExistsError(status)
    budget=Budget(**config['budget'])
    summary={'run_tag':config['run_tag'],'run_type':'smoke','started_at':now(),
             'log_path':config['log_path'],'action':config['action'],'check_result':'failed'}
    exit_code=1
    def interrupted(signum,frame): raise KeyboardInterrupt(f'signal {signum}')
    def deadline_expired(signum,frame): raise TimeoutError('preparation hard deadline exhausted')
    old_term=signal.signal(signal.SIGTERM,interrupted)
    old_hup=signal.signal(signal.SIGHUP,interrupted)
    old_alarm=signal.signal(signal.SIGALRM,deadline_expired)
    old_timer=signal.setitimer(signal.ITIMER_REAL,budget.remaining())
    print(json.dumps({'event':'started',**config}),flush=True)
    try:
        for name,digest in config['code_sha256'].items():
            if sha256(ROOT/name) != digest: raise ValueError('preparation code changed after run creation')
        registry=Registry(budget)
        action=config['action']
        if action == 'tools':
            summary['tools']=install_tools(ROOT/config['tools_path'],budget)
        elif action == 'pin-formal':
            if sha256(ROOT/config['formal_tasks_path']) != config['formal_tasks_sha256']:
                raise ValueError('task metadata changed after run creation')
            tasks=[json.loads(line) for line in (ROOT/config['formal_tasks_path']).read_text().splitlines()]
            if len(tasks) != 500: raise ValueError('formal metadata must contain exactly 500 tasks')
            record=pin_tasks(tasks,ROOT/config['pins_path'],registry)
            summary.update(pinned_count=record['pinned_count'],pins_path=config['pins_path'],
                           environment_readiness='500 pins only; images not downloaded')
        else:
            install_tools(ROOT/config['tools_path'],budget)
            if action == 'prepare-dev':
                dev=json.loads((ROOT/DEV_MANIFEST).read_text())
                task=next(x for x in dev['infrastructure'] if x['instance_id']==DEV_ID)
                task={**task,'image':'swebench/sweb.eval.x86_64.'+DEV_ID.replace('__','_1776_')+':latest'}
                dev_pins=ROOT/'outputs/data/swe-oci/dev-v1/pins.json'
                record=pin_tasks([task],dev_pins,registry)
                pin=record['pins'][0]
            elif action == 'prepare-instance':
                record=json.loads((ROOT/config['pins_path']).read_text())
                pin=next(x for x in record['pins'] if x['instance_id']==config['instance_id'])
            else: raise ValueError('unknown preparation action')
            summary['environment']=prepare_environment(pin,ROOT/config['cache_path'],ROOT/config['tools_path'],
                                                       registry,budget)
        summary['check_result']='passed'
        exit_code=0
    except BaseException as error:
        summary['failure']={'type':type(error).__name__,'detail':str(error)}
        traceback.print_exc()
        exit_code=130 if isinstance(error,KeyboardInterrupt) else 1
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old_alarm)
        signal.signal(signal.SIGTERM,old_term)
        signal.signal(signal.SIGHUP,old_hup)
        if old_timer[0]: signal.setitimer(signal.ITIMER_REAL,*old_timer)
        summary.update(exit_code=exit_code,finished_at=now(),budget_used=budget.used)
        write_json(path.parent/'summary.json',summary)
        with status.open('x') as stream:
            stream.write(f'exit_code={exit_code}\nfinished_at={summary["finished_at"]}\n')
        print(json.dumps({'event':'finished','exit_code':exit_code,'summary':str(path.parent/'summary.json')}),flush=True)
    return exit_code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--create',action='store_true')
    mode.add_argument('--run')
    parser.add_argument('--action',choices=('tools','pin-formal','prepare-dev','prepare-instance'),default='tools')
    parser.add_argument('--instance-id')
    args=parser.parse_args()
    if args.run: return execute(args.run)
    if args.action=='prepare-instance' and not args.instance_id: parser.error('--instance-id is required')
    print(json.dumps(create_run(args.action,args.instance_id),indent=2))
    return 0


if __name__ == '__main__': sys.exit(main())
