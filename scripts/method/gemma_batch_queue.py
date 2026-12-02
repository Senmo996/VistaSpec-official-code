"""OSWorld batch throughput on existing pairs. See gemma-agent-sd-check.md, section 14."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.method import gemma_formal as formal, runs
from scripts.method.gemma_cache_rollout import CachedCollectionClient
from scripts.common.alfworld_runs import append_once, digest, directory, now, write

SCRIPT = Path(__file__).resolve()
PAIRS = ((2, 3), (0, 1), (4, 5))
BLOCK = 40  # Five trajectories, a multiple of the five-method rotation.


def manifest_path(out):
    return ROOT / 'outputs/data/osworld-gemma4' / out.name / 'manifest.json'


@contextmanager
def cached_client():
    import sdbench.client
    old = sdbench.client.StreamWorkerClient
    sdbench.client.StreamWorkerClient = CachedCollectionClient
    try:
        yield
    finally:
        sdbench.client.StreamWorkerClient = old


def start_job(parent, kind, label, action, indices, **settings):
    base = formal.read(parent / 'run.json')
    out, r = runs.archive(kind, label, 'eval')
    table = formal.gpu_table()
    if tuple(indices) not in PAIRS and not (len(indices) == 1 and indices[0] in range(6)):
        raise ValueError(f'Unexpected GPU assignment {indices}')
    r.update(purpose=label, parent=str(parent), benchmark='osworld', gpu_indices=list(indices),
             gpu_uuids=[table[g]['uuid'] for g in indices], gpu=indices[0], gpu_uuid=table[indices[0]]['uuid'],
             source_hashes=base['source_hashes'], seed=base['seed'],
             plan=base['plan'], configs=base['configs'], rollout_config=deepcopy(base['rollout_config']),
             budget=dict(base['budget'], project_gpu_limit=6, gpu_count=len(indices)),
             methods=base['methods'], max_new_tokens=base['max_new_tokens'], **settings)
    directory(out / 'results', '# Results\n\nFrozen inputs, progress and evidence for this part of the parent experiment.')
    if action == 'collect':
        directory(out / 'episodes', '# Episodes\n\nPer-task screenshots, requests and OSWorld replay outcomes.')
        r.update(minimum_turns=base['minimum_turns'], trajectory_samples=base['trajectory_samples'],
                 max_turns=base['max_turns'], wanted_tasks=len(r['samples']))
        r['budget'].update(candidate_tasks=len(r['samples']), measured_requests=0, methods=0)
        r['rollout_config'].pop('target_split_layer')
        write(out / 'worker.json', r['rollout_config'], exclusive=True)
    elif action == 'measure':
        qs = r.pop('requests')
        write(out/'results/requests.json', qs, exclusive=True)
        r['input_sha256'] = digest(out/'results/requests.json')
        r['budget'].update(measured_requests=len(qs), candidate_tasks=0)
        if kind == 'smoke':
            r['max_new_tokens'] = r['budget']['max_new_tokens'] = 8
    elif action == 'probe':
        r['rollout_config'].pop('target_split_layer')
        r['budget'].update(requests=2, max_new_tokens=384, measured_requests=0, candidate_tasks=0)
        write(out/'worker.json', r['rollout_config'], exclusive=True)
    r['acceptance'] = {'probe':'Both long development prompts succeed and the second reuses its verified prefix.',
        'collect':'Every allocated candidate has a complete episode outcome and an integrity-checked frozen task file.',
        'measure':'All five cold measurements per assigned request and a complete finite summary.'}[action]
    interpreter = base['environment']['controller'] if action == 'collect' else formal.PYTHON
    runs.seal(out, r, [ROOT / interpreter, '-B', '-u', SCRIPT, action, '--run-dir', out])
    runs.launch(out, r)
    print(now(), 'launched', label, list(indices), out, flush=True)
    return out


def terminal(out):
    r = formal.read(out/'run.json'); status = Path(r['logs']['status'])
    if status.exists():
        return status.read_text().splitlines()[0] == 'exit_code=0' and formal.read(out/'summary.json')['check_passed']
    if subprocess.run(['tmux','has-session','-t','='+r['tmux_session']], capture_output=True).returncode:
        if status.exists():
            return terminal(out)
        raise RuntimeError('Session vanished without status: '+str(out))
    return None


def wait_jobs(jobs):
    while True:
        states = [terminal(out) for out in jobs]
        if all(x is not None for x in states):
            return all(states)
        time.sleep(5)


def probe(out, run):
    import torch
    from scripts.method.gemma_cached_backend import GemmaCachedBackend
    source = Path(run['input_file'])
    if digest(source) != run['input_sha256']:
        raise ValueError('Development input changed')
    model = GemmaCachedBackend(run['rollout_config']); saved=[]
    for row in formal.read(source):
        if row['benchmark'] != 'osworld':
            continue
        for q in row['requests']:
            q=dict(q, generation=dict(max_new_tokens=run['budget']['max_new_tokens'], temperature=0., repetition_penalty=1.))
            response,_=model.generate(q)
            if response['status'] != 'ok' or not all(math.isfinite(v) and v >= 0 for v in response['timings'].values()):
                raise RuntimeError(str(response.get('error')))
            saved.append(dict(id=q['request_id'], cache=response['metadata']['cross_turn_cache'],
                tokens=len(response['output_token_ids']), peak_bytes=torch.cuda.max_memory_allocated(0)))
            model.release_idle_resources()
    if len(saved)!=2 or not saved[1]['cache']['reused_tokens']:
        raise RuntimeError('Long prefix smoke did not reuse the previous prompt')
    write(out/'results/probe.json',saved,exclusive=True)
    return dict(requests=len(saved), raw_results='results/probe.json')


def checked_tasks(out, run):
    tasks=formal.read(manifest_path(out))['tasks']
    if [t['task_id'] for t in tasks] != [s['task_id'] for s in run['samples']]:
        raise ValueError('Incomplete or reordered candidate outcomes')
    for task in tasks:
        if digest(task['task_file']) != task['task_file_sha256']:
            raise ValueError('Changed frozen task: '+task['task_id'])
    return tasks


def collect(out, run):
    with cached_client():
        try:
            formal.collect(out,run)
        except RuntimeError as e:
            # The parent assigns additional candidates in fixed order. A short
            # episode is a valid outcome once all assigned candidates ran.
            if not str(e).startswith('Fixed candidate budget exhausted:'):
                raise
    tasks=checked_tasks(out,run)
    return dict(attempted=len(tasks), eligible=sum(t['eligible'] for t in tasks), manifest=str(manifest_path(out)))


def ordered_wave(candidates, lane_tasks):
    by_id={t['task_id']:t for tasks in lane_tasks for t in tasks}
    if len(by_id)!=sum(map(len,lane_tasks)) or set(by_id)!={s['task_id'] for s in candidates}:
        raise ValueError('Missing, unexpected or duplicate candidate')
    return [by_id[s['task_id']] for s in candidates]


def recover_capacity(lanes, pair):
    """Finish failed single-card assignments on the previously checked pair, once."""
    for lane in lanes:
        if terminal(lane) is True:
            continue
        job = formal.read(lane/'run.json')
        error = formal.read(lane/'summary.json').get('error') or {}
        if len(job['gpu_indices']) != 1 or 'out of memory' not in str(error).lower():
            raise RuntimeError(f'Collection failure requires diagnosis: {lane} {error}')
        if manifest_path(lane).exists():
            snapshot = lane/'results'/('manifest.' + job['launch_id'] + '.json')
            write(snapshot, formal.read(manifest_path(lane)), exclusive=True)
            job.setdefault('preserved_manifests', []).append(dict(path=str(snapshot),sha256=digest(snapshot)))
        table = formal.gpu_table()
        job.update(gpu_indices=list(pair), gpu_uuids=[table[g]['uuid'] for g in pair],
                   gpu=pair[0], gpu_uuid=table[pair[0]]['uuid'])
        job['rollout_config']['target_split_layer'] = 24
        job['budget']['gpu_count'] = 2
        hashes = dict(job['source_hashes'])
        formal.renew_launch(lane, job, 'Confirmed single-GPU capacity failure. Resume the same formal candidates on the validated pair, with saved response verification.')
        job['source_hashes'] = hashes
        write(lane/'run.json', job)
        write(lane/'worker.json', job['rollout_config'])
        formal.launch_job(lane, job)
        if not wait_jobs([lane]):
            raise RuntimeError('Paired capacity recovery failed: '+str(lane))


def collect_wave_data(out,run,pair):
    manifest=manifest_path(out)
    directory(manifest.parent,'# OSWorld formal histories\n\n[manifest.json](manifest.json) gives candidate order, task hashes and paths to the source collection runs.')
    append_once(manifest.parent.parent/'README.md',f'- [{out.name}]({out.name}/README.md): pooled BF16 collection.')
    tasks=[];sources=[];eligible=0
    while eligible < run['wanted_tasks']:
        needed=run['wanted_tasks']-eligible
        candidates=run['samples'][len(tasks):len(tasks)+needed]
        if not candidates:
            raise RuntimeError('OSWorld candidate budget exhausted')
        lanes=[start_job(out,'formal','gemma-osworld-collect','collect',[gpu],samples=candidates[i::2])
               for i,gpu in enumerate(pair) if candidates[i::2]]
        sources.extend(str(lane) for lane in lanes)
        while True:
            counts=[formal.read(manifest_path(p)) if manifest_path(p).exists() else {} for p in lanes]
            write(out/'results/live.json',dict(at=now(),stage='rollout',eligible=eligible+sum(m.get('eligible',0) for m in counts),
                attempted=len(tasks)+sum(len(m.get('tasks',[])) for m in counts),lanes=sources))
            states=[terminal(p) for p in lanes]
            if all(state is not None for state in states):
                if not all(states):
                    recover_capacity(lanes,pair)
                break
            time.sleep(10)
        wave=ordered_wave(candidates,[checked_tasks(p,formal.read(p/'run.json')) for p in lanes])
        for task in wave:
            tasks.append(dict(task,rank=len(tasks)))
        chosen=[t for t in tasks if t['eligible']];eligible=len(chosen)
        write(manifest,dict(run_type='formal',source_run=str(out),model='gemma4-12b',tasks=tasks,
            worker_scope='See the source collection run and generation_launch_id on each task for placement and any verified prefix recovery.',
            selected_tasks=[t['task_id'] for t in chosen],
            eligible=eligible,wanted=run['wanted_tasks'],collection_runs=sources,created_at=now()))
    requests=[]
    for t in chosen:
        n=min(run['trajectory_samples'],t['turns'])
        for k,turn in enumerate(formal.trajectory_turns(t['turns'],n)):
            requests.append(dict(task_id=t['task_id'],task_file=t['task_file'],task_file_sha256=t['task_file_sha256'],
                benchmark='osworld',turn=turn,stratum=k,weight=t['turns']/n))
    write(out/'results/requests.json',requests,exclusive=True)
    write(out/'results/data.json',dict(manifest=str(manifest),tasks=eligible,attempted=len(tasks),requests=len(requests)),exclusive=True)


def merge_blocks(requests, blocks, methods):
    merged=[];offset=0
    for qs,rows,lane in blocks:
        if qs!=requests[offset:offset+len(qs)] or len(rows)!=len(qs)*len(methods):
            raise ValueError('Incomplete or displaced shard')
        for i,q in enumerate(qs,offset):
            for pos in range(len(methods)):
                row=rows[(i-offset)*len(methods)+pos]
                if any(row[k]!=v for k,v in q.items()) or row['order']!=pos or row['method']!=methods[(i+pos)%len(methods)]:
                    raise ValueError('Request, provenance or rotation mismatch')
                if not all(math.isfinite(x) and x>=0 for x in row['timings'].values()):
                    raise ValueError('Invalid measurement time')
                merged.append(dict(row,measurement_lane=lane))
        offset+=len(qs)
    if offset!=len(requests): raise ValueError('Incomplete shard coverage')
    table=formal.summarize_records(requests,merged,methods)
    return merged,table


def distribution(out,run):
    qs=formal.read(out/'results/requests.json');methods=run['methods']
    if len(qs)!=run['wanted_tasks']*run['trajectory_samples'] or BLOCK%len(methods):
        raise ValueError('Unexpected number of requests or method rotation')
    parent=formal.read(Path(run['parent'])/'run.json');owners={}
    for v in parent['jobs']['formal']:
        sibling=formal.read(Path(v)/'run.json')
        if Path(v)!=out and sibling['gpu_indices']:owners[tuple(sibling['gpu_indices'])]=Path(v)
    home=tuple(run['gpu_indices']); pending=list(range(0,len(qs),BLOCK)); active={}; assignments={};done=set()
    while pending or active:
        for pair,(start,path) in list(active.items()):
            status=terminal(path)
            if status is False:raise RuntimeError('Failed measurement shard '+str(path))
            if status: done.add(start);del active[pair]
        table=formal.gpu_table(); busy=formal.active_project_gpus(table)
        for pair in (home,*(p for p in PAIRS if p!=home)):
            if not pending:break
            if pair in active or any(table[g]['memory']>=500 for g in pair):continue
            if pair!=home and (pair not in owners or terminal(owners[pair]) is not True or set(pair)&busy):continue
            start=pending.pop(0)
            path=start_job(out,'formal',f'gemma-osworld-requests-{start:03d}','measure',pair,
                requests=qs[start:start+BLOCK], global_offset=start)
            assignments[start]=path;active[pair]=(start,path)
            write(out/'results/measurement-shards.json',{str(k):str(v) for k,v in assignments.items()})
        finished=sum(len(qs[k:k+BLOCK])*len(methods) for k in done)
        for _,path in active.values():
            live=path/'results/live.json'
            if live.exists():finished+=formal.read(live).get('completed',0)
        write(out/'results/live.json',dict(at=now(),stage='measurement',completed=finished,planned=len(qs)*len(methods),
            active={str(k):str(v[1]) for k,v in active.items()},blocks_remaining=len(pending)))
        if pending or active:time.sleep(10)
    blocks=[]
    for _,path in sorted(assignments.items()):
        shard=formal.read(path/'run.json')
        rows=[json.loads(l) for l in (path/'results/measurements.jsonl').read_text().splitlines()]
        blocks.append((formal.read(path/'results/requests.json'),rows,dict(run_tag=path.name,gpu_indices=shard['gpu_indices'],gpu_uuids=shard['gpu_uuids'])))
    merged,metrics=merge_blocks(qs,blocks,methods)
    with (out/'results/measurements.jsonl').open('x') as f:
        for row in merged:f.write(json.dumps(row)+'\n')
    result=dict(run_type=run['run_type'],run_tag=out.name,metrics=metrics,raw_results='measurements.jsonl',shards='measurement-shards.json')
    write(out/'results/main-table.json',result,exclusive=True)
    return dict(main_table=result,data=formal.read(out/'results/data.json'),actual_measurements=len(merged))


def execute(out,run):
    home=run['gpu_indices']; gates=run['collection_optimization']['validation_runs']
    if tuple(home) not in PAIRS or not all(formal.read(Path(p)/'summary.json').get('adoption_ready') for p in gates):
        raise ValueError('Unexpected pair or missing cache validation')
    gate=formal.read(Path(run['batch_cpu_smoke'])/'summary.json')
    if not gate.get('check_passed'):raise ValueError('Scheduling smoke not passed')
    dev=Path(run['batch_measure_smoke_source'])
    devrun=formal.read(dev/'run.json')
    if devrun['run_type']!='smoke' or devrun['benchmark']!='osworld':
        raise ValueError('Paired measurement smoke requires OSWorld development data')
    test_requests=formal.read(dev/'results/requests.json')[:1]
    pair_probe=start_job(out,'smoke','gemma-osworld-paired-shard','measure',home,requests=test_requests,global_offset=0)
    if not wait_jobs([pair_probe]):
        raise RuntimeError('Paired measurement smoke failed: '+str(pair_probe))
    long_gate=next(Path(p) for p in gates if formal.read(Path(p)/'run.json').get('phase')=='long')
    frozen=long_gate/'results/inputs.json'
    probes=[start_job(out,'smoke','gemma-osworld-single-cache','probe',[home[0]],input_file=str(frozen),input_sha256=digest(frozen))]
    single_ok=wait_jobs(probes)
    write(out/'results/batch-gates.json',dict(paired_smoke=str(pair_probe),single_smoke=str(probes[0]),
          single_ok=single_ok,pair=home,at=now()),exclusive=True)
    if single_ok:
        print(now(),'capacity smoke passed; two independent collection workers',home,flush=True)
        collect_wave_data(out,run,home)
    else:
        print(now(),'capacity smoke failed; using validated paired collector',home,flush=True)
        with cached_client():formal.collect(out,run)
    return distribution(out,run)


def main(action,out):
    r=formal.read(out/'run.json');code=1;result={}
    try:
        formal.check_sources(r)
        os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
        if action=='cpu':
            subprocess.run([sys.executable,'-B','-m','unittest','-v','tests.test_gemma_batch_queue'],check=True,cwd=ROOT)
            result=dict(tests=2,fixture_rows=600,exact_metric_match=True)
        elif action=='measure':
            if digest(out/'results/requests.json')!=r['input_sha256']:raise ValueError('Shard inputs changed')
            formal.measure(out);result=dict(main_table=formal.read(out/'results/main-table.json'),actual_measurements=r['budget']['measured_requests']*len(r['methods']))
        else:
            os.environ['CUDA_VISIBLE_DEVICES']=','.join(r['gpu_uuids'])
            result={'probe':probe,'collect':collect,'execute':execute}[action](out,r)
        code=0
    except BaseException as exc:
        traceback.print_exc();result.update(error=dict(type=type(exc).__name__,message=str(exc)))
    return formal.finish(out,code,**result)


def arm(out):
    """Replace only a queued OSWorld launch after an archived scheduling smoke."""
    run = formal.read(out/'run.json')
    parent = Path(run['parent'])
    parent_run = formal.read(parent/'run.json')
    def require_queued():
        state = formal.read(parent/'results/state.json')
        if (str(out) not in state['pending'] or run['benchmark'] != 'osworld'
                or run['run_type'] != 'formal' or run.get('batch_cpu_smoke')
                or manifest_path(out).exists() or (out/'results/data.json').exists()):
            raise ValueError('Expected a fresh queued formal OSWorld launch')
        # The existing dispatcher must still be blocked on all three pairs.
        if {tuple(g) for g in state['active'].values()} != set(PAIRS):
            raise ValueError('Dispatcher may already be assigning OSWorld')
        for path in state['active']:
            if terminal(Path(path)) is not None:
                raise ValueError('Dispatcher state is changing')
    require_queued()
    formal.check_sources(run)
    hashes = dict(run['source_hashes'])
    hashes[str(SCRIPT.relative_to(ROOT))] = digest(SCRIPT)
    smoke, check = runs.archive('smoke','gemma-osworld-batch-queue','profile')
    check.update(purpose='CPU replay of three scheduling blocks, including delayed pair release, fixed '
                 'candidate selection, error rejection and exact equality of final metrics.',
                 source_hashes={**hashes,'tests/test_gemma_batch_queue.py':digest(ROOT/'tests/test_gemma_batch_queue.py')},
                 gpu_indices=[],gpu_uuids=[],budget=dict(fixture_rows=600,gpu_count=0,retries=0),
                 fixture=str(next(Path(p) for p in parent_run['jobs']['formal'] if formal.read(Path(p)/'run.json')['benchmark']=='balrog')),
                 acceptance='Two scheduling regression cases pass. No GPU measurements are generated.')
    runs.seal(smoke,check,[sys.executable,'-B','-u',SCRIPT,'cpu','--run-dir',smoke])
    runs.launch(smoke,check)
    if not wait_jobs([smoke]):
        raise RuntimeError('CPU scheduling smoke failed: '+str(smoke))
    dev = ROOT/'outputs/experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-osworld-d34226'
    if not formal.read(dev/'summary.json').get('check_passed'):
        raise ValueError('Missing prior OSWorld development evidence')
    require_queued()
    run['command'][3] = str(SCRIPT)
    run.update(batch_cpu_smoke=str(smoke), batch_measure_smoke_source=str(dev),
               batch_pairs=list(PAIRS), measurement_block_requests=BLOCK)
    run['budget'].update(project_gpu_limit=6, gpu_count=6, gpu_count_per_timed_request=2,
        allowed_indices=list(range(6)), single_collection_workers=2, capacity_recovery='one placement change only on confirmed OOM')
    formal.renew_launch(out,run,'User requested shorter batch completion on GPUs 0 through 5. '
        'Use separate BF16 collection workers after a bounded capacity check and assign intact five-method '
        'request blocks to released A40 pairs. Original active benchmark sessions stay in place.')
    run['source_hashes'] = hashes
    write(out/'run.json',run)
    print(json.dumps(dict(queued=str(out),launch_id=run['launch_id'],cpu_smoke=str(smoke),
                          pairs=PAIRS,tmux_session=run['tmux_session'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('arm','cpu','execute','probe','collect','measure'))
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='arm':
        arm(args.run_dir.resolve())
    else:
        raise SystemExit(main(args.action,args.run_dir.resolve()))
