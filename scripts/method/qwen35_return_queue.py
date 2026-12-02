"""Schedule Qwen3.5 ReTurn development, correctness gates and three cold formal measurements."""
import argparse
from collections import Counter, deque
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.method import qwen35_main as baseline, runs
from scripts.method.qwen35_return_data import METHODS, freeze, read

PAIRS = ((2,3),(4,5))
PLAN = 'docs/research/qwen35-feasibility.md#return-fp32'
FIT = dict(seed=0,rank=64,lr=0.001,epochs=4,anchors=4)
PYTHON = baseline.PYTHON
SCRIPT = Path(__file__).resolve()
EXTRA = [SCRIPT, *[SCRIPT.with_name('qwen35_return'+suffix+'.py') for suffix in ('','_fit','_data')],
         ROOT/'sdbench/backends/gemma_return.py',
         ROOT/'envs/qwen35/lib/python3.12/site-packages/dflash/model.py']


def state(out, **values):
    write(out/'results/state.json',dict(at=now(),**values))


def cpu_check():
    out, run = runs.archive('smoke', 'qwen35-return-cpu')
    run.update(purpose='Validate three-drafter Qwen3.5 ReTurn on tiny CPU models before queuing GPU work.',
               plan=PLAN, gpu_indices=[], budget=dict(gpu_count=0),
               source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [*EXTRA,ROOT/'tests/test_qwen35_return.py']})
    runs.seal(out,run,['env','CUDA_VISIBLE_DEVICES=',PYTHON,'-B','-m','unittest','tests.test_qwen35_return','-v'])
    run_code = subprocess.run(['bash',str(out/'launch.sh')]).returncode
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',check_passed=run_code==0,
          exit_code=run_code,state='completed' if run_code==0 else 'failed',finished_at=now(),logs=run['logs']))
    if not baseline.terminal(out):
        raise RuntimeError(f'CPU smoke failed, see {out}')
    return str(out)


def prepare(base):
    src = read(base/'run.json')
    if src['run_type'] != 'formal' or src['budget']['gpu_pairs'] != [list(p) for p in PAIRS]:
        raise ValueError('Expected four-GPU baseline recovery')
    if src['source_hashes'] != baseline.protocol() or src['matrix'] != read(baseline.MATRIX):
        raise ValueError('Baseline implementation or matrix drift')
    if src['matrix']['enable_thinking'] or src['matrix']['allow_tf32'] or src['matrix']['dtype']!='float32':
        raise ValueError('Expected FP32 non-thinking protocol')
    scope = freeze(base)
    checked = cpu_check()
    out,run = runs.archive('formal','qwen35-return-queue')
    directory(out/'results','# ReTurn queue\n\nFrozen split, child runs, progress and seven-method table.')
    split = out/'results/split.json'
    write(split,scope,exclusive=True)
    sources = dict(src['source_hashes'], **{str(p.relative_to(ROOT)):digest(p) for p in EXTRA})
    run.update(purpose='Measure full ReTurn on all three Qwen3.5 drafters on the 1,600 existing cold requests.',
               plan=PLAN,baseline=str(base),cpu_smoke=checked,resources=src['resources'],seed=0,fit=FIT,matrix=src['matrix'],
               code_version=src['code_version'],environment=str(PYTHON),source_hashes=sources,
               split=str(split),split_sha256=digest(split),frozen_sha256=src['frozen_sha256'],
               budget=dict(gpu_pairs=PAIRS,fitting_gpus=[2,3,4,5],train_requests=192,validation_requests=48,development_max_new_tokens=512,
                           heldout_requests=1600,new_measurements=4800,reference_measurements=6400,
                           retries=0,wall_clock_limit=None),
               acceptance='Successful baseline, finite development training, independently selected checkpoints, '
                          'passing AR token/stop smoke, complete seven-way paired coverage with reported agreement.')
    run['logs']['wait'] = run['logs']['launcher'].replace('.launcher.log','.wait.log')
    runs.seal(out,run,[sys.executable,'-B','-u',SCRIPT,'coordinate','--run-dir',out])
    state(out,stage='waiting_for_baseline',baseline=str(base))
    runs.launch(out,run)
    print(out)


def child(parent, run, stage, label, kind, pair, table, **args):
    out,r = runs.archive(kind,'qwen35-return-'+label, 'train' if stage=='fit' else 'data' if stage=='extract' else 'eval')
    directory(out/'results','# Qwen3.5 ReTurn\n\nStage evidence and status.')
    r.update({k:run[k] for k in ('plan','source_hashes','matrix','code_version','environment','seed','resources','baseline')},
             purpose=f'Qwen3.5 ReTurn {label} on reserved pair {pair}.',parent=str(parent),stage=stage,
             gpu_indices=list(pair),gpu_uuids=[table[g]['uuid'] for g in pair],**args)
    write(out/'placement.json',{k:r[k] for k in ('gpu_indices','gpu_uuids')},exclusive=True)
    runs.seal(out,r,[PYTHON,'-B','-u',SCRIPT,'execute','--run-dir',out])
    runs.launch(out,r)
    return out


def verify_sources(r):
    for name,sha in r['source_hashes'].items():
        if digest(ROOT/name) != sha:
            raise ValueError(f'Changed source: {name}')


def verified_checkpoints(r):
    paths = {}
    for m in METHODS:
        rec = r['checkpoints'][m]
        if digest(rec['path']) != rec['sha256']:
            raise ValueError(f'Changed checkpoint: {m}')
        paths[m] = rec['path']
    return paths


def check_file_hashes(rows):
    checked = {}
    for q in rows:
        path,sha = q['task_file'],q['task_file_sha256']
        if path not in checked:
            checked[path] = digest(path)
        if checked[path] != sha:
            raise ValueError(f'Changed trajectory: {path}')


def execute(out,r):
    allowed = [(i,) for pair in PAIRS for i in pair] if r['stage']=='fit' else PAIRS
    if tuple(r['gpu_indices']) not in allowed:
        raise ValueError('Invalid GPU pair')
    baseline.setup_gpu(out,r)
    verify_sources(r)
    from scripts.method.qwen35_return import ReTurn
    from scripts.method.qwen35_return_fit import extract, train, request_at, fitting_backend
    result = out/'results'
    stage = r['stage']
    rows = r['rows']
    check_file_hashes(rows)
    if stage in ('pilot','extract'):
        backend = ReTurn(r['matrix'],METHODS)
        catalog = []
        for i,row in enumerate(rows):
            path = result/f'features-{i:03d}.pt'
            extract(backend,row,r['budget']['max_new_tokens'],path)
            catalog.append(dict(row,features=str(path)))
            state(out,stage=stage,completed=i+1,total=len(rows))
        write(result/'features.json',catalog,exclusive=True)
        if stage=='extract':
            return dict(actual_requests=len(catalog),features='results/features.json')
        import gc
        import torch
        del backend
        gc.collect()
        torch.cuda.empty_cache()
        settings = dict(FIT,epochs=1,anchors=1)
        ck = {}
        weights = directory(out/'checkpoints','# Smoke-only C3 weights\n\nOne learned corrector per Qwen3.5 drafter.')
        for m in METHODS:
            path = weights/(m+'.pt')
            fitting = fitting_backend(r['matrix'],m)
            train(fitting,m,catalog,settings,path,result/(m+'-fit.json'))
            del fitting
            gc.collect()
            torch.cuda.empty_cache()
            ck[m] = str(path)
        backend = ReTurn(r['matrix'],METHODS,ck)
    elif stage=='fit':
        method = r['method']
        backend = fitting_backend(r['matrix'],method)
        weights = directory(out/'checkpoints','# C3 weights\n\nValidation-selected Qwen3.5 drafter checkpoint.')
        path = weights/(method+'.pt')
        history = result/(method+'-fit.json')
        train(backend,method,rows,r['fit'],path,history)
        return dict(checkpoint=str(path),sha256=digest(path),history=str(history),
                    actual_requests=len(rows))
    else:
        backend = ReTurn(r['matrix'],METHODS,verified_checkpoints(r))
    smoke = stage in ('pilot','verify')
    testing = r['checks'] if stage=='pilot' else rows
    check_file_hashes(testing)
    eq = Counter()
    dropped,corrected,rejected = Counter(),Counter(),Counter()
    with (result/'measurements.jsonl').open('x') as f:
        for i,q in enumerate(testing):
            req = request_at(q,r['budget']['max_new_tokens'])
            bench = q['benchmark']
            if i==0:
                warm = dict(req,generation=dict(req['generation'],max_new_tokens=4))
                for method in METHODS:
                    backend.run_variant(method,warm,bench)
            reference = backend.generate('ar',req,bench) if smoke else None
            start = (i+r.get('offset',0))%len(METHODS)
            for order,m in enumerate(METHODS[start:]+METHODS[:start]):
                got = backend.run_variant(m,req,bench)
                if not all(math.isfinite(t) and t>0 for t in got['timings'].values()):
                    raise ValueError(f'Invalid timings: {m}, {q}')
                f.write(json.dumps(dict(q,method=m+'_return',order=order,source_run=out.name,
                                        gpu_indices=r['gpu_indices'],**got))+'\n')
                f.flush()
                if smoke and (got['tokens'] != reference['tokens'] or got['stop_reason'] != reference['stop_reason']):
                    raise ValueError(f'AR token/stop mismatch: {m}, {q}')
                eq[m] += int(smoke)
                dropped[m] += got['dropped_prompt_rows']
                corrected[m] += got['corrected_generated_rows']
                rejected[m] += got['rejected_cycles']
            state(out,stage=stage,completed=i+1,total=len(testing))
    if smoke and not all(dropped[m] and corrected[m] and rejected[m] for m in METHODS):
        raise ValueError('Smoke must exercise crop, generated-row correction and rejection in every method')
    return dict(actual_requests=len(testing),measurements=len(testing)*len(METHODS),smoke_equal=dict(eq),
                dropped_prompt_rows=dict(dropped),corrected_generated_rows=dict(corrected),
                rejected_cycles=dict(rejected),raw_results='results/measurements.jsonl')


def dispatch(out,r,specs):
    pending, active, finished = deque(specs), {}, []
    while pending or active:
        for pair,path in list(active.items()):
            if baseline.worker_state(path):
                finished.append(path)
                del active[pair]
        if pending:
            gpus = baseline.gpu_table()
            busy = baseline.active_project_gpus(gpus)
            groups = [(i,) for pair in PAIRS for i in pair] if specs[0]['stage'] == 'fit' else PAIRS
            for pair in groups:
                if pending and pair not in active and all(i not in busy and gpus[i]['memory']<500 for i in pair):
                    spec = next((job for job in pending if tuple(job.get('preferred_pair', ())) == pair), pending[0])
                    pending.remove(spec)
                    active[pair] = child(out,r,pair=pair,table=gpus,**spec)
        state(out,stage=specs[0]['stage'],pending=len(pending),active={str(p):str(v) for p,v in active.items()},
              completed=[str(v) for v in finished])
        if pending or active:
            time.sleep(20)
    return finished


def merge(out,r,scope,shards):
    base = Path(r['baseline'])
    all_tables = {}
    for bench,ref in scope['frozen'].items():
        qs = read(ref['path'])
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Frozen request index changed during run')
        base_dir = base/'results'/bench
        original = [json.loads(l) for l in (base_dir/'measurements.jsonl').open()]
        native = ['ar',*METHODS]
        if baseline.summarize_records(qs,original,native) != read(base_dir/'main-table.json')['metrics']:
            raise ValueError(f'Original raw rows no longer match table: {bench}')
        extra = []
        native_pairs = {(row['task_id'], row['turn']): row['measurement_lane']['gpu_indices']
                        for row in original if row['method'] == 'ar'}
        for p in shards:
            meta = read(p/'run.json')
            if meta['rows'][0]['benchmark'] != bench:
                continue
            if meta['rows'] != qs[meta['offset']:meta['offset']+len(meta['rows'])]:
                raise ValueError(f'Frozen measurement shard mismatch: {p}')
            extra.extend(json.loads(l) for l in (p/'results/measurements.jsonl').open())
        rows = original+extra
        by = {(q['task_id'],q['turn']):q for q in qs}
        for row in rows:
            q = by[row['task_id'],row['turn']]
            if any(row.get(k)!=v for k,v in q.items()):
                raise ValueError('Measurement belongs to a different frozen request')
        methods = native+[m+'_return' for m in METHODS]
        table = baseline.summarize_records(qs,rows,methods)
        for m in METHODS:
            table[m+'_return']['requests_on_same_physical_pair'] = sum(
                row['gpu_indices'] == native_pairs[row['task_id'],row['turn']] for row in extra if row['method']==m+'_return')
            for metric in ('decode_speedup','e2e_speedup','per_token_decode_speedup'):
                table[m+'_return'][metric+'_vs_native'] = table[m+'_return'][metric]/table[m][metric]
        all_tables[bench]=table
    write(out/'results/main-table.json',dict(run_tag=out.name,run_type='formal',metrics=all_tables,
          baseline=str(base),variant_shards=[str(p) for p in shards]),exclusive=True)
    return dict(actual_requests=1600,new_measurements=4800,reused_measurements=6400,metrics=all_tables,
                raw_results='results/stages.json',table='results/main-table.json')


def coordinate(out,r):
    source = Path(r['baseline'])
    waitlog=Path(r['logs']['wait'])
    while not baseline.worker_state(source):
        with waitlog.open('a') as f:
            f.write(f'{now()} waiting for baseline status {source.name}, interval 30 s, GPU allocation 0\n')
        time.sleep(30)
    verify_sources(r)
    if digest(r['split']) != r['split_sha256']:
        raise ValueError('Changed development / formal split')
    scope = read(r['split'])
    stages = {}

    def run(specs):
        paths = dispatch(out,r,specs)
        stages[specs[0]['stage']] = [str(p) for p in paths]
        write(out/'results/stages.json',stages)
        return paths

    def spec(stage,label,kind,rows,cap,**opts):
        return dict(stage=stage,label=label,kind=kind,rows=rows,
                    budget=dict(max_new_tokens=cap,requests=len(rows),gpu_count=1 if stage=='fit' else 2,retries=0,wall_clock_limit=None),**opts)

    sm = scope['smoke']
    # Smoke-only fitting and verification use tasks held out of calibration and formal evaluation.
    pilot = [dict(sm[0],split='train'),dict(sm[2],split='val')]
    run([spec('pilot','pipeline-smoke','smoke',pilot,48,checks=[sm[3],sm[4]])])
    dev=scope['development']
    extraction=run([spec('extract',f'features-{i:03d}','debug',dev[i:i+20],512) for i in range(0,len(dev),20)])
    features = sorted((row for p in extraction for row in read(p/'results/features.json')),
                      key=lambda q:(q['benchmark'],q['task_id'],q['turn']))
    if [{k:v for k,v in q.items() if k!='features'} for q in features] != sorted(dev,key=lambda q:(q['benchmark'],q['task_id'],q['turn'])):
        raise ValueError('Incomplete calibration records')
    fitted=run([spec('fit','fit-'+m,'debug',features,512,fit=r['fit'],method=m) for m in METHODS])
    ck={}
    for p in fitted:
        s=read(p/'summary.json')
        ck[read(p/'run.json')['method']]=dict(path=s['checkpoint'],sha256=s['sha256'])
    run([spec('verify','learned-checkpoint-smoke','smoke',sm,64,checkpoints=ck)])
    specs=[]
    assignments=read(source/'results/assignments.json')
    for i in range(0,400,40):
        for b,ref in scope['frozen'].items():
            if digest(ref['path'])!=ref['sha256']:
                raise ValueError('Frozen formal request file changed')
            qs=read(ref['path'])[i:i+40]
            specs.append(spec('measure',f'{b}-{i:03d}','formal',qs,r['matrix']['max_new_tokens'],offset=i,
                              checkpoints=ck, preferred_pair=read(Path(assignments[b][str(i)])/'run.json')['gpu_indices']))
    formal=run(specs)
    return merge(out,r,scope,formal)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','coordinate','execute'))
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':
        return prepare(args.baseline.resolve())
    out=args.run_dir.resolve()
    r=read(out/'run.json')
    try:
        if args.action=='coordinate':
            # NFS requires a writable descriptor for an exclusive advisory lock.
            with SCRIPT.open('r+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                details=coordinate(out,r)
        else:
            details=execute(out,r)
    except BaseException as err:
        state(out,stage='failed',error=repr(err))
        write(out/'summary.json',dict(run_type=r['run_type'],run_tag=out.name,check_passed=False,
              state='failed',error=repr(err),finished_at=now(),logs=r['logs']))
        raise
    state(out,stage='completed')
    write(out/'summary.json',dict(run_type=r['run_type'],run_tag=out.name,check_passed=True,
          state='completed',finished_at=now(),logs=r['logs'],**details))
    append_once(ROOT/'outputs/README.md',f'- `{out.name}` {r["run_type"]} finished. '
                f'[Summary]({(out/"summary.json").relative_to(ROOT/"outputs")}).')


if __name__=='__main__':
    main()
