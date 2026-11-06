#!/usr/bin/env python3
"""Finite native-model/cold-cache and image-resolution diagnosis on frozen inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import directory,digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch
from sdbench.client import StreamWorkerClient
from sdbench.miniwob_agent import TASKS,parse_action


def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def execute(out):
    run=read(out/'run.json');code=1;error=None;results=[]
    try:
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen input changed: '+path)
        def group(index):
            pair=run['gpu_pairs'][index];rows=[]
            with StreamWorkerClient(python='envs/qwen-msd/bin/python',config=out/'workers'/f'group{index}.json',
                gpu_uuid=pair[0],gpu_uuids=pair,cwd=ROOT,request_timeout=600,shutdown_timeout=60,
                log_path=run['logs']['launcher']+f'.group{index}.worker.log',output_path=out/'results'/f'group{index}.jsonl') as worker:
                for item in read(out/f'group{index}-requests.json'):
                    r=worker.send(item['request'])['response']
                    try:action=parse_action(r['output_text'],160,210)
                    except ValueError as exc:action=dict(parse_error=str(exc))
                    result=dict(task=item['task'],turn=item['turn'],condition=item['condition'],
                        output=r['output_text'],action=action,output_tokens=len(r['output_token_ids']),stop_reason=r['stop_reason'],
                        matches_original_tokens=r['output_token_ids']==item['original_tokens'],original_action=item['original_action'],
                        input=r['metadata']['input'],processor=r['metadata']['comparison']['processor'])
                    rows.append(result);print(json.dumps(result),flush=True)
            return rows
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(group,i) for i in range(4)]
            for future in futures:results.extend(future.result())
        if len(results)!=12:raise ValueError('Incomplete native/resolution matrix')
        if any(r['stop_reason']!='eos' or 'parse_error' in r['action'] for r in results):raise ValueError('Native generation did not complete strict protocol')
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='debug',state='completed' if code==0 else 'failed',exit_code=code,
        check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,results=results,
        baseline_comparisons=sum(r['condition']=='native-cold-original-resolution' for r in results),
        baseline_exact_matches=sum(r['condition']=='native-cold-original-resolution' and r['matches_original_tokens'] for r in results)))
    return code


def prepare(source):
    out,run=archive('debug','miniwob-native-resolution-check','eval')
    directory(out/'results','# Native model diagnosis\n\nRaw outputs and cycles from unmodified Transformers target forward, fresh per-request caches, original versus enlarged processor resolution. Diagnostic only; no performance comparison. No subdirectories.')
    directory(out/'workers','# Fixed workers\n\nFour independent two-GPU FP32 native target workers. First two use original image preprocessing; remaining two change only min_pixels for first-turn image-resolution sensitivity.')
    previous=read(source/'run.json');config=read(source/'workers/ar.json')
    config.update(backend='qwen-msd-native',cross_turn_cache=False,max_context_tokens=16384)
    inputs={}
    for index in range(4):
        high=index>=2;c=deepcopy(config)
        if high:c['min_pixels']=134400
        write(out/'workers'/f'group{index}.json',c,exclusive=True)
        tasks=TASKS[(index%2)*2:(index%2)*2+2];requests=[]
        for task in tasks:
            episode=source/'episodes'/('miniwob-'+task+'-s4242')
            events=lines(episode/'events.jsonl');qs=lines(episode/'requests.jsonl')
            worker_index=TASKS.index(task)
            ms={r['turn']:r for r in lines(source/'results'/f'group{worker_index}-measurements.jsonl')}
            for turn in ([0] if high else [0,5]):
                q=deepcopy(qs[turn]);q['generation']['max_new_tokens']=512
                requests.append(dict(task=task,turn=turn,condition='native-cold-enlarged-resolution' if high else 'native-cold-original-resolution',
                    request=q,original_tokens=ms[turn]['output_token_ids'],original_action=events[turn]['action']))
                for m in q['messages']:
                    for b in m['content'] if isinstance(m['content'],list) else []:
                        if b['type']=='image':inputs[b['path']]=digest(b['path'])
        write(out/f'group{index}-requests.json',requests,exclusive=True)
    inputs.update({str(p):digest(p) for p in [*out.glob('*-requests.json'),*(out/'workers').glob('*.json')]})
    run.update(purpose='Check whether repeated MiniWoB actions persist with native Transformers Qwen target and freshly rebuilt full-history KV; separately probe processor resolution on identical initial prompts/images.',
        source_run=str(source),gpu_pairs=previous['gpu_pairs'],input_hashes=inputs,
        source_hashes={str(p):digest(p) for p in [Path(__file__),ROOT/'sdbench/miniwob_agent.py',ROOT/'sdbench/backends/msd.py',ROOT/'sdbench/backends/qwen.py']},
        budget=dict(gpus=8,parallel_pairs=4,responses=12,max_new_tokens=512,request_timeout=600,automatic_retries=0,wall_clock_limit=None),
        design='8 native/cold responses: first and sixth turn of each family.4 additional native first-turn responses change only processor min_pixels from3136 to134400; raw160x210 image and stated coordinates unchanged. No screenshots or DOM are added to prompts.',
        acceptance='12 EOS responses and preserved raw records; report exact token equality for8original-resolution references and observed action changes for4resolution probes, regardless of task correctness.',
        limitations='Diagnostic frozen examples, not independently selected test performance. Native unmodified target forward uses existing greedy loop, not Transformers generate().512 diagnostic reply allowance differs from original8192; compare completed EOS outputs only. Resolution intervention is not a production configuration change.')
    shutil.copyfile(__file__,out/'diagnostic-source.py')
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute'])
    p.add_argument('--source-run',type=Path);p.add_argument('--run-dir',type=Path);a=p.parse_args()
    raise SystemExit(prepare(a.source_run.resolve()) if a.action=='prepare' else execute(a.run_dir))
