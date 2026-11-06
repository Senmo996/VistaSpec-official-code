#!/usr/bin/env python3
"""Finite paired GPU check of Maze visible rationale and strict final actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.run_stage2_history import AUDIT, SCREEN
from sdbench.client import StreamWorkerClient
from sdbench.compare import compare_outputs
from sdbench.contracts import validate_response
from sdbench.maze_agent import INSTRUCTION, PROMPT_VERSION, observation_message, parse_action


def read(path):
    return json.loads(Path(path).read_text())


def visible_sections(text):
    explanation = text.split('<|FINAL|>', 1)[0]
    match = re.fullmatch(r'\s*Explanation:\s*(.*?)\s*Observation:\s*(.+?)\s*Progress:\s*(.+?)\s*Decision:\s*(.+?)\s*', explanation, re.S)
    if not match or any(not part.strip() for part in match.groups()[1:]):
        raise ValueError('Missing nonempty Observation/Progress/Decision sections')
    return dict(zip(('preamble', 'observation', 'progress', 'decision'), [x.strip() for x in match.groups()]))


def execute(out):
    run = read(out/'run.json'); results = {}; code = 1; error = None; comparisons = []
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT/path) != sha: raise ValueError('Frozen protocol source changed')
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha: raise ValueError('Frozen development input changed')
        requests = read(out/'requests.json')
        def inspect_record(record, q, method):
            response = record['response']
            validate_response(response, request=q, cycles=record['cycles'])
            item = dict(request_id=q['request_id'], method=method, output=response['output_text'],
                output_tokens=len(response['output_token_ids']), stop_reason=response['stop_reason'])
            try:
                item['action'] = parse_action(response['output_text'])
                item['explanation'] = visible_sections(response['output_text'])
                item['passed'] = response['stop_reason'] == 'eos'
            except ValueError as exc:
                item.update(passed=False, error=str(exc))
            print(json.dumps(item), flush=True)
            return dict(record=record, result=item)
        def method_check(method):
            pair = run['gpu_pairs'][method]; collected = []
            if run.get('reuse_inference'):
                records = [json.loads(l) for l in (Path(run['reuse_inference'])/'results'/(method+'.jsonl')).open()]
                if len(records) != len(requests): raise ValueError('Source inference incomplete')
                return [inspect_record(record,q,method) for record,q in zip(records,requests)]
            with StreamWorkerClient(python='envs/qwen-msd/bin/python', config=out/'workers'/(method+'.json'),
                gpu_uuid=pair[0], gpu_uuids=pair, cwd=ROOT, request_timeout=600, shutdown_timeout=60,
                log_path=run['logs']['launcher']+'.'+method+'.worker.log', output_path=out/'results'/(method+'.jsonl')) as worker:
                for q in requests:
                    collected.append(inspect_record(worker.send(q),q,method))
            return collected
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {m: pool.submit(method_check,m) for m in ('ar','hivis')}
            for method, future in futures.items(): results[method] = future.result()
        for ref, cand in zip(results['ar'], results['hivis']):
            a, b = ref['record']['response'], cand['record']['response']
            check = compare_outputs(a,b,reference_metadata=a['metadata']['comparison'],candidate_metadata=b['metadata']['comparison'])
            comparisons.append(check)
        write(out/'results/comparisons.json', comparisons, exclusive=True)
        if not all(r['result']['passed'] for values in results.values() for r in values):
            raise ValueError('Some development responses lack visible rationale or a valid final action')
        if len(comparisons)!=2 or not all(x['matched'] for x in comparisons):
            raise ValueError('AR/HiViS paired outputs differ')
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    compact = {m:[r['result'] for r in rows] for m,rows in results.items()}
    lengths = [r['output_tokens'] for r in compact.get('ar',[])]
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,
        results=compact,reused_inference=run.get('reuse_inference'),new_model_calls=0 if run.get('reuse_inference') else 4,
        output_comparisons=len(comparisons),matched_comparisons=sum(x['matched'] for x in comparisons),
        output_tokens=dict(mean=statistics.mean(lengths),min=min(lengths),max=max(lengths)) if lengths else None))
    return code


def prepare(environment):
    from scripts.multimodal_transfer.run_maze_pilot import accepted
    accepted(environment)
    out,run=archive('smoke','maze-visible-rationale-paired-check')
    directory(out/'results','# Protocol checks\n\nTwo independent development maze images, AR/HiViS raw outputs and exact paired comparisons.')
    directory(out/'workers','# Worker configs\n\nUnchanged FP32 target and draft, cross-turn cache enabled.')
    source=read(AUDIT/'run.json');pairs=read(SCREEN/'run.json')['gpu_pairs']
    for m in ('ar','hivis'):
        c=deepcopy(source['workers']['custom_ar' if m=='ar' else m]);c['cross_turn_cache']=True
        write(out/'workers'/(m+'.json'),c,exclusive=True)
    env=read(environment/'summary.json');requests=[];inputs={}
    for s in env['samples']:
        if s['role']!='development':continue
        image=environment/'results'/(s['task_id']+'.png')
        requests.append(dict(request_id=s['task_id']+'/protocol-check',benchmark='maze-protocol',task_id=s['task_id'],turn_id=0,
            messages=[dict(role='system',content=INSTRUCTION),observation_message(image)],
            generation=dict(max_new_tokens=512,temperature=0.,repetition_penalty=1.)))
        inputs[str(image)]=digest(image)
    write(out/'requests.json',requests,exclusive=True)
    inputs.update({str(p):digest(p) for p in [out/'requests.json',*(out/'workers').glob('*.json')]})
    shutil.copyfile(__file__,out/'check-source.py');shutil.copyfile(ROOT/'sdbench/maze_agent.py',out/'agent-source.py')
    run.update(purpose='Verify visible maze rationale, strict discrete direction/stop parsing, EOS, and exact AR/HiViS outputs on2development episodes before8live pilot tasks.',
        environment_check=str(environment),prompt_version=PROMPT_VERSION,gpu_pairs=dict(ar=pairs[0],hivis=pairs[1]),models=source['models'],
        budget=dict(development_screenshots=2,model_responses=4,gpu_count=4,max_new_tokens=512,request_timeout=600,wall_clock_limit=None),
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'sdbench/maze_agent.py',ROOT/'sdbench/multimodal_stage2.py']},input_hashes=inputs,
        acceptance='4EOS responses with Observation/Progress/Decision and valid final action;2exact output comparisons.',
        limitations='Protocol smoke only; no task success or benchmark performance claim.')
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute'])
    p.add_argument('--run-dir',type=Path);p.add_argument('--environment-check',type=Path);a=p.parse_args()
    raise SystemExit(prepare(a.environment_check.resolve()) if a.action=='prepare' else execute(a.run_dir))

