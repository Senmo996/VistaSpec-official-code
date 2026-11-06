#!/usr/bin/env python3
"""Finite paired GPU check of MiniWoB visible rationale and strict final actions."""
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
from sdbench.miniwob_agent import TASKS, INSTRUCTION, PROMPT_VERSION, observation_message, parse_action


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
                item['action'] = parse_action(response['output_text'], 160, 210)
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
        if len(comparisons)!=4 or not all(x['matched'] for x in comparisons):
            raise ValueError('AR/HiViS paired outputs differ')
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    compact = {m:[r['result'] for r in rows] for m,rows in results.items()}
    lengths = [r['output_tokens'] for r in compact.get('ar',[])]
    write(out/'summary.json',dict(run_tag=out.name,run_type='smoke',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,
        results=compact,reused_inference=run.get('reuse_inference'),new_model_calls=0 if run.get('reuse_inference') else 8,
        output_comparisons=len(comparisons),matched_comparisons=sum(x['matched'] for x in comparisons),
        output_tokens=dict(mean=statistics.mean(lengths),min=min(lengths),max=max(lengths)) if lengths else None))
    return code


def prepare(pages, reuse=None):
    if not read(pages/'summary.json').get('check_passed'): raise ValueError('Page check not accepted')
    out,run = archive('smoke','miniwob-visible-rationale-' + ('recheck' if reuse else 'paired-check'))
    directory(out/'results','# GPU protocol checks\n\nAR/HiViS raw output/cycles and exact paired comparisons on4independent development screenshots. Explicit explanation and final-action checks only; no benchmark performance claims.')
    directory(out/'workers','# Worker configurations\n\nFP32 cached AR and HiViS with unchanged target and draft weights. Distinct pairs used for concurrent correctness checks; timing is not compared.')
    source=read(AUDIT/'run.json');pairs=read(SCREEN/'run.json')['gpu_pairs']
    for m in ('ar','hivis'):
        config=deepcopy(source['workers']['custom_ar' if m=='ar' else m]);config['cross_turn_cache']=True
        write(out/'workers'/(m+'.json'),config,exclusive=True)
    requests=[];inputs={}
    for task in TASKS:
        meta=pages/'results'/(task+'-9901.json');image=pages/'results'/(task+'-9901.png')
        info=read(meta)
        if digest(image)!=info['screenshot_sha256']:raise ValueError('Validated screenshot changed')
        requests.append(dict(request_id=task+'/rationale-check',benchmark='miniwob-protocol',task_id=task+'-dev9901',turn_id=0,
            messages=[dict(role='system',content=INSTRUCTION),observation_message(info['public_goal'],image,160,210)],
            generation=dict(max_new_tokens=512,temperature=0.0,repetition_penalty=1.0)))
        inputs.update({str(p):digest(p) for p in (meta,image)})
    write(out/'requests.json',requests,exclusive=True)
    if reuse:
        previous = read(reuse/'run.json')
        if previous['source_hashes']['sdbench/miniwob_agent.py'] != digest(ROOT/'sdbench/miniwob_agent.py'):
            raise ValueError('Source responses used another prompt/protocol')
        if read(reuse/'requests.json') != requests:raise ValueError('Source request differs')
        inputs.update({str(p):digest(p) for p in [reuse/'run.json',reuse/'summary.json',reuse/'results/ar.jsonl',reuse/'results/hivis.jsonl']})
    inputs.update({str(p):digest(p) for p in [out/'requests.json',*(out/'workers').glob('*.json')]})
    shutil.copyfile(__file__,out/'check-source.py');shutil.copyfile(ROOT/'sdbench/miniwob_agent.py',out/'agent-source.py')
    run.update(purpose='Validate visible observation, prior-action progress and decision rationale before a separate8task MiniWoB replay; retain strict explanation/final-action parsing and compare AR/HiViS tokens.',
        page_check=str(pages),prompt_version=PROMPT_VERSION,gpu_pairs=dict(ar=pairs[0],hivis=pairs[1]),reuse_inference=str(reuse) if reuse else None,
        models=source['models'],budget=dict(development_screenshots=4,model_responses=8,new_model_calls=0 if reuse else 8,gpu_count=0 if reuse else 4,max_new_tokens=512,request_timeout=600,wall_clock_limit=None),
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'sdbench/miniwob_agent.py',ROOT/'sdbench/multimodal_stage2.py']},input_hashes=inputs,
        acceptance='8EOS responses with nonempty Observation/Progress/Decision and valid action;4exact AR/HiViS token/stopping/input comparisons; no minimum output length.',
        limitations='Fixed development screenshots, not closed-loop success or a speed benchmark; subsequent live pilot separately checks state changes and caches.')
    seal(out,run,[sys.executable,'-B','-u',__file__,'execute','--run-dir',out]);launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute'])
    p.add_argument('--run-dir',type=Path);p.add_argument('--page-check',type=Path);p.add_argument('--reuse-inference',type=Path);a=p.parse_args()
    raise SystemExit(prepare(a.page_check.resolve(),a.reuse_inference.resolve() if a.reuse_inference else None) if a.action=='prepare' else execute(a.run_dir))
