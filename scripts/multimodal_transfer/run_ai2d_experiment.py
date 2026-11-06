#!/usr/bin/env python3
"""Gate AI2D test100 AR/HiViS inference on independent validation and archive results."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import directory,digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal,launch
from scripts.multimodal_transfer.run_stage2_static import prepare as prepare_static

MODEL=ROOT/'outputs/experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e'
CAPACITY=ROOT/'outputs/experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866'


def read(path):
    return json.loads(Path(path).read_text())


def accepted(path):
    summary,run=read(path/'summary.json'),read(path/'run.json')
    if summary.get('exit_code')!=0 or not summary.get('check_passed') or 'exit_code=0\n' not in Path(run['logs']['status']).read_text():
        raise ValueError('Required stage failed or incomplete: '+str(path))
    return summary


def child(out,name,path):
    run=read(path/'run.json')
    write(out/'results'/(name+'.json'),dict(run_dir=str(path),logs=run['logs'],started_at=now()),exclusive=True)
    write(out/'live.json',dict(at=now(),stage=name,child_run=str(path),progress=str(path/'live.json')))
    print(json.dumps(dict(stage=name,run_dir=str(path),logs=run['logs'])),flush=True)
    subprocess.run(['bash',str(path/'launch.sh')],cwd=ROOT,check=True)
    return accepted(path)


def execute(out):
    run=read(out/'run.json');code,error,result=1,None,{}
    try:
        for path,sha in run['source_hashes'].items():
            if digest(ROOT/path)!=sha:raise ValueError('Workflow source changed: '+path)
        data=Path(run['data_run'])
        accepted(data)
        smoke=prepare_static('smoke',data,MODEL,[data,CAPACITY],methods=('ar','hivis'),benchmark='ai2d',start=False)
        child(out,'gpu-smoke',smoke)
        formal=prepare_static('formal',data,MODEL,[data,CAPACITY],methods=('ar','hivis'),benchmark='ai2d',runner_check=smoke,start=False)
        result=child(out,'formal100',formal)
        if result['completed_by_method']!={'ar':100,'hivis':100} or result['output_comparisons']!=100:
            raise ValueError('AI2D test100 paired matrix incomplete')
        result=dict(formal_run=str(formal),completed_tasks=100,completed_responses=200,
            metrics=result['metrics'],output_comparisons=result['output_comparisons'],worker_restarts=result['worker_restarts'],
            raw_results=result['raw_results'],statistics=result['measurement'])
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,**result))
    write(out/'live.json',dict(at=now(),stage='completed' if code==0 else 'failed',error=error,
        completed_tasks=result.get('completed_tasks'),formal_run=result.get('formal_run')))
    return code


def prepare(data):
    accepted(data)
    out,run=archive('formal','ai2d-hivis-ar-single-turn-100')
    directory(out/'results','# AI2D stage pointers\n\nEach JSON links a separately archived GPU smoke or formal test100 run with its actual logs and exit status. No result promotion from smoke to formal. Final summary references the measured raw traces. No subdirectories.')
    paths=[Path(__file__),ROOT/'scripts/multimodal_transfer/run_stage2_static.py',ROOT/'scripts/multimodal_transfer/prepare_stage2_ai2d.py']
    run.update(purpose='Evaluate a second single-turn multimodal benchmark, AI2D test100, using AR and HiViS under the ScienceQA FP32 visible-reasoning protocol.',
        question='What are HiViS acceptance, accepted length, decoding throughput and paired speedup on scientific diagram QA, as an additional static control for agent transfer?',
        data_run=str(data),model_validation=str(MODEL),methods=['ar','hivis'],seed=1234,
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in paths},
        budget=dict(gpu_indices=[0,1,2,3,4,5],gpu_count=6,parallel_pairs=3,test_questions=100,formal_responses=200,
            independent_validation_questions=8,smoke_responses=16,warmups_per_worker=2,
            dtype='float32',max_context_tokens=65535,max_new_tokens=8192,
            formal_request_timeout=None,wall_clock_limit=None,maximum_worker_restarts=3,retries_per_failed_request=1),
        controls='Same Qwen2.5-VL target and HiViS checkpoint, prompt format, image processor, deterministic decoding and limits as ScienceQA; task-local single-turn calls without cross-task KV reuse. Same physical pair for both methods per question.',
        acceptance='Publisher hash/data audit accepted; independent validation8 x2methods exact-output/format smoke passes; then separate formal test100 x2methods complete with exact paired outputs and zero final worker exits. Retain all wrong/format/length-limit test responses.',
        limitations='100-question fixed subset of the pinned lmms-lab-encoder AI2D test packaging, not the full3088-question benchmark. Sample contains92 unique images; future uncertainty estimates should account for shared images. Three pairs run concurrently while prior BALROG uses the remaining pair; cross-benchmark timing sessions differ.')
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    launch(out,run)
    print(json.dumps(dict(run_dir=str(out),tmux_session=run['tmux_session'],logs=run['logs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute'])
    p.add_argument('--run-dir',type=Path);p.add_argument('--data-run',type=Path)
    a=p.parse_args();raise SystemExit(prepare(a.data_run.resolve()) if a.action=='prepare' else execute(a.run_dir))
