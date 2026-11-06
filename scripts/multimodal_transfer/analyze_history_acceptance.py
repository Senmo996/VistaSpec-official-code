#!/usr/bin/env python3
"""Exploratory read-only explanation of the pilot-2 history acceptance gap."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal
from scripts.multimodal_transfer.summarize_pilot2 import HISTORY, jsonl, read

CONDITIONS = ('full_history', 'no_history')


def prepare():
    out, run = archive('debug', 'pilot2-history-acceptance-gap', 'profile')
    files = [HISTORY/'run.json', HISTORY/'summary.json', HISTORY/'completion-verification.json']
    files += sorted((HISTORY/'results').glob('group*-measurements.jsonl'))
    code = [Path(__file__).resolve(), ROOT/'scripts/multimodal_transfer/summarize_pilot2.py']
    shutil.copyfile(__file__,out/'analysis-source.py')
    run.update(purpose='Explain the observed full/no-history accepted-length gap using paired turns, task weighting, and prior-output repetition.',
        analysis_only=True, source_run=str(HISTORY), source_run_type='formal',
        source_hashes={str(p):digest(p) for p in files},code_hashes={str(p):digest(p) for p in code},
        scope='All 100 tasks and 4734 paired turns; HiViS, with HiViS+ViSkip count equivalence checked. No source outcome filtering.',
        analysis_plan='Decompose accepted length into selected-path length times committed-path acceptance; compare identical first turns, exploratory turn bins, source outcome, task weighting and repetition against the immediately preceding full-history source reply.',
        budget={'gpu_count':0,'new_model_calls':0,'cpu_threads':2,'wall_clock_limit':None},
        limitations=['Exploratory diagnostics, not an additional formal experiment or controlled causal mediation analysis.',
                     'Turn bins change task composition; paired condition contrasts are retained within each bin.',
                     'Cross-turn identical replies differ from infinite within-reply generation; every measured response ended at EOS.',
                     'Token overlap is a descriptive text-similarity measure and does not establish reasoning quality.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',Path(__file__).resolve(),'execute','--run-dir',out])
    print(out,flush=True)


def agg(rows):
    accepted=sum(r['accepted_committed'] for r in rows)
    cycles=sum(r['verification_cycle_count'] for r in rows)
    proposed=sum(r['proposed_path_token_count'] for r in rows)
    return dict(tasks=len({r['task_id'] for r in rows}),responses=len(rows),accepted_tokens=accepted,
        verification_cycles=cycles,selected_path_tokens=proposed,mean_accepted_length=accepted/cycles,
        mean_selected_path_length=proposed/cycles,path_acceptance_rate=accepted/proposed,
        mean_output_tokens=statistics.mean(r['output_tokens'] for r in rows))


def execute(out):
    run=read(out/'run.json');code,error,result=1,None,{}
    try:
        for p,sha in {**run['source_hashes'],**run['code_hashes']}.items(): assert digest(p)==sha,p
        summary=read(HISTORY/'summary.json')
        assert summary['check_passed'] and summary['exit_code']==0
        rows=[r for p in sorted((HISTORY/'results').glob('group*-measurements.jsonl')) for r in jsonl(p)]
        cells={(r['task_id'],r['turn'],r['condition'],r['method']):r for r in rows}
        assert len(cells)==len(rows)==28404
        chosen=[r for r in rows if r['method']=='hivis']
        for r in chosen:
            other=cells[r['task_id'],r['turn'],r['condition'],'hivis_vskip']
            assert all(r[k]==other[k] for k in ['accepted_committed','verification_cycle_count','proposed_path_token_count','output_token_ids'])
        paired=[]
        full=sorted([r for r in chosen if r['condition']=='full_history'],key=lambda r:(r['task_id'],r['turn']))
        for a in full:
            b=cells[a['task_id'],a['turn'],'no_history','hivis']
            prior=cells.get((a['task_id'],a['turn']-1,'full_history','hivis'))
            point=dict(task_id=a['task_id'],game=a['game'],turn=a['turn'],source_success=a['source_success'],
                       outputs_equal=a['output_token_ids']==b['output_token_ids'])
            for c,r in [('full_history',a),('no_history',b)]:
                point[c+'_accepted_length']=r['accepted_committed']/r['verification_cycle_count']
                point[c+'_output_tokens']=r['output_tokens']
                point[c+'_input_tokens']=r['input_tokens']
                point[c+'_exact_previous_source_reply']=None
                point[c+'_previous_source_4gram_coverage']=None
                if prior:
                    tokens=r['output_token_ids'];old=prior['output_token_ids']
                    grams={tuple(old[i:i+4]) for i in range(len(old)-3)}
                    point[c+'_exact_previous_source_reply']=tokens==old
                    point[c+'_previous_source_4gram_coverage']=sum(tuple(tokens[i:i+4]) in grams for i in range(len(tokens)-3))/max(1,len(tokens)-3)
            if a['turn']==0:
                assert a['comparison_fingerprint']==b['comparison_fingerprint']
                assert point['outputs_equal']
                assert all(a[k]==b[k] for k in ['accepted_committed','verification_cycle_count','proposed_path_token_count'])
            paired.append(point)
        def group(keys):
            return {c:agg([cells[t,n,c,'hivis'] for t,n in keys]) for c in CONDITIONS}
        allkeys=[(r['task_id'],r['turn']) for r in full]
        aggregate=group(allkeys)
        for c,a in aggregate.items():
            assert math.isclose(a['mean_accepted_length'],summary['metrics'][c]['hivis']['mean_accepted_length'],rel_tol=1e-12)
            assert math.isclose(a['mean_accepted_length'],a['mean_selected_path_length']*a['path_acceptance_rate'],rel_tol=1e-12)
        by_turn={label:group([(t,n) for t,n in allkeys if low<=n<=high]) for label,low,high in
                 [('1',0,0),('2-4',1,3),('5-16',4,15),('17-32',16,31),('33-64',32,63)]}
        by_outcome={str(success):group([(r['task_id'],r['turn']) for r in full if r['source_success']==success]) for success in [True,False]}
        by_game={game:group([(r['task_id'],r['turn']) for r in full if r['game']==game]) for game in sorted({r['game'] for r in full})}
        by_repeat={label:group([(p['task_id'],p['turn']) for p in paired if p['full_history_exact_previous_source_reply'] is flag])
                   for label,flag in [('exact_previous_reply',True),('different_previous_reply',False)]}
        later=[p for p in paired if p['turn']>0]
        assert len(later)==4634
        repetition={c:dict(responses=len(later),exact_previous_source_reply=sum(p[c+'_exact_previous_source_reply'] for p in later),
                          exact_fraction=statistics.mean(p[c+'_exact_previous_source_reply'] for p in later),
                          mean_previous_source_4gram_coverage=statistics.mean(p[c+'_previous_source_4gram_coverage'] for p in later)) for c in CONDITIONS}
        task_rows=[]
        for task in sorted({r['task_id'] for r in full}):
            a=group([(t,n) for t,n in allkeys if t==task])
            task_rows.append(dict(task_id=task,**{c:a[c]['mean_accepted_length'] for c in CONDITIONS}))
        task_weighting=dict(tasks=len(task_rows),equal_task_means={c:statistics.mean(t[c] for t in task_rows) for c in CONDITIONS},
                            full_higher_tasks=sum(t['full_history']>t['no_history'] for t in task_rows))
        result=dict(paired_turns=len(paired),tasks=len(task_rows),first_turn_input_output_count_equal=100,
            all_responses_eos=all(r['stop_reason']=='eos' for r in chosen),aggregate=aggregate,by_turn=by_turn,
            by_source_outcome=by_outcome,by_game=by_game,by_full_history_repetition=by_repeat,
            prior_source_reply_similarity=repetition,task_weighting=task_weighting,limitations=run['limitations'],
            conclusion='Identical first turns match. The history condition increases both selected-path length and path acceptance; a large task-paired gap remains under equal task weights and among source successes. High overlap with previous source replies is consistent with history-conditioned predictability, but exact-repeat and nonrepeat subsets both retain the gap, so this is not a quantified causal attribution to copying. Late-turn full-history acceptance declines despite still exceeding no-history.')
        res=directory(out/'results','# History acceptance diagnostics\n\nNo subdirectories. [diagnosis.json](diagnosis.json) contains pooled decomposition, exploratory strata and interpretation limits. [paired-turns.csv](paired-turns.csv) contains all 4734 paired observations and descriptive similarity to the previous source reply; [tasks.csv](tasks.csv) contains 100 task-level accepted lengths. Original formal inputs remain in the source run.\n')
        write(res/'diagnosis.json',result,exclusive=True)
        for name,data in [('paired-turns',paired),('tasks',task_rows)]:
            with (res/(name+'.csv')).open('x') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        append_once(out/'README.md','[Results](results/README.md): exploratory acceptance decomposition, turn/task comparisons and cross-turn repetition. [Source snapshot](analysis-source.py).')
        code=0
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=str(exc));traceback.print_exc()
    write(out/'summary.json',dict(run_tag=out.name,run_type='debug',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,
        raw_results=str(out/'results/diagnosis.json'),**result))
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','execute']);parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:sys.exit(execute(args.run_dir))
