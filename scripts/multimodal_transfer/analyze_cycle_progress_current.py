#!/usr/bin/env python3
"""Completed BALROG failure100 + ScienceQA100 + AI2D100 normalized HiViS cycle curves."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import append_once,directory,digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal
from scripts.multimodal_transfer.analyze_cycle_progress import load,binned,describe,read,FIELDS,SEED,REPLICATES

BASE=ROOT/'outputs/experiments/formal/multimodal-agent-transfer'
MERGED=BASE/'20261103-110646-balrog-cached-failure100-extension-f4335c'
OLD=BASE/'20261102-211634-balrog-hivis-cached-history-100-03b8b9'
EXTRA=BASE/'20261103-111603-balrog-hivis-cached-history-28-e3b19f'
SCIENCEQA=BASE/'20261028-172637-scienceqa-hivis-balanced-static-100-f9d047'
AI2D=BASE/'20261103-140018-ai2d-hivis-balanced-static-100-e75df6'
SOURCES=[MERGED,OLD,EXTRA,SCIENCEQA,AI2D]
RAW_PATTERNS={OLD:'group?-hivis-attempt0.jsonl',EXTRA:'group?-hivis-attempt0.jsonl',
              SCIENCEQA:'group?-hivis.jsonl',AI2D:'group?-hivis-attempt0.jsonl'}


def identity_path(source):
    data_run=Path(read(source/'run.json')['data_source'])
    return Path(read(data_run/'summary.json')['data_dir'])/'test-identity.json'


def checked(source):
    run,summary=read(source/'run.json'),read(source/'summary.json')
    if summary['run_type']!='formal' or summary.get('exit_code')!=0 or not summary.get('check_passed'):
        raise ValueError('Source is not accepted formal evidence: '+str(source))
    if 'exit_code=0\n' not in Path(run['logs']['status']).read_text():
        raise ValueError('Missing successful exit status')


def plot(out,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10.5,
        'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    styles=[('balrog100','#247BA0','o','BALROG (100 failed trajectories)'),
            ('scienceqa100','#D17A32','s','ScienceQA (100 questions)'),
            ('ai2d100','#32966F','D','AI2D (100 questions)')]
    for cohort,color,marker,label in styles:
        rows=results[cohort]['omit_each_reply_terminal']['bins']
        x=[r['start_percent']+5 for r in rows]
        ax.fill_between(x,[r['ci95_low'] for r in rows],[r['ci95_high'] for r in rows],
            color=color,alpha=.12,linewidth=0,zorder=1)
        ax.plot(x,[r['acceptance_percent'] for r in rows],color=color,linewidth=2.1,
            marker=marker,markersize=4.5,markeredgecolor='white',markeredgewidth=.55,label=label,zorder=3)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#8D98A4')
    ax.grid(axis='y',color='#CBD2D9',linewidth=.65,alpha=.65);ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=3.5,color='#8D98A4')
    ax.set_xlim(0,100);ax.set_ylim(45,100)
    ax.set_xticks([0,20,40,60,80,100]);ax.set_yticks([50,60,70,80,90,100])
    ax.set_xlabel('Speculative-cycle progress within a task (%)',labelpad=8)
    ax.set_ylabel('Committed draft acceptance (%)',labelpad=8)
    ax.text(.5,-.29,'Excluding each reply’s final cycle',transform=ax.transAxes,ha='center',fontsize=10.5)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=1,frameon=False,
        fontsize=9.5,bbox_to_anchor=(.53,1.01),labelspacing=.45,handlelength=2.3)
    fig.subplots_adjust(left=.105,right=.985,top=.77,bottom=.22)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/'figures'/('cycle-progress.'+ext),dpi=260,bbox_inches='tight')
    plt.close(fig)


def execute(out):
    import numpy as np
    run=read(out/'run.json');code,error,results=1,None,{}
    try:
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen analysis input changed: '+path)
        for source in SOURCES:checked(source)
        cohorts=read(MERGED/'results/cohorts.json')['task_ids']
        old_ids=set(cohorts['original_gemma_selected_72'])
        extra_ids=set(cohorts['additional_candidate_failures_28'])
        if len(old_ids)!=72 or len(extra_ids)!=28 or old_ids&extra_ids:raise ValueError('Failure cohort identities differ')
        balrog=load('balrog',OLD,selected_tasks=old_ids,expected_tasks=72,expected_responses=4608)
        balrog.update(load('balrog',EXTRA,selected_tasks=extra_ids,expected_tasks=28,expected_responses=1792))
        tasks={'balrog100':balrog,'scienceqa100':load('scienceqa',SCIENCEQA),
               'ai2d100':load('ai2d',AI2D,pattern=RAW_PATTERNS[AI2D],expected_responses=100)}
        metadata={}
        for source in [OLD,EXTRA]:
            manifest=read(read(source/'run.json')['manifest'])
            metadata.update({t['task_id']:t for t in manifest['tasks'] if t['task_id'] in balrog})
        for task in balrog:
            if metadata[task]['source_success'] or len(balrog[task])!=64:
                raise ValueError('Expected100 naturally failed64-turn tasks')
        # Audit selected raw cycles against the already merged per-response measurements.
        raw_lookup={(t,turn):arr.sum(axis=0) for t,replies in balrog.items() for turn,arr in replies}
        compared=0
        for line in (MERGED/'results/measurements.jsonl').open():
            row=json.loads(line)
            if row['method']!='hivis':continue
            counts=raw_lookup[row['task_id'],row['turn']]
            expected=[row['accepted_committed'],row['proposed_path_token_count'],row['accepted_verified'],row['verification_cycle_count']]
            if list(counts[:4])!=expected:raise ValueError('Raw trace and merged measurement differ')
            compared+=1
        if compared!=6400:raise ValueError('Incomplete merged/raw comparison')
        image_ids={}
        for name,source in [('scienceqa100',SCIENCEQA),('ai2d100',AI2D)]:
            image_ids[name]={(r['task_id'] if 'task_id' in r else 'scienceqa-'+r['official_id']):r['image_sha256']
                             for r in read(identity_path(source))}
        tables,task_totals=[],{}
        for name,selected in tasks.items():
            ids=sorted(selected)
            if name=='balrog100':
                strata=[('original72' if t in old_ids else 'additional28')+'/'+metadata[t]['game'] for t in ids]
                clusters=ids
            else:
                strata=[name]*len(ids);clusters=[image_ids[name][t] for t in ids]
            results[name]={}
            for mode,drop in [('all_cycles',False),('omit_each_reply_terminal',True)]:
                arrays=np.stack([binned(selected[t],drop) for t in ids])
                result=describe(arrays,strata,clusters=clusters)
                if not all(np.isfinite(r['ci95_low']) and np.isfinite(r['ci95_high']) for r in result['bins']):
                    raise ValueError('Undefined confidence interval')
                results[name][mode]=result
                task_totals[name+'/'+mode]=dict(task_ids=ids,clusters=clusters,strata=strata,fields=FIELDS,counts=arrays.tolist())
                tables.extend(dict(cohort=name,mode=mode,**b) for b in result['bins'])
        # Keep original72/additional28 sensitivity without adding extra plot lines.
        for label,chosen in [('original72',old_ids),('additional28',extra_ids)]:
            ids=sorted(chosen)
            results[label]=describe(np.stack([binned(balrog[t],True) for t in ids]),[metadata[t]['game'] for t in ids])
        cycles={name:results[name]['all_cycles']['total_cycles'] for name in tasks}
        if cycles!={'balrog100':75309,'scienceqa100':1963,'ai2d100':2014}:raise ValueError('Cycle totals differ from completed measurements')
        write(out/'results/trends.json',results,exclusive=True)
        write(out/'results/task-counts.json',task_totals,exclusive=True)
        with (out/'results/bins.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(tables[0]));writer.writeheader();writer.writerows(tables)
        plot(out,results);code=0
    except Exception as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        exit_code=code,check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,
        completed_tasks=300 if code==0 else None,source_responses=6600 if code==0 else None,
        new_model_calls=0,metrics=results,raw_results=str(out/'results/trends.json'),statistics=run['statistics']))
    return code


def prepare():
    out,run=archive('formal','pilot2-cycle-progress-three-benchmarks','profile')
    directory(out/'results','# Three-benchmark cycle statistics\n\nNo subdirectories. trends.json and bins.csv contain both all-cycle audits and displayed terminal-cycle-excluded results. task-counts.json preserves per-task additive counts, image clusters and source/game strata. BALROG uses100 failed64-turn trajectories; ScienceQA and AI2D use all100 fixed questions. original72/additional28 sensitivity is retained in JSON.')
    directory(out/'figures','# Updated cycle-progress figure\n\n[PNG](cycle-progress.png), [PDF](cycle-progress.pdf), [SVG](cycle-progress.svg) render one panel only, for HiViS on BALROG100 failed trajectories, ScienceQA100 andAI2D100. Every reply final speculative cycle is removed in all datasets, then task progress is renormalized. Shading is5000-resample95% percentile intervals: BALROG whole-task sampling stratified by game and original72/additional28 selection, ScienceQA/AI2D by shared image clusters. Actual decile coverage is reported in ../results/bins.csv. Relative progress does not match absolute history length or cycle count. No subdirectories; future exports belong here.')
    paths=[Path(__file__).resolve(),ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',
        MERGED/'results/cohorts.json',MERGED/'results/measurements.jsonl',identity_path(SCIENCEQA),identity_path(AI2D)]
    for source in SOURCES:paths.extend([source/'run.json',source/'summary.json'])
    for source,pattern in RAW_PATTERNS.items():paths.extend(sorted((source/'results').glob(pattern)))
    for source in (OLD,EXTRA):paths.append(Path(read(source/'run.json')['manifest']))
    shutil.copyfile(__file__,out/'analysis-source.py')
    shutil.copyfile(ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',out/'cycle-progress-helper-source.py')
    run.update(purpose='Update the single-panel cycle-progress figure with completed BALROG failure100, ScienceQA100 andAI2D100 using HiViS raw speculative cycles.',
        analysis_only=True,source_runs=[str(p) for p in SOURCES],input_hashes={str(p):digest(p) for p in paths},
        budget=dict(gpu_count=0,new_model_calls=0,tasks=300,source_responses=6600,bootstrap_replicates=REPLICATES),
        statistics=dict(method='hivis',displayed_condition='Remove every reply final verification cycle symmetrically, concatenate remaining task cycles, then normalize midpoint(i+0.5)/N into10deciles.',
            acceptance='Cumulative committed draft tokens / cumulative proposed tokens on selected paths; root excluded. No smoothing or per-cycle ratio averaging.',
            confidence='5000 whole-cluster bootstrap draws, seed20261103; BALROG task clusters stratified by game and selection source; static questions clustered by shared image SHA256.',
            seed=SEED,retained_audit='All-cycle tables plus original72/additional28 sensitivity; no extra panel.'),
        acceptance='All source formal runs completed with exit0; unique complete100-task cohorts; each raw reply reconstructed and counted,6400BALROG raw responses match merged measurements; exported one-panel PNG/PDF/SVG and CSV/JSON.',
        limitations=['BALROG100 is an outcome-conditioned failure cohort with two selection strata; static test sets retain every outcome.',
            'Normalized progress does not equate absolute context length, images or generated token counts across tasks.',
            'Terminal-cycle exclusion is the explicitly requested display condition; unfiltered counts remain in the audit tables.',
            'Confidence bands describe sampling uncertainty, not variation across repeated inference runs.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    append_once(out/'README.md','[Figures](figures/README.md) contain the new single-panel figure; [results](results/README.md) contain all plotted values, bootstrap inputs and sensitivity checks. Source calculations are preserved as analysis-source.py and cycle-progress-helper-source.py.')
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True);return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path)
    a=p.parse_args();raise SystemExit(prepare() if a.action=='prepare' else execute(a.run_dir))
