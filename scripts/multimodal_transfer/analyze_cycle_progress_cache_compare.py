#!/usr/bin/env python3
"""Paired full-history cached/uncached acceptance curves on the same72 BALROG tasks."""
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
from scripts.multimodal_transfer.analyze_cycle_progress import read,load,binned,describe,FIELDS,SEED,REPLICATES

BASE=ROOT/'outputs/experiments/formal/multimodal-agent-transfer'
UNCACHED=BASE/'20261029-092511-balrog-hivis-history-100-8be71a'
CACHED=BASE/'20261102-211634-balrog-hivis-cached-history-100-03b8b9'
REFERENCE=BASE/'20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd'


def accepted(path):
    r,s=read(path/'run.json'),read(path/'summary.json')
    if s.get('run_type')!='formal' or s.get('exit_code')!=0 or not s.get('check_passed'):
        raise ValueError('Incomplete/nonformal source')
    if 'exit_code=0\n' not in Path(r['logs']['status']).read_text():raise ValueError('Unsuccessful source status')


def plot(out,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10.5,
        'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig,ax=plt.subplots(figsize=(7.5,4.7))
    styles=[('cached72','#247BA0','o','-','BALROG: cached (same 72)'),
        ('uncached72','#855AB3','x',(0,(4,3)),'BALROG: uncached (same 72)'),
        ('scienceqa100','#D17A32','s','-','ScienceQA (100 questions)'),
        ('ai2d100','#32966F','D','-','AI2D (100 questions)')]
    for key,color,marker,style,label in styles:
        rows=results[key]['omit_each_reply_terminal']['bins'];x=[b['start_percent']+5 for b in rows]
        if key!='uncached72':
            ax.fill_between(x,[b['ci95_low'] for b in rows],[b['ci95_high'] for b in rows],color=color,alpha=.12,linewidth=0,zorder=1)
        # Coincident lines stay distinguishable: dashed purple/x over solid blue/o.
        ax.plot(x,[b['acceptance_percent'] for b in rows],color=color,linestyle=style,
            linewidth=2.6 if key=='cached72' else 1.8,marker=marker,markersize=5 if key=='uncached72' else 4.3,
            label=label,zorder=4 if key=='uncached72' else 3)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#8D98A4')
    ax.grid(axis='y',color='#CBD2D9',linewidth=.65,alpha=.65);ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=3.5,color='#8D98A4')
    ax.set_xlim(0,100);ax.set_ylim(45,100);ax.set_xticks([0,20,40,60,80,100]);ax.set_yticks([50,60,70,80,90,100])
    ax.set_xlabel('Speculative-cycle progress within a task (%)',labelpad=8)
    ax.set_ylabel('Committed draft acceptance (%)',labelpad=8)
    ax.text(.5,-.28,'Excluding each reply’s final cycle',transform=ax.transAxes,ha='center',fontsize=10.5)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=9.2,
        bbox_to_anchor=(.53,.99),labelspacing=.7,columnspacing=1.8,handlelength=2.8)
    fig.subplots_adjust(left=.105,right=.985,top=.80,bottom=.22)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/'figures'/('cycle-progress.'+ext),dpi=260,bbox_inches='tight')
    plt.close(fig)


def execute(out):
    import numpy as np
    run=read(out/'run.json');code,error,results,audit=1,None,{},{}
    try:
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen source changed: '+path)
        for source in (UNCACHED,CACHED,REFERENCE):accepted(source)
        old,new=read(UNCACHED/'run.json'),read(CACHED/'run.json')
        if old['manifest']!=new['manifest'] or old['gpu_pairs']!=new['gpu_pairs']:raise ValueError('Unmatched source design')
        cold_config,hot_config=dict(old['workers']['hivis']),dict(new['workers']['hivis'])
        if hot_config.pop('cross_turn_cache') is not True or hot_config!=cold_config:raise ValueError('Unmatched worker configurations')
        manifest=read(new['manifest']);meta={t['task_id']:t for t in manifest['tasks'] if not t['source_success'] and t['turns']==64}
        ids=sorted(meta)
        if len(ids)!=72:raise ValueError('Expected72 matching64-turn failures')
        measured={}
        for name,source in [('uncached72',UNCACHED),('cached72',CACHED)]:
            cells={}
            for path in sorted((source/'results').glob('group?-measurements.jsonl')):
                for line in path.open():
                    r=json.loads(line)
                    if r['method']=='hivis' and r['condition']=='full_history' and r['task_id'] in meta:
                        key=(r['task_id'],r['turn'])
                        if key in cells:raise ValueError('Duplicated paired measurement')
                        cells[key]=r
            if len(cells)!=4608:raise ValueError('Missing paired measurement')
            measured[name]=cells
        fields=['task_id','turn','lane','comparison_fingerprint','input_tokens','image_count','visual_tokens',
                'output_token_ids','stop_reason','accepted_committed','accepted_verified','verification_cycle_count']
        for key,cold in measured['uncached72'].items():
            hot=measured['cached72'][key]
            if any(cold[f]!=hot[f] for f in fields):raise ValueError('Paired input/output/committed counts differ')
        tasks={name:load('balrog',source,selected_tasks=set(ids),expected_tasks=72,expected_responses=4608)
               for name,source in [('uncached72',UNCACHED),('cached72',CACHED)]}
        differences=[]
        for task in ids:
            for (turn,cold),(other,hot) in zip(tasks['uncached72'][task],tasks['cached72'][task]):
                if turn!=other or cold.shape!=hot.shape:raise ValueError('Paired cycle sequences differ in shape')
                for cycle,field in np.argwhere(cold!=hot):
                    differences.append(dict(task_id=task,turn=turn,cycle=int(cycle),field=FIELDS[field],
                        uncached=float(cold[cycle,field]),cached=float(hot[cycle,field]),last_cycle=bool(cycle==len(cold)-1)))
        stored={};csv_rows=[]
        for name in tasks:
            results[name]={}
            for mode,drop in [('all_cycles',False),('omit_each_reply_terminal',True)]:
                array=np.stack([binned(tasks[name][t],drop) for t in ids]);stored[name+'/'+mode]=array
                results[name][mode]=describe(array,[meta[t]['game'] for t in ids])
        reference=read(REFERENCE/'results/trends.json')
        for key in ['scienceqa100','ai2d100']:results[key]=reference[key]
        max_gap=max(abs(a['acceptance_percent']-b['acceptance_percent']) for a,b in zip(
            results['cached72']['omit_each_reply_terminal']['bins'],results['uncached72']['omit_each_reply_terminal']['bins']))
        audit=dict(paired_tasks=72,paired_responses=4608,input_output_and_committed_counts_exact=True,
            raw_cycle_field_differences=differences,displayed_count_arrays_exact=bool(np.array_equal(
                stored['cached72/omit_each_reply_terminal'],stored['uncached72/omit_each_reply_terminal'])),
            maximum_displayed_acceptance_gap_percentage_points=float(max_gap),
            uncertainty='BALROG game-stratified whole-task bootstrap using identical draws; one overlapping band displayed. Static image-cluster intervals reused unchanged from accepted three-benchmark analysis.')
        if max_gap>.01:raise ValueError('Unexpected non-negligible overlap difference; inspect before plotting shared band')
        for name,modes in results.items():
            for mode,r in modes.items():csv_rows.extend(dict(cohort=name,mode=mode,**b) for b in r['bins'])
        write(out/'results/trends.json',results,exclusive=True);write(out/'results/paired-audit.json',audit,exclusive=True)
        write(out/'results/task-counts.json',dict(task_ids=ids,fields=FIELDS,counts={k:v.tolist() for k,v in stored.items()}),exclusive=True)
        with (out/'results/bins.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
        plot(out,results);code=0
    except Exception as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        exit_code=code,check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,new_model_calls=0,
        completed_paired_tasks=72 if code==0 else None,metrics=results,paired_audit=audit,
        statistics=run['statistics'],raw_results=str(out/'results/trends.json')))
    return code


def prepare():
    out,run=archive('formal','pilot2-cycle-progress-cache-paired','profile')
    directory(out/'results','# Paired cache acceptance audit\n\nNo subdirectories. trends.json/bins.csv preserve all-cycle and displayed terminal-excluded results; paired-audit.json records input/output matching and individual cycle-count differences. task-counts.json stores additive counts for the same72 tasks in both cache conditions. Static100 curves are reused from the completed three-benchmark analysis.')
    directory(out/'figures','# Full-history cache comparison\n\n[PNG](cycle-progress.png), [PDF](cycle-progress.pdf), [SVG](cycle-progress.svg) show cached and uncached HiViS on the SAME72 failed64-turn BALROG trajectories, plus the previous ScienceQA100 andAI2D100 references. Every BALROG request retains full conversation/image history; uncached means KV recomputed per request, not history removal. Dashed purple uncached line is drawn over the solid blue cached line without artificial offsets. Their coincident95% band is drawn once. Every reply final speculative cycle is excluded before task normalization. No subdirectories.')
    paths=[Path(__file__).resolve(),ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',REFERENCE/'results/trends.json',
           Path(read(CACHED/'run.json')['manifest'])]
    for source in [UNCACHED,CACHED,REFERENCE]:paths.extend([source/'run.json',source/'summary.json'])
    for source in [UNCACHED,CACHED]:paths.extend(sorted((source/'results').glob('group?-hivis-attempt0.jsonl')));paths.extend(sorted((source/'results').glob('group?-measurements.jsonl')))
    shutil.copyfile(__file__,out/'analysis-source.py')
    shutil.copyfile(ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',out/'cycle-progress-helper-source.py')
    run.update(purpose='Plot BALROG full-history per-request cold-KV acceptance versus normal cross-turn reuse on the same72 long-failure tasks, alongside static controls.',
        analysis_only=True,source_runs=[str(s) for s in [UNCACHED,CACHED,REFERENCE]],input_hashes={str(p):digest(p) for p in paths},
        budget=dict(gpu_count=0,new_model_calls=0,paired_tasks=72,paired_responses=4608,bootstrap_replicates=REPLICATES),
        statistics=dict(method='hivis',axis='Within-task cumulative speculative-cycle progress; full history retained in both cache conditions.',
            display='Remove the final verification cycle of EVERY reply symmetrically, concatenate across turns, normalize,10deciles.',
            acceptance='Cumulative committed draft tokens / proposed tokens on selected paths, excluding root.',
            bootstrap='5000 identical game-stratified task resamples for the paired BALROG conditions; reuse static shared-image cluster intervals.',seed=SEED),
        acceptance='Accepted formal sources; same task/input/output/config except cache;4608paired replies validated; cycle discrepancies retained; PNG/PDF/SVG and machine-readable audit saved.',
        limitations=['Controlled comparison uses72 overlapping long failures, not the latest100 failure cohort; added28 have no independent same-protocol uncached replay.',
            'Clearing KV does not remove history from model inputs. This is not the no-history ablation.',
            'Acceptance-curve overlap does not imply equal prefill/decode latency or speedup.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    append_once(out/'README.md','[Figures](figures/README.md) explain coincident cached/uncached lines. [Results](results/README.md) contain paired input/output and per-cycle audits. Calculation sources are archived locally.')
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True);return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path)
    a=p.parse_args();raise SystemExit(prepare() if a.action=='prepare' else execute(a.run_dir))
