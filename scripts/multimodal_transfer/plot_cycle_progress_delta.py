#!/usr/bin/env python3
"""Show HiViS acceptance change from the first progress bin with paired CIs."""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import append_once,directory,digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal
from scripts.multimodal_transfer.analyze_cycle_progress import read,SEED,REPLICATES,load,FIELDS
from scripts.multimodal_transfer.analyze_cycle_progress_current import checked,OLD,EXTRA,SCIENCEQA,AI2D

SOURCE = ROOT/'outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16'
COHORTS = ['balrog100','sokoban100','scienceqa100','ai2d100']
MODE = 'omit_each_reply_terminal'
SOKOBAN = SOURCE.parent/'20261104-093039-sokoban-continue-allow-differences-87eb85'
RAW_PATTERNS = {OLD:'group?-hivis-attempt0.jsonl',EXTRA:'group?-hivis-attempt0.jsonl',
    SCIENCEQA:'group?-hivis.jsonl',AI2D:'group?-hivis-attempt0.jsonl',SOKOBAN:'group?-hivis-attempt*.jsonl'}


def load_sokoban():
    import numpy as np
    checked(SOKOBAN)
    measured={}
    for path in (SOKOBAN/'results').glob('group?-measurements.jsonl'):
        for line in path.open():
            row=json.loads(line)
            if row['method']=='hivis':
                key=(row['worker_label'],row['request_id'])
                if key in measured:raise ValueError('Duplicate Sokoban measurement')
                measured[key]=row
    tasks=defaultdict(list);seen=set()
    for path in sorted((SOKOBAN/'results').glob(RAW_PATTERNS[SOKOBAN])):
        for line in path.open():
            record=json.loads(line);r=record['response'];key=(path.stem,r['request_id'])
            if key not in measured:continue
            if key in seen or r['status']!='ok':raise ValueError('Duplicate/invalid Sokoban trace')
            seen.add(key);cycles=record['cycles'];q=r['request']
            if [t for c in cycles for t in c['committed_token_ids']]!=measured[key]['output_token_ids']:
                raise ValueError('Sokoban trace tokens differ')
            if any(c['cycle_index']!=i or c['proposal_kind']!='tree' for i,c in enumerate(cycles)):
                raise ValueError('Invalid Sokoban cycle sequence')
            arr=np.array([[c['accepted_committed'],len(c['proposed_token_ids']),c['accepted_verified'],1,
                int(c['accepted_committed']<c['accepted_verified'])] for c in cycles],dtype=float)
            for i,k in enumerate(['accepted_committed','proposed_path_token_count','accepted_verified','verification_cycle_count']):
                if arr[:,i].sum()!=r['metrics'][k]:raise ValueError('Sokoban cycle metrics differ')
            tasks[q['task_id']].append((q['turn_id'],arr))
    if len(tasks)!=100 or len(seen)!=6270 or seen!=set(measured):raise ValueError('Incomplete Sokoban trace cohort')
    for t,replies in tasks.items():
        replies.sort(key=lambda x:x[0])
        if [x[0] for x in replies]!=list(range(len(replies))):raise ValueError('Sokoban task turns incomplete')
    return tasks


def rebin_raw(data,nbins):
    import numpy as np
    c=data['balrog100/'+MODE]
    old_ids={t for t,s in zip(c['task_ids'],c['strata']) if s.startswith('original72/')}
    new_ids=set(c['task_ids'])-old_ids
    balrog=load('balrog',OLD,selected_tasks=old_ids,expected_tasks=72,expected_responses=4608)
    balrog.update(load('balrog',EXTRA,selected_tasks=new_ids,expected_tasks=28,expected_responses=1792))
    raw={'balrog100':balrog,'sokoban100':load_sokoban(),
        'scienceqa100':load('scienceqa',SCIENCEQA),
        'ai2d100':load('ai2d',AI2D,pattern=RAW_PATTERNS[AI2D],expected_responses=100)}
    rebinned={};audit={}
    for cohort in COHORTS:
        old=data[cohort+'/'+MODE];tasks=raw[cohort];arrays=[];lengths=[]
        if set(tasks)!=set(old['task_ids']):raise ValueError('Task selection changed')
        for tid in old['task_ids']:
            sequence=np.concatenate([a[:-1] for turn,a in tasks[tid]])
            n=len(sequence);lengths.append(n)
            if n==0:raise ValueError('No retained task cycles')
            indices=np.minimum(nbins-1,np.floor(nbins*(np.arange(n)+.5)/n).astype(int))
            counts=np.zeros((nbins,len(FIELDS)));np.add.at(counts,indices,sequence)
            if not np.array_equal(counts.sum(0),sequence.sum(0)):raise ValueError('Rebin lost cycles')
            arrays.append(counts)
        arr=np.stack(arrays)
        if not np.array_equal(arr.reshape(100,10,nbins//10,5).sum(2),np.array(old['counts'])):
            raise ValueError('Fine-bin counts do not recover original deciles')
        new=deepcopy(old);new['counts']=arr.tolist();rebinned[cohort+'/'+MODE]=new
        audit[cohort]=dict(original_decile_counts_exactly_recovered=True,source_replies=sum(len(v) for v in tasks.values()),
            retained_cycles=sum(lengths),task_cycles_min=min(lengths),task_cycles_median=float(np.median(lengths)),
            task_cycles_max=max(lengths),bin_task_coverage=(arr[:,:,1]>0).sum(0).tolist(),
            tasks_with_fewer_cycles_than_bins=sum(n<nbins for n in lengths))
    return rebinned,audit


def calculate(data,original=None):
    import numpy as np
    arr=np.asarray(data['counts'],dtype=float); strata=data['strata']; clusters=data['clusters']
    nbins=arr.shape[1]
    if arr.shape!=(100,nbins,5) or len(set(data['task_ids']))!=100:
        raise ValueError('Expected100 complete source tasks')
    rng=np.random.default_rng(SEED); weights=np.zeros((REPLICATES,len(arr)),dtype=np.int16)
    membership={}
    for cluster,stratum in zip(clusters,strata):
        if cluster in membership and membership[cluster]!=stratum:raise ValueError('Cluster crosses strata')
        membership[cluster]=stratum
    # Reproduce the source bootstrap draws, sharing each draw across all deciles.
    for name in sorted(set(strata)):
        indices=np.flatnonzero(np.array(strata)==name)
        unique=list(dict.fromkeys(clusters[i] for i in indices))
        cw=np.zeros((REPLICATES,len(unique)),dtype=np.int16)
        choices=rng.choice(len(unique),(REPLICATES,len(unique)))
        np.add.at(cw,(np.repeat(np.arange(REPLICATES),len(unique)),choices.ravel()),1)
        lookup={cluster:i for i,cluster in enumerate(unique)}
        for i in indices:weights[:,i]=cw[:,lookup[clusters[i]]]
    draws=(weights@arr.reshape(len(arr),-1)).reshape(REPLICATES,nbins,5)
    total=arr.sum(0)
    if np.any(draws[:,:,1]<=0):raise ValueError('Bootstrap draw contains empty aggregate bin')
    rates=100*total[:,0]/total[:,1]; boot_rates=100*draws[:,:,0]/draws[:,:,1]
    if original is not None and not np.allclose(rates,[b['acceptance_percent'] for b in original['bins']],rtol=0,atol=1e-10):
        raise ValueError('Absolute source rates changed')
    absolute_ci=np.quantile(boot_rates,[.025,.975],axis=0)
    if original is not None and not np.allclose(absolute_ci,[[b[k] for b in original['bins']] for k in ['ci95_low','ci95_high']],rtol=0,atol=1e-10):
        raise ValueError('Source cluster-bootstrap intervals not reproduced')
    delta=rates-rates[0]; boot_delta=boot_rates-boot_rates[:,[0]]
    ci=np.quantile(boot_delta,[.025,.975],axis=0)
    if not (delta[0]==0 and np.all(boot_delta[:,0]==0) and np.all(ci[:,0]==0)):
        raise ValueError('Baseline must be identically zero')
    bins=[]
    width=100/nbins
    for i in range(nbins):
        bins.append(dict(bin=i,start_percent=i*width,end_percent=(i+1)*width,tasks=int((arr[:,i,1]>0).sum()),cycles=int(total[i,3]),
            accepted=int(total[i,0]),proposed_path_tokens=int(total[i,1]),
            acceptance_percent=float(rates[i]),baseline_acceptance_percent=float(rates[0]),
            change_percentage_points=float(delta[i]),ci95_low=float(ci[0,i]),ci95_high=float(ci[1,i])))
    return dict(task_count=100,resampling_clusters=len(set(clusters)),bin_count=nbins,baseline=f'0-{width:g}% task progress',
        baseline_acceptance_percent=float(rates[0]),last_decile_change_pp=float(delta[-1]),
        last_decile_change_ci95=ci[:,-1].tolist(),bins=bins,
        audit=dict(absolute_rates_reproduced=original is not None,absolute_bootstrap_intervals_reproduced=original is not None,baseline_exact_zero=True))


def plot(out,results):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10.5,
        'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    styles=[('balrog100','#247BA0','o','-','BALROG (100 failed trajectories)'),
        ('sokoban100','#7865AB','^','-','Sokoban (100 failed trajectories)'),
        ('scienceqa100','#D17A32','s','--','ScienceQA (100 questions)'),
        ('ai2d100','#32966F','D','--','AI2D (100 questions)')]
    for cohort,color,marker,line,label in styles:
        bins=results[cohort]['bins']; x=[(b['start_percent']+b['end_percent'])/2 for b in bins]
        ax.fill_between(x,[b['ci95_low'] for b in bins],[b['ci95_high'] for b in bins],color=color,alpha=.12,linewidth=0,zorder=1)
        ax.plot(x,[b['change_percentage_points'] for b in bins],color=color,linewidth=2.1,linestyle=line,
            marker=marker,markersize=4.0 if len(bins)>10 else 4.5,markeredgecolor='white',markeredgewidth=.55,label=label,zorder=3)
    limit=5*np.ceil(max(abs(b[k]) for v in results.values() for b in v['bins'] for k in ['ci95_low','ci95_high'])/5)
    ax.set(xlim=(0,100),ylim=(-limit,limit),xticks=[0,20,40,60,80,100],yticks=np.arange(-limit,limit+1,5))
    ax.axhline(0,color='#697582',linewidth=1.1,zorder=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:'0' if y==0 else f'{y:+.0f}'))
    ax.spines[['top','right']].set_visible(False);ax.spines[['bottom','left']].set_color('#8D98A4')
    ax.grid(axis='y',color='#CBD2D9',linewidth=.65,alpha=.6);ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=3.5,color='#8D98A4')
    ax.set_xlabel('Speculative-cycle progress within a task (%)',labelpad=8)
    width=100/len(results[COHORTS[0]]['bins'])
    ax.set_ylabel(f'Acceptance change from first {width:g}% (pp)',labelpad=8)
    ax.text(.5,-.29,'Excluding each reply’s final cycle',transform=ax.transAxes,ha='center',fontsize=10.5)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=9.1,
        bbox_to_anchor=(.53,1.0),labelspacing=.65,handlelength=2.3,columnspacing=1.8)
    fig.subplots_adjust(left=.105,right=.985,top=.81,bottom=.23)
    for ext in ['png','pdf','svg']:fig.savefig(out/'figures'/('cycle-progress-delta.'+ext),dpi=260,bbox_inches='tight')
    plt.close(fig)


def execute(out):
    run=read(out/'run.json');code=1;error=None;results={}
    try:
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen input changed: '+path)
        checked(SOURCE)
        data=read(SOURCE/'results/task-counts.json');original=read(SOURCE/'results/trends.json')
        nbins=run.get('bin_count',10)
        # First reproduce all original ten-bin rates/CIs independently of refinement.
        original_checks={c:calculate(data[c+'/'+MODE],original[c][MODE]) for c in COHORTS}
        if nbins==10:results=original_checks
        else:
            data,audit=rebin_raw(data,nbins)
            write(out/'results/rebin-audit.json',audit,exclusive=True)
            write(out/'results/task-counts.json',data,exclusive=True)
            for cohort in COHORTS:results[cohort]=calculate(data[cohort+'/'+MODE])
        write(out/'results/original-decile-validation.json',{c:v['audit'] for c,v in original_checks.items()},exclusive=True)
        write(out/'results/trends.json',results,exclusive=True)
        table=[dict(cohort=c,**b) for c in COHORTS for b in results[c]['bins']]
        with (out/'results/bins.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
        plot(out,results)
        for ext in ['png','pdf','svg']:
            if not (out/'figures'/('cycle-progress-delta.'+ext)).stat().st_size:raise ValueError('Missing figure')
        code=0
    except Exception as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        exit_code=code,check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,new_model_calls=0,
        completed_tasks=400 if code==0 else None,source_responses=12870 if code==0 else None,
        metrics=results,raw_results=str(out/'results'),figures=str(out/'figures'),statistics=run['statistics']))
    return code


def prepare(nbins=10):
    if nbins<10 or nbins%10:raise ValueError('Bin count must be a positive multiple of10')
    out,run=archive('formal','pilot2-cycle-progress-baseline-change'+(f'-{nbins}bins' if nbins!=10 else ''),'profile')
    directory(out/'results','# Baseline-relative statistics\n\nNo subdirectories. [trends.json](trends.json) and [bins.csv](bins.csv) contain absolute rates, first-decile baselines, percentage-point changes and paired cluster-bootstrap intervals. Frozen additive counts and sampling strata remain in the source run linked by ../run.json. Future tables belong here.')
    directory(out/'figures','# Acceptance change figure\n\n[PNG](cycle-progress-delta.png), [PDF](cycle-progress-delta.pdf), [SVG](cycle-progress-delta.svg): change from each benchmark’s first0–10%task-progress decile, in percentage points. Solid lines are failed Agent trajectories; dashed lines are QA questions. Shared zero line and symmetric scale; no smoothing or selection changes. Every reply final cycle remains excluded. No subdirectories; future exports belong here.')
    paths=[Path(__file__).resolve(),SOURCE/'run.json',SOURCE/'summary.json',SOURCE/'results/task-counts.json',SOURCE/'results/trends.json',
        Path(read(SOURCE/'run.json')['logs']['status']),ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',ROOT/'scripts/multimodal_transfer/analyze_cycle_progress_current.py']
    if nbins!=10:
        for source,pattern in RAW_PATTERNS.items():
            paths.extend([source/'run.json',source/'summary.json',Path(read(source/'run.json')['logs']['status']),*sorted((source/'results').glob(pattern))])
        paths.extend(sorted((SOKOBAN/'results').glob('group?-measurements.jsonl')))
    shutil.copyfile(__file__,out/'analysis-source.py')
    width=100/nbins
    run.update(purpose=f'Show acceptance change from the first0–{width:g}%progress bin using{nbins}bins; retain400tasks and recompute paired cluster-bootstrap uncertainty from original cycles when refining.',bin_count=nbins,
        analysis_only=True,source_runs=[str(SOURCE)],input_hashes={str(p):digest(p) for p in paths},seed=SEED,
        code_version=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        budget=dict(gpu_count=0,new_model_calls=0,tasks=400,source_responses=12870,bootstrap_replicates_per_cohort=REPLICATES,baseline_validation_draws_per_cohort=REPLICATES,figure_exports=3),
        statistics=dict(metric='Delta_j = 100*(sum accepted_j/sum proposed_j - sum accepted_0/sum proposed_0), units percentage points; benchmark aggregate rate difference.',
            baseline=f'First0–{width:g}%bin (point at{width/2:g}%); identical definition across benchmarks.',
            unchanged=f'Same400tasks and236409shown cycles, terminal-cycle exclusion and weights as the absolute figure;{nbins}bins from original cycles, no interpolation or smoothing.',
            confidence='5000 paired whole-cluster bootstrap draws, seed20261103: subtract each resampled first-bin rate from that same draw at every bin. Preserve source strata/image clusters; first-bin change and CI identically0.',
            validation='Reproduce all original ten-bin absolute rates and95%bootstrap intervals to1e-10. Fine counts must coarsen exactly to archived ten-bin counts; report per-bin coverage; never zero-fill missing per-task ratios.'),
        acceptance='Source formal run exit0; exact baseline0; all original rates and CIs reproduced; paired change CIs finite; exported PNG/PDF/SVG and CSV/JSON.',
        limitations=['Agent cohorts are failed trajectories; QA sets retain all outcomes.',
            'Subtracting initial level does not control absolute context length, images, content or generation length; no causal identification.',
            'Confidence bands are pointwise sampling intervals, not simultaneous bands or independent repeated-inference variation.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    append_once(out/'README.md',f'[Figures](figures/README.md) show{nbins}bins with a shared-zero first0–{width:g}%baseline; [results](results/README.md) preserve absolute values, changes and recomputed paired uncertainty. Original plots remain in source runs.')
    (out/'figures/README.md').write_text(f'# Acceptance change figure\n\n[PNG](cycle-progress-delta.png), [PDF](cycle-progress-delta.pdf), [SVG](cycle-progress-delta.svg):{nbins}bins, each{width:g}%task progress, relative to the first0–{width:g}%bin in percentage points. Agent solid and QA dashed curves;95%paired bootstrap bands. Every reply final cycle excluded. No subdirectories; exports belong here.\n')
    if nbins!=10:
        append_once(out/'results/README.md','[Rebin audit](rebin-audit.json) contains source response/cycle totals and per-bin coverage. [Fine task counts](task-counts.json) preserve raw additive counts and clusters. [Original-decile validation](original-decile-validation.json) records exact recovery of source rates and CIs. Empty task/bin contributions are absent counts, never zero-valued acceptance observations.')
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True);return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path);p.add_argument('--bins',type=int,default=10);a=p.parse_args()
    raise SystemExit(prepare(a.bins) if a.action=='prepare' else execute(a.run_dir))
