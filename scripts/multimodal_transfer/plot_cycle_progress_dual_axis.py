#!/usr/bin/env python3
"""Twenty-bin acceptance-rate and accepted-draft-length changes on aligned axes."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import append_once,directory,digest,now,write
from scripts.multimodal_transfer.stage2_runs import archive,seal
from scripts.multimodal_transfer.analyze_cycle_progress import read,SEED,REPLICATES
from scripts.multimodal_transfer.analyze_cycle_progress_current import checked

SOURCE=ROOT/'outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50'
PREVIOUS_DUAL=SOURCE.parent/'20261104-171215-pilot2-cycle-progress-dual-axis-75a417'
PREVIOUS_PRESENTATION=SOURCE.parent/'20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55'
COHORTS=['balrog100','sokoban100','scienceqa100','ai2d100']
MODE='omit_each_reply_terminal'
ERROR_BINS=[3,7,11,15,19]


def calculate(data,original):
    import numpy as np
    arr=np.asarray(data['counts'],dtype=float);strata=data['strata'];clusters=data['clusters']
    if arr.shape!=(100,20,5) or len(set(data['task_ids']))!=100:raise ValueError('Expected100tasks and20bins')
    if data['fields']!=['accepted_committed','proposed_path_tokens','accepted_verified','cycles','clipped_cycles']:
        raise ValueError('Unexpected additive-count fields')
    membership={}
    for cluster,stratum in zip(clusters,strata):
        if cluster in membership and membership[cluster]!=stratum:raise ValueError('Cluster crosses strata')
        membership[cluster]=stratum
    rng=np.random.default_rng(SEED);weights=np.zeros((REPLICATES,100),dtype=np.int16)
    for name in sorted(set(strata)):
        ix=np.flatnonzero(np.array(strata)==name);unique=list(dict.fromkeys(clusters[i] for i in ix))
        cw=np.zeros((REPLICATES,len(unique)),dtype=np.int16);choices=rng.choice(len(unique),(REPLICATES,len(unique)))
        np.add.at(cw,(np.repeat(np.arange(REPLICATES),len(unique)),choices.ravel()),1)
        lookup={c:i for i,c in enumerate(unique)}
        for i in ix:weights[:,i]=cw[:,lookup[clusters[i]]]
    draws=(weights@arr.reshape(100,-1)).reshape(REPLICATES,20,5);total=arr.sum(0)
    if np.any(draws[:,:,[1,3]]<=0):raise ValueError('Empty aggregate bin in bootstrap')
    rate=100*total[:,0]/total[:,1];length=total[:,0]/total[:,3];proposed=total[:,1]/total[:,3]
    if not np.allclose(length,rate/100*proposed,rtol=0,atol=1e-12):raise ValueError('Metric denominator mismatch')
    rate_draw=100*draws[:,:,0]/draws[:,:,1];length_draw=draws[:,:,0]/draws[:,:,3]
    delta_rate=rate-rate[0];delta_length=length-length[0]
    rate_difference_draws=rate_draw-rate_draw[:,[0]];length_difference_draws=length_draw-length_draw[:,[0]]
    rate_ci=np.quantile(rate_difference_draws,[.025,.975],axis=0)
    length_ci=np.quantile(length_difference_draws,[.025,.975],axis=0)
    for new,key in [(rate,'acceptance_percent'),(delta_rate,'change_percentage_points'),(rate_ci[0],'ci95_low'),(rate_ci[1],'ci95_high')]:
        if not np.allclose(new,[b[key] for b in original['bins']],rtol=0,atol=1e-10):raise ValueError('Original acceptance curve/CI changed')
    if not (np.all(rate_difference_draws[:,0]==0) and np.all(length_difference_draws[:,0]==0)):
        raise ValueError('Baseline changes not identically zero')
    bins=[]
    for i in range(20):
        bins.append(dict(bin=i,start_percent=i*5,end_percent=(i+1)*5,tasks=int((arr[:,i,3]>0).sum()),
            cycles=int(total[i,3]),accepted=int(total[i,0]),proposed_path_tokens=int(total[i,1]),
            acceptance_percent=float(rate[i]),acceptance_change_pp=float(delta_rate[i]),
            acceptance_ci95_low=float(rate_ci[0,i]),acceptance_ci95_high=float(rate_ci[1,i]),
            mean_accepted_draft_length=float(length[i]),accepted_length_change=float(delta_length[i]),
            accepted_length_ci95_low=float(length_ci[0,i]),accepted_length_ci95_high=float(length_ci[1,i]),
            mean_proposed_path_length=float(proposed[i]),length_errorbar_displayed=i in ERROR_BINS))
    return dict(task_count=100,bin_count=20,resampling_clusters=len(set(clusters)),baseline_progress_percent=[0,5],
        baseline_acceptance_percent=float(rate[0]),baseline_accepted_draft_length=float(length[0]),
        last_bin_acceptance_change_pp=float(delta_rate[-1]),last_bin_length_change=float(delta_length[-1]),
        last_bin_length_change_ci95=length_ci[:,-1].tolist(),bins=bins,
        audit=dict(original_acceptance_values_and_intervals_preserved=True,shared_bootstrap_draws=True,baseline_exact_zero=True,
            length_equals_acceptance_times_proposal_length=True))


def plot(out,results,length_style='line',show_rate_ci=True,compact=False):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10.5,
        'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig,left=plt.subplots(figsize=(8.2,4.15) if compact else (8.2,5.2));right=left.twinx()
    styles=[('balrog100','#247BA0','o','BALROG (100 failed trajectories)'),
        ('sokoban100','#7865AB','^','Sokoban (100 failed trajectories)'),
        ('scienceqa100','#D17A32','s','ScienceQA (100 questions)'),
        ('ai2d100','#32966F','D','AI2D (100 questions)')]
    if length_style=='bars':
        left.set_zorder(right.get_zorder()+1);left.patch.set_visible(False)
    else:
        right.set_zorder(left.get_zorder()+1);right.patch.set_visible(False)
    bar_width=.78;bar_offsets=np.array([-1.5,-.5,.5,1.5])*.9
    for j,(cohort,color,marker,label) in enumerate(styles):
        bins=results[cohort]['bins'];x=np.array([(b['start_percent']+b['end_percent'])/2 for b in bins])
        y=np.array([b['accepted_length_change'] for b in bins])
        if show_rate_ci:
            left.fill_between(x,[b['acceptance_ci95_low'] for b in bins],[b['acceptance_ci95_high'] for b in bins],
                color=color,alpha=.055 if length_style=='bars' else .08,linewidth=0,zorder=1)
        left.plot(x,[b['acceptance_change_pp'] for b in bins],color=color,linewidth=2.1,linestyle='-',
            marker=marker,markersize=3.8,markeredgecolor='white',markeredgewidth=.5,zorder=3)
        error_x=x
        if length_style=='bars':
            error_x=x+bar_offsets[j]
            right.bar(error_x,y,width=bar_width,color=color,edgecolor=color,linewidth=.45,alpha=.45,zorder=1)
            if not all(b['start_percent']<=pos-bar_width/2 and pos+bar_width/2<=b['end_percent'] for pos,b in zip(error_x,bins)):
                raise ValueError('Grouped bar extends beyond its progress bin')
        else:
            right.plot(x,y,color=color,linewidth=1.35,linestyle=(0,(5,3)),alpha=.9,
                marker=marker,markevery=ERROR_BINS,markersize=4.4,markerfacecolor='white',markeredgewidth=1,zorder=4)
        for i in ERROR_BINS:
            lo=bins[i]['accepted_length_ci95_low'];hi=bins[i]['accepted_length_ci95_high']
            right.vlines(error_x[i],lo,hi,color=color,linewidth=.75,alpha=.8,zorder=2)
            right.plot([error_x[i],error_x[i]],[lo,hi],linestyle='None',marker='_',markersize=4,color=color,alpha=.8,zorder=2)
    left_limit=5*np.ceil(max(abs(b[k]) for v in results.values() for b in v['bins'] for k in ['acceptance_ci95_low','acceptance_ci95_high'])/5)
    right_limit=float(np.ceil(max(abs(b[k]) for v in results.values() for b in v['bins'] for k in ['accepted_length_ci95_low','accepted_length_ci95_high'])))
    left.set(xlim=(0,100),ylim=(-left_limit,left_limit),xticks=[0,20,40,60,80,100],yticks=np.arange(-left_limit,left_limit+1,5))
    right.set(ylim=(-right_limit,right_limit),yticks=np.arange(-right_limit,right_limit+1,1))
    formatter=FuncFormatter(lambda y,pos:'0' if y==0 else f'{y:+.0f}')
    for ax in [left,right]:
        ax.yaxis.set_major_formatter(formatter);ax.spines['top'].set_visible(False)
        for spine in ax.spines.values():spine.set_color('#8D98A4')
        ax.tick_params(length=3.5,color='#8D98A4')
    left.spines['right'].set_visible(False);right.spines['left'].set_visible(False)
    left.axhline(0,color='#697582',linewidth=1.05,zorder=2)
    left.grid(axis='y',color='#CBD2D9',linewidth=.65,alpha=.55);left.set_axisbelow(True)
    left.set_xlabel('Speculative-cycle progress within a task (%)',labelpad=5 if compact else 8)
    left.set_ylabel('Acceptance-rate change (pp)',labelpad=5 if compact else 8)
    right.set_ylabel('Mean accepted length change (tokens/cycle)' if compact else 'Mean accepted draft length change\n(tokens per verification cycle)',labelpad=7 if compact else 10)
    benchmark_handles=[Line2D([],[],color=color,marker=marker,linestyle='None',markersize=6,
        label=label.split(' (')[0] if compact else label) for _,color,marker,label in styles]
    length_label='Accepted length' if compact else 'Accepted length · right axis'
    length_handle=Patch(facecolor='#465463',edgecolor='#465463',alpha=.45,label=length_label) if length_style=='bars' else Line2D([],[],color='#465463',linewidth=1.35,linestyle=(0,(5,3)),marker='o',markersize=4,markerfacecolor='white',label=length_label)
    metric_handles=[Line2D([],[],color='#465463',linewidth=2.1,label='Acceptance rate' if compact else 'Acceptance rate · left axis'),length_handle]
    if compact:
        legend=left.legend(handles=benchmark_handles+metric_handles,loc='lower center',ncol=6,frameon=False,fontsize=9,
            bbox_to_anchor=(.5,1.02),borderaxespad=0,columnspacing=1.1,handlelength=1.5,handletextpad=.5)
        fig.subplots_adjust(left=.085,right=.925,top=.91,bottom=.14)
    else:
        fig.legend(handles=benchmark_handles,loc='upper center',ncol=2,frameon=False,fontsize=9.2,
            bbox_to_anchor=(.5,1.0),labelspacing=.6,columnspacing=2.0,handletextpad=.6)
        fig.legend(handles=metric_handles,loc='upper center',ncol=2,frameon=False,fontsize=9,
            bbox_to_anchor=(.5,.89),columnspacing=2.2,handlelength=3)
        left.text(.5,-.28,'Relative to first 5%; excluding each reply’s final cycle',transform=left.transAxes,ha='center',fontsize=10)
        fig.subplots_adjust(left=.095,right=.895,top=.775,bottom=.205)
    fig.canvas.draw()
    left_zero=left.transData.transform((0,0))[1];right_zero=right.transData.transform((0,0))[1]
    if abs(left_zero-right_zero)>1e-8:raise ValueError('Axis zero baselines do not align')
    rate_band_count=len(left.collections)
    if rate_band_count!=(4 if show_rate_ci else 0):raise ValueError('Unexpected acceptance confidence-band count')
    if compact:
        legend_box=legend.get_window_extent(fig.canvas.get_renderer())
        if legend_box.width>left.get_window_extent().width:raise ValueError('Compact legend exceeds plot width')
    for ext in ['png','pdf','svg']:fig.savefig(out/'figures'/('cycle-progress-dual-axis.'+ext),dpi=260,bbox_inches='tight',pad_inches=.025 if compact else .1)
    plt.close(fig)
    return dict(left_limits_pp=[-float(left_limit),float(left_limit)],right_limits_tokens_per_cycle=[-right_limit,right_limit],
        zero_alignment_pixels=abs(float(left_zero-right_zero)),length_errorbar_bins=ERROR_BINS,
        length_errorbar_progress_percent=[2.5+5*i for i in ERROR_BINS],length_render_style=length_style,
        bar_count=80 if length_style=='bars' else 0,bar_width_percent=bar_width if length_style=='bars' else None,
        bar_offsets_percent=bar_offsets.tolist() if length_style=='bars' else None,
        grouped_bars_within_original_bins=length_style=='bars',acceptance_ci_shown=show_rate_ci,acceptance_band_count=rate_band_count,
        compact_layout=compact,legend_count=1 if compact else 2,legend_rows=1 if compact else 3,
        explanatory_footer_shown=not compact,export_padding_inches=.025 if compact else .1)


def execute(out):
    run=read(out/'run.json');code=1;error=None;results={};render={}
    try:
        for path,sha in run['input_hashes'].items():
            if digest(path)!=sha:raise ValueError('Frozen input changed: '+path)
        checked(SOURCE)
        if run.get('length_style')=='bars':
            checked(PREVIOUS_DUAL);results=read(PREVIOUS_DUAL/'results/trends.json')
            if results!=read(PREVIOUS_DUAL/'summary.json')['metrics']:raise ValueError('Accepted source statistics differ')
        else:
            data=read(SOURCE/'results/task-counts.json');original=read(SOURCE/'results/trends.json')
            for cohort in COHORTS:results[cohort]=calculate(data[cohort+'/'+MODE],original[cohort])
        if sum(sum(b['cycles'] for b in v['bins']) for v in results.values())!=236409:raise ValueError('Cycle coverage changed')
        if run.get('compact'):
            checked(PREVIOUS_PRESENTATION)
            if results!=read(PREVIOUS_PRESENTATION/'results/trends.json'):raise ValueError('Presentation edit changed statistics')
        write(out/'results/trends.json',results,exclusive=True)
        table=[dict(cohort=c,**b) for c in COHORTS for b in results[c]['bins']]
        with (out/'results/bins.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
        render=plot(out,results,run.get('length_style','line'),run.get('show_rate_ci',True),run.get('compact',False));write(out/'results/render-audit.json',render,exclusive=True)
        for ext in ['png','pdf','svg']:
            if not (out/'figures'/('cycle-progress-dual-axis.'+ext)).stat().st_size:raise ValueError('Missing figure')
        code=0
    except Exception as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        exit_code=code,check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,new_model_calls=0,
        completed_tasks=400 if code==0 else None,source_responses=12870 if code==0 else None,metrics=results,
        rendering=render,raw_results=str(out/'results'),figures=str(out/'figures'),statistics=run['statistics']))
    return code


def prepare(length_style='line',show_rate_ci=True,compact=False):
    out,run=archive('formal','pilot2-cycle-progress-dual-axis'+('-bars' if length_style=='bars' else '')+('-no-rate-ci' if not show_rate_ci else '')+('-compact' if compact else ''),'profile')
    directory(out/'results','# Dual-axis statistics\n\nNo subdirectories. [trends.json](trends.json) and [bins.csv](bins.csv) retain all20bins of absolute/relative acceptance rates and accepted lengths, paired95%intervals, proposal lengths, and task coverage. [render-audit.json](render-audit.json) records axis limits, zero alignment and displayed length-errorbar bins. Additive counts and cluster identities are referenced in ../run.json. Future tables belong here.')
    directory(out/'figures','# Dual-axis figure\n\n[PNG](cycle-progress-dual-axis.png), [PDF](cycle-progress-dual-axis.pdf), [SVG](cycle-progress-dual-axis.svg): solid acceptance-rate changes on the left, thin dashed accepted-length changes on the right. Colors/markers identify four benchmarks. Both use their first0–5%bin as baseline. Rate95%bands and length95%errorbars at fixed17.5/37.5/57.5/77.5/97.5%points; complete intervals are in ../results/bins.csv. No subdirectories; exports belong here.')
    paths=[Path(__file__).resolve(),SOURCE/'run.json',SOURCE/'summary.json',SOURCE/'results/task-counts.json',SOURCE/'results/trends.json',
        Path(read(SOURCE/'run.json')['logs']['status']),ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',ROOT/'scripts/multimodal_transfer/analyze_cycle_progress_current.py']
    if length_style=='bars':paths.extend([PREVIOUS_DUAL/'run.json',PREVIOUS_DUAL/'summary.json',PREVIOUS_DUAL/'results/trends.json',Path(read(PREVIOUS_DUAL/'run.json')['logs']['status'])])
    if compact:paths.extend([PREVIOUS_PRESENTATION/'run.json',PREVIOUS_PRESENTATION/'summary.json',PREVIOUS_PRESENTATION/'results/trends.json',PREVIOUS_PRESENTATION/'results/bins.csv',Path(read(PREVIOUS_PRESENTATION/'run.json')['logs']['status'])])
    shutil.copyfile(__file__,out/'analysis-source.py')
    run.update(purpose='Render mean accepted draft length changes as grouped secondary-axis bars behind acceptance-rate lines, retaining the accepted20-bin statistics and aligned zeros.' if length_style=='bars' else 'Add mean accepted draft length changes to a secondary axis on the existing20-bin four-benchmark acceptance-change figure, with aligned zeros and paired confidence intervals.',
        analysis_only=True,length_style=length_style,show_rate_ci=show_rate_ci,compact=compact,source_runs=[str(SOURCE)]+([str(PREVIOUS_DUAL)] if length_style=='bars' else [])+([str(PREVIOUS_PRESENTATION)] if compact else []),input_hashes={str(p):digest(p) for p in paths},seed=SEED,
        code_version=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        budget=dict(gpu_count=0,new_model_calls=0,tasks=400,source_responses=12870,bootstrap_replicates_per_cohort=0 if length_style=='bars' else REPLICATES,figure_exports=3),
        statistics=dict(acceptance='100*sum accepted/sum selected-path proposed tokens; changes are percentage points.',
            accepted_length='sum accepted committed draft tokens/sum verification cycles; root excluded; changes in tokens per verification cycle.',
            baseline='Each metric subtracts its own first0–5%bin value within each benchmark; same20bins and terminal-cycle exclusion.',
            confidence='5000 same-draw paired whole-cluster bootstrap differences, seed20261103, source strata and image clusters preserved. Acceptance values and intervals reproduced to1e-10.',
            rendering='One color/marker per benchmark; solid acceptance-rate lines over grouped accepted-length bars, four bars entirely within each original5%bin. Original rate95%bands and length95%errorbars at the same fixed every-fourth bin. All source metrics/intervals reused exactly.' if length_style=='bars' else 'One color/marker per benchmark; solid acceptance and thin dashed length. Rate95%bands; length95%errorbars at fixed every-fourth bin; all intervals exported.',
            axis_scaling='Independent symmetric limits, rounded outward to5pp and1token/cycle based on full confidence extents. Zero positions checked; scales not chosen to match curve slopes.'),
        acceptance='Source formal run accepted; all400tasks/236409cycles preserved; original acceptance statistics unchanged; correct length denominator; paired baseline0; aligned axis zeros; PNG/PDF/SVG and CSV/JSON.',
        limitations=['Agent cohorts are failed trajectories; QA retains all outcomes and per-bin coverage varies.',
            'Dual-axis slopes and visual overlap do not compare effect magnitudes across metrics or establish causality.',
            'Mean accepted length shares the accepted-token numerator with acceptance; these are related measurements, not independent replications.'])
    if not show_rate_ci:
        run['purpose']+=' Hide acceptance-rate confidence shading only; retain length errorbars and every statistic.'
        run['statistics']['rendering']='Acceptance-rate lines without confidence bands; accepted-length rendering and95%errorbars unchanged. All acceptance95%intervals retained in JSON/CSV; axes, values, binning, colors and other styling unchanged.'
    if compact:
        run['purpose']+=' Remove the explanatory footer and cohort counts from the figure, consolidate all legend entries into one row, and crop outer whitespace to match the concise pilot1 presentation.'
        run['statistics']['rendering']+=' Compact layout: one six-entry legend, benchmark names only, no footer; axis units, source cohort definitions, all statistics, colors and errorbars preserved.'
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    append_once(out/'README.md','[Figures](figures/README.md) contain the new dual-axis view; [results](results/README.md) contain both metrics and uncertainty at every bin. The previous single-axis plot remains unchanged in its source archive.')
    if length_style=='bars':
        (out/'figures/README.md').write_text('# Bar-and-line dual-axis figure\n\n[PNG](cycle-progress-dual-axis.png), [PDF](cycle-progress-dual-axis.pdf), [SVG](cycle-progress-dual-axis.svg): acceptance-rate lines on the left axis and four grouped accepted-length bars per5%bin on the right. Colors identify benchmarks; both metrics use their first0–5%bin as baseline. Prior95%bands/errorbars and all statistics are unchanged. Bar offsets indicate within-bin categories, not shifted measurement times. No subdirectories; exports belong here.\n')
    if not show_rate_ci:
        f=out/'figures/README.md';f.write_text(f.read_text().replace('Prior95%bands/errorbars and all statistics are unchanged.','Acceptance-rate confidence bands are hidden; length95%errorbars and all statistics remain unchanged. Full acceptance intervals remain in ../results/bins.csv.').replace('Rate95%bands and length95%errorbars','Rate95%bands are hidden, with full values retained in ../results/bins.csv; length95%errorbars remain'))
    if compact:
        append_once(out/'figures/README.md','Compact presentation: one row combines four benchmark names with the line/bar metric keys; no explanatory footer, tight cropping with 0.025-inch padding. Both agent cohorts contain 100 failed trajectories; ScienceQA and AI2D each retain 100 questions regardless of correctness. These cohort definitions and the first 5% baseline remain part of the analysis even though removed from the artwork. All source values and intervals are unchanged.')
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True);return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute']);p.add_argument('--run-dir',type=Path);p.add_argument('--length-style',choices=['line','bars'],default='line');p.add_argument('--hide-rate-ci',action='store_true');p.add_argument('--compact',action='store_true');a=p.parse_args()
    raise SystemExit(prepare(a.length_style,not a.hide_rate_ci,a.compact) if a.action=='prepare' else execute(a.run_dir))
