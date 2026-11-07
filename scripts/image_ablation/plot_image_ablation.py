#!/usr/bin/env python3
"""Two-panel full-cohort figure from the completed formal BALROG ablation."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.common.alfworld_runs import append_once,directory,digest,now,write
from scripts.image_ablation.ablation_runs import archive,seal
from scripts.common.figures import panel_titles_below

SOURCE=ROOT/'outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3'
METHODS=('eagle3','dflash')
LABELS={'eagle3':'EAGLE-3','dflash':'DFlash'}
COLORS={'eagle3':'#0072B2','dflash':'#D55E00'}


def prepare():
    out,run=archive('formal','image-ablation-two-panel-figure','profile')
    files=[SOURCE/'run.json',SOURCE/'summary.json',SOURCE/'completion-verification.json',
           SOURCE/'results/comparison.json',SOURCE/'results/combined-measurements.jsonl']
    run.update(purpose='Visualize the full comparable BALROG cohort in one row of two panels: relative aggregate effects and per-task paired decode speedups.',
        analysis_only=True,source_run=str(SOURCE),source_run_type='formal',
        source_hashes={str(p):digest(p) for p in files},code_hashes={str(Path(__file__).resolve()):digest(__file__)},
        model_and_data_versions='Inherited from source_run/run.json and its frozen original run; no model calls.',
        cohort='All 1048 comparable turns across 100 tasks; includes EOS, repetition-stop and output-length-limit responses; only the 3 predeclared method-mismatch turns are excluded.',
        metrics={'left':['decode_speedup_ratio','accepted_length_ratio'],
                 'right':'Per-task ratio of summed AR decode times to summed SD decode times, paired between image and text conditions.'},
        statistics={'source':'Existing audited all_complete statistics; no newly estimated intervals.',
                    'bootstrap_replicates':10000,'seed':20261030,'method':'paired task-cluster bootstrap stratified by game','ci':.95},
        budget={'gpu_count':0,'model_calls':0,'source_tasks':100,'source_turns':1048,'cpu_threads':2,'wall_clock_limit':None},
        acceptance=['Frozen formal source hashes and completion certificate pass.',
                    'Per-task sums reproduce the published aggregate decode ratio.',
                    'All 100 task pairs per method are plotted with equal x/y scales, with no outlier removal.',
                    'PDF/PNG figures and machine-readable plot values are saved.'],
        limitations=['Frozen replay is not a text-only closed-loop task-success evaluation.',
                    'Removing images changes both input length and generated output distribution.',
                    'Includes the documented physical-GPU reassignment; task bootstrap does not capture systematic timing noise.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',Path(__file__).resolve(),'execute','--run-dir',out])
    print(out,flush=True)


def execute(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    import numpy as np
    run=json.loads((out/'run.json').read_text());code=1;error=None;result={}
    try:
        for p,h in {**run['source_hashes'],**run['code_hashes']}.items():assert digest(p)==h,p
        summary=json.loads((SOURCE/'summary.json').read_text())
        cert=json.loads((SOURCE/'completion-verification.json').read_text())
        assert summary['run_type']=='formal' and summary['check_passed'] and summary['exit_code']==0 and cert['check_passed']
        comparison=json.loads((SOURCE/'results/comparison.json').read_text())
        stats=comparison['statistics']['all_complete'];excluded=set(comparison['coverage']['method_mismatch_turns'])
        assert stats['turns']==1048 and stats['tasks']==100 and len(excluded)==3
        sums=defaultdict(float);task_turns=defaultdict(set);games={}
        with (SOURCE/'results/combined-measurements.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if r['source_request_id'] in excluded:continue
                sums[r['task_id'],r['condition'],r['method']]+=r['decode_seconds']
                task_turns[r['task_id']].add(r['source_request_id']);games[r['task_id']]=r['game']
        tasks=sorted(task_turns);assert len(tasks)==100 and sum(map(len,task_turns.values()))==1048
        points=[];above={};effect_rows=[]
        for method in METHODS:
            for t in tasks:
                x=sums[t,'with_image','ar']/sums[t,'with_image',method]
                y=sums[t,'text_only','ar']/sums[t,'text_only',method]
                points.append(dict(task_id=t,game=games[t],turns=len(task_turns[t]),method=method,
                                   with_image=x,text_only=y,text_over_image=y/x))
            above[method]=sum(p['text_only']>p['with_image'] for p in points if p['method']==method)
            image=sum(sums[t,'with_image','ar'] for t in tasks)/sum(sums[t,'with_image',method] for t in tasks)
            text=sum(sums[t,'text_only','ar'] for t in tasks)/sum(sums[t,'text_only',method] for t in tasks)
            assert np.isclose(text/image,stats['metrics']['text_vs_image'][method]['decode_speedup_ratio'],rtol=1e-12)
            for metric in ('decode_speedup_ratio','accepted_length_ratio'):
                v=stats['bootstrap']['methods'][method][metric]
                assert np.isclose(v['point'],stats['metrics']['text_vs_image'][method][metric],rtol=1e-12)
                effect_rows.append(dict(method=method,metric=metric,ratio=v['point'],ci95=v['ci95'],gain_percent=(v['point']-1)*100))
        res=directory(out/'results','# Plot data\n\n[plot-data.json](plot-data.json) freezes plotted effects, confidence intervals and task counts. [task-points.csv](task-points.csv) contains all 200 method-task points. [aggregate-effects.csv](aggregate-effects.csv) contains the four ratio estimates and intervals. [caption.txt](caption.txt) documents the cohort and limitations.\n')
        figdir=directory(out/'figures','# Two-panel figure\n\n[PDF](pilot1-image-ablation-1x2.pdf) is the vector export; [PNG](pilot1-image-ablation-1x2.png) is the preview. The left panel combines speedup and accepted length as dimensionless text/image ratios. The right panel overlays every task pair for both methods.\n')
        write(res/'plot-data.json',dict(cohort='all_complete',tasks=100,turns=1048,excluded_turns=sorted(excluded),
            effects=effect_rows,tasks_text_higher=above,bootstrap=stats['bootstrap'],absolute_metrics=stats['metrics']),exclusive=True)
        with (res/'task-points.csv').open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
        with (res/'aggregate-effects.csv').open('x') as f:
            fields=['method','metric','ratio','ci95_low','ci95_high','gain_percent'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for r in effect_rows:w.writerow({k:v for k,v in r.items() if k!='ci95'}|dict(ci95_low=r['ci95'][0],ci95_high=r['ci95'][1]))
        caption=('Figure: Speculative decoding with and without images on frozen BALROG histories. '
            '(a) Ratios of aggregate text-only to with-image decode speedup and mean accepted draft length '
            '(excluding the root token); the dashed line at one denotes no difference. Points show ratios of '
            'sums; intervals are 95% paired task-bootstrap intervals with fixed game strata (10,000 draws). '
            '(b) Each point is one task, comparing its decode speedup relative to the corresponding AR baseline '
            'under both conditions. Above the diagonal means text-only has higher SD speedup. '
            'All 100 tasks and 1,048 comparable turns are included, including repetition-stop and length-limit '
            'responses; three method-mismatch turns are excluded symmetrically. Input lengths and output '
            'distributions differ after image removal. Hardware reassignment is recorded in the source run; '
            'task-bootstrap intervals do not cover systematic hardware/time effects. This is frozen replay, '
            'not a closed-loop text-only Agent success evaluation.\n')
        (res/'caption.txt').write_text(caption)
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
            'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42,
            'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8})
        fig,axes=plt.subplots(1,2,figsize=(10.6,4.15),gridspec_kw={'width_ratios':[1,1.05]})
        fig.subplots_adjust(left=.095,right=.98,bottom=.20,top=.89,wspace=.32)
        ax=axes[0]
        ax.axvline(1,color='#747474',ls=(0,(4,3)),lw=1,zorder=1)
        offsets={'decode_speedup_ratio':.14,'accepted_length_ratio':-.14}
        markers={'decode_speedup_ratio':'o','accepted_length_ratio':'s'}
        for bi,m in enumerate(METHODS):
            for r in (r for r in effect_rows if r['method']==m):
                y=1-bi+offsets[r['metric']];x=r['ratio'];lo,hi=r['ci95']
                ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=markers[r['metric']],ms=7,
                    color=COLORS[m],ecolor=COLORS[m],elinewidth=1.6,capsize=3,capthick=1.1,zorder=4)
                ax.text(hi+.012,y,f"+{r['gain_percent']:.1f}%",va='center',ha='left',fontsize=10,color=COLORS[m],fontweight='semibold')
        ax.set_yticks([1,0],['EAGLE-3','DFlash']);ax.set_ylim(-.55,1.65);ax.set_xlim(.975,1.39)
        ax.set_xticks([1,1.1,1.2,1.3],['1.00','1.10','1.20','1.30'])
        ax.set_xlabel('Text-only / with-image ratio');ax.grid(axis='x',alpha=.16,lw=.7);ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
        handles=[Line2D([],[],color='#333333',marker='o',lw=0,label='Decode speedup',ms=6),
                 Line2D([],[],color='#333333',marker='s',lw=0,label='Accepted draft length',ms=6)]
        ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,1.01),frameon=False,fontsize=8.8,handletextpad=.4,labelspacing=.5)
        ax.text(1,-.43,'No difference',ha='center',fontsize=8,color='#666666')
        ax=axes[1]
        all_values=[p[k] for p in points for k in ('with_image','text_only')]
        lo=max(0,np.floor((min(all_values)-.12)*2)/2);hi=np.ceil((max(all_values)+.12)*2)/2
        ax.plot([lo,hi],[lo,hi],color='#777777',ls=(0,(4,3)),lw=1,zorder=1)
        for m,marker in zip(METHODS,('o','^')):
            group=[p for p in points if p['method']==m]
            ax.scatter([p['with_image'] for p in group],[p['text_only'] for p in group],
                color=COLORS[m],marker=marker,s=25,alpha=.67,linewidth=.3,edgecolors='white',label=LABELS[m],zorder=3)
        ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('With-image speedup (×)');ax.set_ylabel('Text-only speedup (×)')
        ax.xaxis.set_major_locator(MultipleLocator(.5));ax.yaxis.set_major_locator(MultipleLocator(.5))
        ax.grid(alpha=.13,lw=.7);ax.legend(loc='upper left',frameon=False,fontsize=9,handletextpad=.3,labelspacing=.4)
        ax.text(.97,.055,f"Text-only higher\nEAGLE-3: {above['eagle3']}/100 tasks\nDFlash: {above['dflash']}/100 tasks",transform=ax.transAxes,
                ha='right',va='bottom',fontsize=8.6,linespacing=1.4,
                bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#dddddd',alpha=.94))
        titles=panel_titles_below(fig,axes,['(a) Aggregate effects of removing images','(b) Per-task decode speedup'],fontweight='semibold',fontsize=11)
        renderer=fig.canvas.get_renderer();footer_top=min(fig.transFigure.inverted().transform_bbox(t.get_window_extent(renderer)).y0 for t in titles)
        fig.text(.5,footer_top-.02,'100 tasks · 1,048 paired turns · All stopping types included',ha='center',va='top',fontsize=9,color='#555555')
        artifacts=[]
        for ext in ('pdf', 'png'):
            path=figdir/('pilot1-image-ablation-1x2.'+ext);fig.savefig(path,dpi=240,facecolor='white',bbox_inches='tight');artifacts.append(str(path))
        plt.close(fig)
        result.update(source_tasks=100,source_turns=1048,source_responses=6288,tasks_text_higher=above,
            aggregate_effects=effect_rows,figure_paths=artifacts,plot_data=str(res/'plot-data.json'),new_model_calls=0)
        append_once(out/'README.md','[Figures](figures/README.md) provide PDF/PNG exports. [Plot data and caption](results/README.md) trace every plotted point and interval to the completed formal run. This is analysis only; no new inference.')
        code=0
    except BaseException as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',analysis_only=True,
        state='completed' if code==0 else 'failed',check_passed=code==0,exit_code=code,error=error,
        finished_at=now(),logs=run['logs'],**result))
    print(json.dumps(dict(run_dir=str(out),exit_code=code,figures=result.get('figure_paths',[]))),flush=True)
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','execute']);parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:raise SystemExit(execute(args.run_dir))
