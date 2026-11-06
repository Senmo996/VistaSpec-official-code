#!/usr/bin/env python3
"""Add completed Sokoban100 to the archived three-benchmark HiViS figure."""
import argparse
from copy import deepcopy
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal
from scripts.multimodal_transfer.analyze_cycle_progress import read, FIELDS, SEED
from scripts.multimodal_transfer.analyze_cycle_progress_current import checked

BASE = ROOT/'outputs/experiments/formal/multimodal-agent-transfer'
PREVIOUS = BASE/'20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd'
SOKOBAN = BASE/'20261104-093039-sokoban-continue-allow-differences-87eb85'
COHORTS = ['balrog100', 'sokoban100', 'scienceqa100', 'ai2d100']
MODES = ['all_cycles', 'omit_each_reply_terminal']


def plot(out, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.labelsize':10.5,
        'axes.linewidth':.8, 'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white'})
    fig, ax = plt.subplots(figsize=(7.2,4.6))
    styles = [('balrog100','#247BA0','o','BALROG (100 failed trajectories)'),
        ('sokoban100','#7865AB','^','Sokoban (100 failed trajectories)'),
        ('scienceqa100','#D17A32','s','ScienceQA (100 questions)'),
        ('ai2d100','#32966F','D','AI2D (100 questions)')]
    for cohort, color, marker, label in styles:
        bins = results[cohort]['omit_each_reply_terminal']['bins']
        x = [b['start_percent']+5 for b in bins]
        ax.fill_between(x, [b['ci95_low'] for b in bins], [b['ci95_high'] for b in bins],
            color=color, alpha=.12, linewidth=0, zorder=1)
        ax.plot(x, [b['acceptance_percent'] for b in bins], color=color, linewidth=2.1,
            marker=marker, markersize=4.5, markeredgecolor='white', markeredgewidth=.55, label=label, zorder=3)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#8D98A4')
    ax.grid(axis='y', color='#CBD2D9', linewidth=.65, alpha=.65); ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=3.5, color='#8D98A4')
    ax.set(xlim=(0,100), ylim=(45,100), xticks=[0,20,40,60,80,100], yticks=[50,60,70,80,90,100])
    ax.set_xlabel('Speculative-cycle progress within a task (%)', labelpad=8)
    ax.set_ylabel('Committed draft acceptance (%)', labelpad=8)
    ax.text(.5,-.29,'Excluding each reply’s final cycle',transform=ax.transAxes,ha='center',fontsize=10.5)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False,
        fontsize=9.1, bbox_to_anchor=(.53,1.0), labelspacing=.65, handlelength=2.3, columnspacing=1.8)
    fig.subplots_adjust(left=.105, right=.985, top=.81, bottom=.23)
    for ext in ['png','pdf','svg']:
        fig.savefig(out/'figures'/('cycle-progress.'+ext), dpi=260, bbox_inches='tight')
    plt.close(fig)


def execute(out):
    import numpy as np
    run = read(out/'run.json'); code = 1; error = None; metrics = {}
    try:
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha: raise ValueError('Frozen plot input changed: '+path)
        checked(PREVIOUS); checked(SOKOBAN)
        original = read(PREVIOUS/'results/trends.json'); results = deepcopy(original)
        results['sokoban100'] = read(SOKOBAN/'results/cycle-progress.json')
        counts = read(PREVIOUS/'results/task-counts.json')
        for mode, data in read(SOKOBAN/'results/cycle-counts.json').items():
            counts['sokoban100/'+mode] = dict(**data, fields=FIELDS, clusters=data['task_ids'], strata=['sokoban']*100)
        tables = []
        for cohort in COHORTS:
            for mode in MODES:
                result = results[cohort][mode]; c = counts[cohort+'/'+mode]; a = np.array(c['counts'])
                if a.shape != (100,10,5) or len(set(c['task_ids'])) != 100 or result['task_count'] != 100:
                    raise ValueError('Expected complete100-task cohort')
                total = a.sum(0)
                for i,b in enumerate(result['bins']):
                    if not np.isclose(100*total[i,0]/total[i,1],b['acceptance_percent'],rtol=0,atol=1e-10):
                        raise ValueError('Stored acceptance does not match additive counts')
                    if int(total[i,3]) != b['cycles'] or int((a[:,i,1]>0).sum()) != b['tasks']:
                        raise ValueError('Cycle/coverage count differs')
                    if not 0 <= b['ci95_low'] <= b['ci95_high'] <= 100:
                        raise ValueError('Invalid confidence interval')
                    tables.append(dict(cohort=cohort, mode=mode, **b))
                if int(total[:,3].sum()) != result['total_cycles']: raise ValueError('Cycle total differs')
        if any(results[k] != v for k,v in original.items()): raise ValueError('Original curves changed')
        if results['sokoban100'] != read(SOKOBAN/'summary.json')['cycle_progress']:
            raise ValueError('Sokoban differs from accepted formal summary')
        raw_cycles = sum(results[c]['all_cycles']['total_cycles'] for c in COHORTS)
        shown_cycles = sum(results[c]['omit_each_reply_terminal']['total_cycles'] for c in COHORTS)
        if (raw_cycles, shown_cycles) != (249279,236409) or raw_cycles-shown_cycles != 12870:
            raise ValueError('Not exactly one terminal cycle excluded per source reply')
        write(out/'results/trends.json',results,exclusive=True)
        write(out/'results/task-counts.json',counts,exclusive=True)
        with (out/'results/bins.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(tables[0])); writer.writeheader(); writer.writerows(tables)
        audit = dict(original_three_curves_and_intervals_unchanged=True, sokoban_equals_formal_summary=True,
            task_count=400, source_hivis_replies=12870, raw_cycles=raw_cycles, displayed_cycles=shown_cycles,
            old_source=str(PREVIOUS), added_source=str(SOKOBAN), retained_sokoban_output_differences=4)
        write(out/'results/input-audit.json',audit,exclusive=True)
        plot(out,results)
        for ext in ['png','pdf','svg']:
            if not (out/'figures'/('cycle-progress.'+ext)).stat().st_size: raise ValueError('Empty figure')
        metrics = {c:results[c]['omit_each_reply_terminal'] for c in COHORTS}; code = 0
    except Exception as exc:
        traceback.print_exc(); error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        exit_code=code,check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,new_model_calls=0,
        completed_tasks=400 if code==0 else None,source_responses=12870 if code==0 else None,metrics=metrics,
        raw_results=str(out/'results'),figures=str(out/'figures'),statistics=run['statistics']))
    return code


def prepare():
    out,run=archive('formal','pilot2-cycle-progress-four-benchmarks','profile')
    directory(out/'results','# Four-benchmark plot data\n\nNo subdirectories. [trends.json](trends.json) and [bins.csv](bins.csv) preserve both cycle inclusion conditions. [task-counts.json](task-counts.json) contains additive bootstrap inputs and source clusters. [input-audit.json](input-audit.json) verifies original curves unchanged and all400tasks covered. Future tabular exports belong here.')
    directory(out/'figures','# Four-benchmark cycle progress\n\n[PNG](cycle-progress.png), [PDF](cycle-progress.pdf), [SVG](cycle-progress.svg): HiViS on BALROG100 and Sokoban100 failed trajectories, ScienceQA100 and AI2D100 questions. Each reply final cycle is excluded before per-task normalization. Shading retains the existing95% cluster-bootstrap intervals. No subdirectories; future exports belong here.')
    paths=[Path(__file__).resolve(), ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py',
        ROOT/'scripts/multimodal_transfer/analyze_cycle_progress_current.py',PREVIOUS/'results/trends.json',
        PREVIOUS/'results/task-counts.json',SOKOBAN/'results/cycle-progress.json',SOKOBAN/'results/cycle-counts.json']
    for source in [PREVIOUS,SOKOBAN]:
        paths.extend([source/'run.json',source/'summary.json',Path(read(source/'run.json')['logs']['status'])])
    shutil.copyfile(__file__,out/'analysis-source.py')
    run.update(purpose='Add the completed Sokoban100 HiViS curve to the original BALROG100/ScienceQA100/AI2D100 single-panel figure, preserving all previous values and intervals.',
        analysis_only=True,source_runs=[str(PREVIOUS),str(SOKOBAN)],input_hashes={str(p):digest(p) for p in paths},
        code_version=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),seed=SEED,
        budget=dict(gpu_count=0,new_model_calls=0,tasks=400,source_responses=12870,new_bootstrap_draws=0,figure_exports=3),
        statistics=dict(method='hivis',acceptance='Committed draft tokens / selected-path proposed tokens, root excluded.',
            progress='Omit every reply final cycle, concatenate task cycles, normalize midpoint(i+0.5)/N into10deciles; no smoothing.',
            confidence='Reuse accepted5000-resample95% bootstrap intervals, seed20261103; BALROG stratified task clusters, Sokoban whole tasks, static questions shared-image clusters.',
            unchanged='Original three curves and intervals exactly retained; Sokoban equals its complete formal summary.'),
        acceptance='Formal sources exit0; complete100-task counts per benchmark; additive counts verify plotted rates, exactly12870terminal cycles omitted; preserve old curves; export PNG/PDF/SVG and CSV/JSON.',
        limitations=['Agent cohorts are failed trajectories; static benchmarks retain all answers.',
            'Sokoban4AR/HiViSoutput differences are retained as authorized; plotted curve uses HiViS only.',
            'Normalized progress does not match absolute context, output length, image count or environment difficulty; curves do not identify a causal mechanism.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    append_once(out/'README.md','[Figures](figures/README.md) contain the updated single panel; [results](results/README.md) preserve plotted data, source counts and input audit. Original three-benchmark and Sokoban-only figures remain in their source runs.')
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True); return code


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('action',choices=['prepare','execute']);parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args();raise SystemExit(prepare() if args.action=='prepare' else execute(args.run_dir))
