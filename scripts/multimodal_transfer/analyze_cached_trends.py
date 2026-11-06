#!/usr/bin/env python3
"""Trajectory-position trends in the completed cached BALROG replay; no inference."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal
from scripts.multimodal_transfer.stage2_history import METHODS, COUNT_KEYS, aggregate

SOURCE = ROOT/'outputs/experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9'
SEED, REPLICATES = 20261103, 5000
FIELDS = ('output_tokens', 'decode_seconds', 'prefill_seconds', 'model_seconds',
          'accepted_committed', 'verification_cycle_count', 'cycle_count',
          'input_tokens', 'image_count', 'visual_tokens', 'requests')
TURN_BINS = [(i, i+8) for i in range(0, 64, 8)]
CONTEXT_EDGES = (0, 2048, 4096, 8192, 12288, 16384, 32768)


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with path.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader(); writer.writerows(rows)


def vector(rows):
    import numpy as np
    return np.array([len(rows) if key == 'requests' else math.fsum(row[key] for row in rows) for key in FIELDS])


def metrics(values):
    """Last dimensions are method and additive field; ratios use cumulative sums."""
    import numpy as np
    f = {key: values[..., i] for i, key in enumerate(FIELDS)}
    def divide(a, b):
        return np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan), where=b != 0)
    return dict(decode_tokens_per_second=divide(f['output_tokens'], f['decode_seconds']),
        mean_accepted_length=divide(f['accepted_committed'], f['verification_cycle_count']),
        mean_committed_length=divide(f['output_tokens'], f['cycle_count']),
        cycle_milliseconds=1000*divide(f['decode_seconds'], f['cycle_count']),
        decode_speedup_vs_ar=divide(f['decode_seconds'][..., :1], f['decode_seconds']),
        model_speedup_vs_ar=divide(f['model_seconds'][..., :1], f['model_seconds']),
        mean_input_tokens=divide(f['input_tokens'], f['requests']),
        mean_image_count=divide(f['image_count'], f['requests']),
        mean_output_tokens=divide(f['output_tokens'], f['requests']))


def bootstrap(totals, games, seed=SEED):
    import numpy as np
    rng = np.random.default_rng(seed)
    weights = np.zeros((REPLICATES, len(games)), dtype=np.int16)
    for game in sorted(set(games)):
        indices = np.array([i for i, g in enumerate(games) if g == game])
        draws = rng.choice(indices, size=(REPLICATES, len(indices)), replace=True)
        np.add.at(weights, (np.repeat(np.arange(REPLICATES), len(indices)), draws.ravel()), 1)
    samples = (weights @ totals.reshape(len(games), -1)).reshape((REPLICATES, *totals.shape[1:]))
    return metrics(samples)


def records_from_bins(rows, bins, field, cohort, task_ids=None, boot=None):
    import numpy as np
    records = []
    for index, (lo, hi) in enumerate(bins):
        selected = [r for r in rows if lo <= r[field] < hi and (task_ids is None or r['task_id'] in task_ids)]
        if not selected:
            continue
        totals = np.stack([vector([r for r in selected if r['method'] == m]) for m in METHODS])
        values = metrics(totals)
        for mi, method in enumerate(METHODS):
            sub = [r for r in selected if r['method'] == method]
            item = dict(cohort=cohort, axis=field, bin_index=index, lower_inclusive=lo, upper_exclusive=hi,
                method=method, tasks=len({r['task_id'] for r in sub}), responses=len(sub),
                source_success_tasks=len({r['task_id'] for r in sub if r['source_success']}))
            item.update({key: float(v[mi]) if np.isfinite(v[mi]) else None for key, v in values.items()})
            if boot:
                for key in ('decode_tokens_per_second', 'mean_accepted_length', 'cycle_milliseconds', 'decode_speedup_vs_ar'):
                    draws = boot[key][:, index, mi]
                    if np.isfinite(draws).all():
                        item[key+'_ci95_low'], item[key+'_ci95_high'] = map(float, np.quantile(draws, [.025, .975]))
            records.append(item)
    return records


def change_summary(totals, boot, early, late):
    import numpy as np
    pooled, by_task = metrics(totals.sum(axis=0)), metrics(totals)
    result = {}
    for mi, method in enumerate(METHODS):
        result[method] = {}
        for key in ('decode_tokens_per_second', 'mean_accepted_length', 'cycle_milliseconds', 'decode_speedup_vs_ar'):
            before, after = pooled[key][early, mi], pooled[key][late, mi]
            if not np.isfinite(before):
                continue
            draws = 100*(boot[key][:, late, mi]/boot[key][:, early, mi]-1)
            task_delta = by_task[key][:, late, mi]-by_task[key][:, early, mi]
            result[method][key] = dict(early=float(before), late=float(after),
                change_percent=float(100*(after/before-1)), ci95_change_percent=np.quantile(draws, [.025,.975]).tolist(),
                tasks_decreasing=int((task_delta < 0).sum()), tasks_increasing=int((task_delta > 0).sum()),
                tasks_equal=int((task_delta == 0).sum()))
    return result


def same_output_check(cells, long_ids, games, early):
    import numpy as np
    paired = defaultdict(list)
    for task in long_ids:
        for offset in range(8):
            a, b = cells[task, early+offset, 'hivis'], cells[task, 56+offset, 'hivis']
            if a['output_token_ids'] == b['output_token_ids'] and a['stop_reason'] == b['stop_reason']:
                paired[task].append((early+offset, 56+offset))
    ids = sorted(paired)
    totals = np.zeros((len(ids), 2, len(METHODS), len(FIELDS)))
    for ti, task in enumerate(ids):
        for phase in (0, 1):
            for mi, method in enumerate(METHODS):
                totals[ti, phase, mi] = vector([cells[task, pair[phase], method] for pair in paired[task]])
    boot = bootstrap(totals, [games[t] for t in ids], SEED+early+1)
    return dict(early_turns_1based=[early+1, early+8], late_turns_1based=[57,64],
        matched_reply_pairs=sum(map(len, paired.values())), tasks=len(ids),
        changes=change_summary(totals, boot, 0, 1),
        scope='Conditional exact-output subset; whole task clusters resampled, not independent reply pairs.')


def plot(out, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.labelsize':10,
        'axes.linewidth':.7, 'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white'})
    colors = {'ar':'#606C80', 'hivis':'#237EAB', 'hivis_vskip':'#D68A41'}
    names = {'ar':'AR', 'hivis':'HiViS', 'hivis_vskip':'HiViS + ViSkip'}
    panels = [('decode_tokens_per_second','Tokens / second','(a) Decode throughput', METHODS),
              ('mean_accepted_length','Accepted tokens / verification','(b) Accepted draft length', METHODS[1:]),
              ('cycle_milliseconds','Milliseconds / SD cycle','(c) Cost per speculative cycle', METHODS[1:]),
              ('decode_speedup_vs_ar','Speedup over AR','(d) Relative decode speedup', METHODS[1:])]
    fig, axes = plt.subplots(2, 2, figsize=(10.8,7.7))
    handles, labels = [], []
    for ax, (key, ylabel, subtitle, methods) in zip(axes.flat, panels):
        for method in methods:
            series = sorted([r for r in records if r['cohort']=='fixed_64_turns' and r['method']==method], key=lambda r:r['bin_index'])
            x = np.array([(r['lower_inclusive']+r['upper_exclusive']+1)/2 for r in series])
            y = np.array([r[key] for r in series])
            if method != 'hivis_vskip':
                ax.fill_between(x, [r[key+'_ci95_low'] for r in series], [r[key+'_ci95_high'] for r in series],
                                color=colors[method], alpha=.13, linewidth=0)
            line, = ax.plot(x,y, color=colors[method], linewidth=2,
                linestyle='--' if method=='hivis_vskip' else '-', marker='s' if method=='hivis_vskip' else 'o',
                markersize=4, markerfacecolor='white' if method=='hivis_vskip' else colors[method], label=names[method])
            if names[method] not in labels: handles.append(line);labels.append(names[method])
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#ABB3BE')
        ax.grid(axis='y', color='#D9DEE5', linewidth=.65, alpha=.7)
        ax.set_axisbelow(True);ax.set_ylabel(ylabel);ax.set_xlabel('Agent turn')
        ax.set_xticks(np.arange(4.5,65,8), [f'{i+1}–{i+8}' for i in range(0,64,8)], rotation=25, ha='right')
        ax.text(.5,-.40,subtitle,transform=ax.transAxes,ha='center',fontsize=11)
        ax.margins(x=.035)
        if key=='decode_speedup_vs_ar': ax.set_ylim(1.5,2.7)
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01))
    fig.subplots_adjust(left=.09,right=.985,top=.93,bottom=.15,wspace=.28,hspace=.82)
    directory(out/'figures', '# Cached trajectory trends\n\nNo subdirectories. [PNG](cached-trajectory-trends.png), [PDF](cached-trajectory-trends.pdf), [SVG](cached-trajectory-trends.svg) show the same fixed 72 trajectories at every turn bin. All 72 are source failures; success trajectories end by turn13. Bands are stratified task-bootstrap 95% intervals for AR/HiViS; ViSkip intervals are in CSV and omitted from shading because of overlap. Captions below each panel; all-input/all-outcome tables remain in results/.\n')
    for ext in ('png','pdf','svg'):
        fig.savefig(out/'figures'/('cached-trajectory-trends.'+ext), dpi=220, bbox_inches='tight')
    plt.close(fig)


def execute(out):
    import numpy as np
    run = read(out/'run.json')
    code, error, result = 1, None, {}
    try:
        for path, sha in run['input_hashes'].items(): assert digest(path)==sha,path
        source_summary, source_run = read(SOURCE/'summary.json'), read(SOURCE/'run.json')
        assert source_summary['check_passed'] and source_summary['exit_code']==0 and source_summary['run_type']=='formal'
        assert 'exit_code=0' in Path(source_run['logs']['status']).read_text()
        files = sorted((SOURCE/'results').glob('group?-measurements.jsonl'))
        file_rows = [[json.loads(line) for line in p.open()] for p in files]
        rows = [r for sub in file_rows for r in sub]
        assert len(rows)==14202
        cells = {(r['task_id'],r['turn'],r['method']):r for r in rows}
        assert len(cells)==14202
        for r in rows:
            ref=cells[r['task_id'],r['turn'],'ar']
            for key in ('comparison_fingerprint','output_token_ids','stop_reason','input_tokens','lane'):
                assert r[key]==ref[key],key
        for method in METHODS:
            actual=aggregate([r for r in rows if r['method']==method]);expected=source_summary['metrics']['full_history'][method]
            assert actual['decode_counts']==expected['decode_counts']
            for key,value in actual['timing_seconds'].items():assert math.isclose(value,expected['timing_seconds'][key],rel_tol=1e-12)
        tasks=defaultdict(list)
        for r in rows:
            if r['method']=='ar':tasks[r['task_id']].append(r)
        assert len(tasks)==100
        for rs in tasks.values(): assert sorted(r['turn'] for r in rs)==list(range(len(rs)))
        long_ids=sorted(t for t,rs in tasks.items() if len(rs)==64)
        assert len(long_ids)==72 and all(not tasks[t][0]['source_success'] for t in long_ids)
        games={t:rs[0]['game'] for t,rs in tasks.items()}
        totals=np.zeros((len(long_ids),8,len(METHODS),len(FIELDS)))
        for ti,t in enumerate(long_ids):
            for bi,(lo,hi) in enumerate(TURN_BINS):
                for mi,m in enumerate(METHODS):totals[ti,bi,mi]=vector([cells[t,turn,m] for turn in range(lo,hi)])
        boot=bootstrap(totals,[games[t] for t in long_ids])
        turn_rows=records_from_bins(rows,TURN_BINS,'turn','all_available')
        turn_rows+=records_from_bins(rows,TURN_BINS,'turn','fixed_64_turns',set(long_ids),boot)
        context_rows=records_from_bins(rows,list(zip(CONTEXT_EDGES[:-1],CONTEXT_EDGES[1:])),'input_tokens','all_available')
        resets=[]
        for sequence in file_rows:
            for a,b in zip(sequence,sequence[1:]):
                if a['method']==b['method'] and a['worker_label']==b['worker_label'] and a['task_id']!=b['task_id'] and a['turn']==63 and b['turn']==0:
                    resets.append(dict(method=a['method'],lane=a['lane'],before_task=a['task_id'],after_task=b['task_id'],
                        before_input=a['input_tokens'],after_input=b['input_tokens'],
                        before_ms=1000*a['decode_seconds']/a['cycle_count'],after_ms=1000*b['decode_seconds']/b['cycle_count']))
        reset_summary={m:dict(transitions=len([r for r in resets if r['method']==m]),
            cost_decreases=sum(r['after_ms']<r['before_ms'] for r in resets if r['method']==m),
            median_after_before_ratio=float(np.median([r['after_ms']/r['before_ms'] for r in resets if r['method']==m]))) for m in METHODS}
        per_task=[]
        derived=metrics(totals)
        for ti,t in enumerate(long_ids):
            for bi,(lo,hi) in enumerate(TURN_BINS):
                for mi,m in enumerate(METHODS):
                    per_task.append(dict(task_id=t,game=games[t],method=m,turn_start=lo+1,turn_end=hi,
                        **{k:float(v[ti,bi,mi]) if np.isfinite(v[ti,bi,mi]) else None for k,v in derived.items()}))
        result=dict(source_run=str(SOURCE),measured_responses=len(rows),tasks=len(tasks),
            trajectory_length_counts=dict(sorted(Counter(len(rs) for rs in tasks.values()).items())),
            fixed_cohort=dict(tasks=len(long_ids),source_successes=0,source_failures=len(long_ids),
                responses_per_method=len(long_ids)*64,task_ids=long_ids,game_counts=dict(Counter(games[t] for t in long_ids))),
            turn_bins=turn_rows,context_bins=context_rows,
            early_late=change_summary(totals,boot,0,7),turns9_16_vs57_64=change_summary(totals,boot,1,7),
            same_output_early_late=same_output_check(cells,long_ids,games,0),
            same_output_turns9_16_vs57_64=same_output_check(cells,long_ids,games,8),
            worker_task_reset_checks=reset_summary,statistics=run['statistics'],limitations=run['limitations'])
        directory(out/'results','# Cached trend data\n\nNo subdirectories. [trends.json](trends.json) contains intervals, matched-output and task-reset checks. [turn-bins.csv](turn-bins.csv) retains all100 available observations and fixed72 separately; [context-bins.csv](context-bins.csv) stratifies all observations by input length; [task-bins.csv](task-bins.csv) contains whole-task inputs to paired uncertainty calculations; [task-resets.csv](task-resets.csv) checks chronological resets within workers.\n')
        for name,records in [('turn-bins',turn_rows),('context-bins',context_rows),('task-bins',per_task),('task-resets',resets)]:
            write_csv(out/'results'/(name+'.csv'),records)
        write(out/'results/trends.json',result,exclusive=True)
        plot(out,turn_rows)
        append_once(out/'README.md','[Results](results/README.md): complete descriptive tables and paired sensitivity checks. [Figures](figures/README.md): fixed-cohort curves and interpretation. [Source](analysis-source.py): archived calculation.')
        code=0
    except Exception as exc:
        error=dict(type=type(exc).__name__,message=str(exc));traceback.print_exc()
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        check_passed=code==0,exit_code=code,finished_at=now(),logs=run['logs'],error=error,
        results_path=str(out/'results/trends.json'),**result))
    return code


def prepare():
    out,run=archive('formal','pilot2-cached-trajectory-trends','profile')
    files=[SOURCE/'run.json',SOURCE/'summary.json',*sorted((SOURCE/'results').glob('group?-measurements.jsonl')),
           Path(__file__).resolve(),ROOT/'scripts/multimodal_transfer/stage2_history.py']
    shutil.copyfile(__file__,out/'analysis-source.py')
    run.update(purpose='Analyze cached full-history decode performance versus agent turn and input length, with fixed-cohort and identical-output sensitivity checks.',
        analysis_only=True,source_runs=[str(SOURCE)],input_hashes={str(p):digest(p) for p in files},
        budget=dict(gpu_count=0,new_model_calls=0,bootstrap_replicates=REPLICATES,wall_clock_limit=None),
        statistics=dict(seed=SEED,replicates=REPLICATES,ci='95% percentile task bootstrap, stratified by game; same task weights across turns and methods',
            main_windows='Non-overlapping turns1-8,...,57-64; main change1-8 to57-64, additional descriptive9-16 to57-64.',
            selection='All100 trajectories retained in available-turn/context tables. Fixed72 reaching64 turns avoids task attrition within curves; all72 are source failures.',
            identical_output='Pair matching within each task and window offset; resample whole matched tasks.'),
        acceptance='Reproduce completed source aggregates, pair methods on identical requests, retain all original outcomes, archive figures and all data.',
        limitations=['Exploratory descriptive analysis, not a randomized isolation of context length, image accumulation, draft position or cache policy.',
            'All72 long trajectories are source failures; 28 successful trajectories end at or before turn13, so long-run trends do not describe successful tasks.',
            'No per-response wall-clock timestamp or GPU utilization/frequency time series was recorded. Worker ordering/reset checks cannot completely exclude load drift.',
            'Task bootstrap reflects task variation, not repeated performance measurements; one measurement per input/method.',
            'Cycle milliseconds = total decode time / cycles, including draft initialization and cache work; not isolated target verification latency.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',Path(__file__).resolve(),'execute','--run-dir',out])
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True)
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','execute'])
    p.add_argument('--run-dir',type=Path)
    a=p.parse_args()
    raise SystemExit(prepare() if a.action=='prepare' else execute(a.run_dir))
