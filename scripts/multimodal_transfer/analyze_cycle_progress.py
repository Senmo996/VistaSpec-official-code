#!/usr/bin/env python3
"""Read-only acceptance curves over normalized task-level speculative-cycle progress."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal

BASE = ROOT / 'outputs/experiments/formal/multimodal-agent-transfer'
SOURCES = {
    'balrog': BASE / '20261102-211634-balrog-hivis-cached-history-100-03b8b9',
    'scienceqa': BASE / '20261028-172637-scienceqa-hivis-balanced-static-100-f9d047',
}
PATTERNS = {'balrog': 'group?-hivis-attempt0.jsonl', 'scienceqa': 'group?-hivis.jsonl'}
FIELDS = ['accepted_committed', 'proposed_path_tokens', 'accepted_verified', 'cycles', 'clipped_cycles']
SEED, REPLICATES = 20261103, 5000


def read(path):
    return json.loads(Path(path).read_text())


def load(name, source, *, selected_tasks=None, expected_tasks=100, expected_responses=None, pattern=None):
    import numpy as np
    run, summary = read(source / 'run.json'), read(source / 'summary.json')
    if summary.get('exit_code') != 0 or not summary.get('check_passed') or 'exit_code=0\n' not in Path(run['logs']['status']).read_text():
        raise ValueError('Source run not accepted')
    tasks, seen = defaultdict(list), set()
    for path in sorted((source / 'results').glob(pattern or PATTERNS[name])):
        for line in path.open():
            record = json.loads(line)
            response = record['response']
            rid = response['request_id']
            if not rid.endswith('/full_history' if name == 'balrog' else '/measured'):
                continue
            if selected_tasks is not None and response.get('request', {}).get('task_id') not in selected_tasks:
                continue
            if rid in seen or response['status'] != 'ok' or response['method'] != 'hivis':
                raise ValueError('Duplicate or invalid measured response')
            seen.add(rid)
            cycles = record['cycles']
            if any(c['proposal_kind'] != 'tree' or c['proposal_count'] <= 0 or c['cycle_index'] != i for i, c in enumerate(cycles)):
                raise ValueError('Expected contiguous speculative verification cycles')
            if [t for c in cycles for t in c['committed_token_ids']] != response['output_token_ids']:
                raise ValueError('Output trace reconstruction failed')
            arr = np.array([[c['accepted_committed'], len(c['proposed_token_ids']), c['accepted_verified'],
                             1, int(c['accepted_committed'] < c['accepted_verified'])] for c in cycles], dtype=float)
            total = arr.sum(axis=0)
            for i, key in enumerate(['accepted_committed', 'proposed_path_token_count', 'accepted_verified', 'verification_cycle_count']):
                if total[i] != response['metrics'][key]:
                    raise ValueError('Raw cycles disagree with response metrics')
            request = response['request']
            tasks[request['task_id']].append((request['turn_id'], arr))
    expected = expected_responses if expected_responses is not None else (4734 if name == 'balrog' else 100)
    if len(tasks) != expected_tasks or len(seen) != expected:
        raise ValueError('Measured cohort differs from completed source')
    for task, responses in tasks.items():
        responses.sort(key=lambda item: item[0])
        if [r[0] for r in responses] != list(range(len(responses))):
            raise ValueError('Incomplete task response history')
    return tasks


def binned(responses, drop_terminal=False):
    import numpy as np
    sequence = np.concatenate([a[:-1] if drop_terminal else a for _, a in responses])
    bins = np.minimum(9, np.floor(10 * (np.arange(len(sequence)) + .5) / len(sequence)).astype(int))
    result = np.zeros((10, len(FIELDS)))
    np.add.at(result, bins, sequence)
    if not np.array_equal(result.sum(axis=0), sequence.sum(axis=0)):
        raise ValueError('Binning lost or duplicated cycle counts')
    return result


def describe(arr, strata, clusters=None):
    import numpy as np
    rng = np.random.default_rng(SEED)
    weights = np.zeros((REPLICATES, len(arr)), dtype=np.int16)
    if clusters is None:
        clusters = list(range(len(arr)))
    membership = {}
    for cluster, stratum in zip(clusters, strata):
        if cluster in membership and membership[cluster] != stratum:
            raise ValueError('A resampling cluster spans multiple strata')
        membership[cluster] = stratum
    for name in sorted(set(strata)):
        indices = np.flatnonzero(np.array(strata) == name)
        unique = list(dict.fromkeys(clusters[i] for i in indices))
        cluster_weights = np.zeros((REPLICATES,len(unique)),dtype=np.int16)
        choices = rng.choice(len(unique), (REPLICATES,len(unique)))
        np.add.at(cluster_weights, (np.repeat(np.arange(REPLICATES),len(unique)),choices.ravel()),1)
        lookup = {cluster:i for i,cluster in enumerate(unique)}
        for i in indices:
            weights[:,i] = cluster_weights[:,lookup[clusters[i]]]
    draws = (weights @ arr.reshape(len(arr), -1)).reshape(REPLICATES, 10, len(FIELDS))
    total = arr.sum(axis=0)
    records = []
    for b in range(10):
        rate = 100 * total[b, 0] / total[b, 1]
        interval = np.quantile(100 * draws[:, b, 0] / draws[:, b, 1], [.025, .975])
        valid = arr[:, b, 1] > 0
        records.append(dict(bin=b, start_percent=b*10, end_percent=(b+1)*10,
            tasks=int(valid.sum()), cycles=int(total[b, 3]), accepted=int(total[b, 0]),
            proposed_path_tokens=int(total[b, 1]), accepted_verified=int(total[b, 2]), clipped_cycles=int(total[b, 4]),
            acceptance_percent=float(rate), ci95_low=float(interval[0]), ci95_high=float(interval[1]),
            equal_task_mean_percent=float((100 * arr[valid, b, 0] / arr[valid, b, 1]).mean()),
            mean_accepted_length=float(total[b, 0]/total[b, 3])))
    early, late = total[:2].sum(axis=0), total[-2:].sum(axis=0)
    early_draw, late_draw = draws[:, :2].sum(axis=1), draws[:, -2:].sum(axis=1)
    delta = 100*(late_draw[:, 0]/late_draw[:, 1]-early_draw[:, 0]/early_draw[:, 1])
    return dict(bins=records, early20_percent=float(100*early[0]/early[1]),
        late20_percent=float(100*late[0]/late[1]), delta_percentage_points=float(100*(late[0]/late[1]-early[0]/early[1])),
        delta_ci95=np.quantile(delta, [.025, .975]).tolist(),
        total_cycles=int(total[:, 3].sum()), task_count=len(arr),resampling_clusters=len(set(clusters)))


def plot(out, results, terminal_only=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    if terminal_only:
        fig, ax = plt.subplots(figsize=(6.3, 4.6))
        axes = [ax]
        panels = [('omit_each_reply_terminal', 'Excluding each reply’s final cycle')]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
        panels = [('all_cycles', '(a) All speculative cycles'),
                  ('omit_each_reply_terminal', '(b) Excluding each reply’s final cycle')]
    for ax, (mode, title) in zip(axes, panels):
        for cohort, color, label, style in [('balrog_all100', '#247BA0', 'BALROG: original 100 tasks', '-'),
                ('balrog_failed72', '#247BA0', 'BALROG: 72 long failures', '--'),
                ('scienceqa100', '#D17A32', 'ScienceQA: 100 questions', '-')]:
            rows = results[cohort][mode]['bins']
            x = [r['start_percent']+5 for r in rows]
            y = [r['acceptance_percent'] for r in rows]
            if cohort != 'balrog_failed72':
                ax.fill_between(x, [r['ci95_low'] for r in rows], [r['ci95_high'] for r in rows], color=color, alpha=.12, linewidth=0)
            ax.plot(x, y, color=color, linestyle=style, linewidth=1.8, marker='o' if style == '-' else None,
                    markersize=3.5, label=label)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.22); ax.set_axisbelow(True)
        ax.set_xlim(0,100); ax.set_xticks([0,20,40,60,80,100]); ax.set_ylim(45,100)
        ax.set_xlabel('Speculative-cycle progress within a task (%)')
        ax.text(.5, -.31, title, ha='center', transform=ax.transAxes)
    axes[0].set_ylabel('Committed draft acceptance (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2 if terminal_only else 3, frameon=False, fontsize=9)
    if terminal_only:
        fig.subplots_adjust(top=.82, bottom=.23, left=.12, right=.985)
    else:
        fig.subplots_adjust(top=.84, bottom=.28, left=.075, right=.99, wspace=.13)
    for ext in ['png','pdf','svg']:
        fig.savefig(out/'figures'/('cycle-progress.'+ext), dpi=220, bbox_inches='tight')
    plt.close(fig)


def replot(out):
    run = read(out/'run.json')
    code, error = 1, None
    try:
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen plot input changed: '+path)
        source = Path(run['source_run'])
        source_summary = read(source/'summary.json')
        if source_summary['exit_code'] != 0 or not source_summary['check_passed']:
            raise ValueError('Source analysis incomplete')
        plot(out, read(source/'results/trends.json'), terminal_only=True)
        code = 0
    except Exception as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__, message=str(exc))
    write(out/'summary.json', dict(run_tag=out.name, run_type='formal', state='completed' if code == 0 else 'failed',
        exit_code=code, check_passed=code == 0, finished_at=now(), logs=run['logs'], error=error,
        source_run=run['source_run'], completed_figures=3 if code == 0 else 0, new_model_calls=0,
        statistics='Exact original panel-b values and95% intervals; no statistic recomputation. Omit each reply final cycle symmetrically and renormalize task progress.',
        raw_results=str(source/'results/trends.json'), figures=str(out/'figures')))
    return code


def prepare_replot(source):
    out, run = archive('formal', 'pilot2-cycle-progress-panel-b', 'profile')
    directory(out/'figures', '# Single-panel cycle progress\n\n[PNG](cycle-progress.png), [PDF](cycle-progress.pdf), [SVG](cycle-progress.svg) retain original panel b only, with identical curves,95% intervals and axis ranges. Both datasets exclude the final speculative cycle of each reply before progress normalization. Three original cohorts remain; no new model calls or statistical recalculation. The source analysis and all-cycle figure remain intact, referenced in ../run.json. No subdirectories; future image exports belong here.')
    paths = [source/'results/trends.json', source/'summary.json', Path(__file__).resolve()]
    shutil.copyfile(__file__, out/'analysis-source.py')
    run.update(purpose='Render only original panel b of the normalized cycle-progress figure, as requested.',
        analysis_only=True, source_run=str(source), source_results=str(source/'results/trends.json'),
        input_hashes={str(p):digest(p) for p in paths},
        budget=dict(gpu_count=0,new_model_calls=0,figure_exports=3),
        acceptance='One panel, original three cohorts and95% intervals; frozen source data unchanged; PNG/PDF/SVG exported.')
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'replot','--run-dir',out])
    append_once(out/'README.md', '[Figures](figures/README.md) contain the standalone original panel b; [source snapshot](analysis-source.py) reproduces the rendering.')
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True)
    return code


def execute(out):
    import numpy as np
    run = read(out/'run.json')
    code, error, results = 1, None, {}
    try:
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Analysis source changed: '+path)
        data = {name: load(name, source) for name, source in SOURCES.items()}
        old_run = read(SOURCES['balrog']/'run.json')
        manifest = read(old_run['manifest'])
        game = {t['task_id']: t['game'] for t in manifest['tasks']}
        failed = {t['task_id'] for t in manifest['tasks'] if not t['source_success'] and t['turns'] == 64}
        if len(failed) != 72:
            raise ValueError('Fixed long-failure cohort changed')
        cohorts = {'balrog_all100': data['balrog'], 'balrog_failed72': {k:v for k,v in data['balrog'].items() if k in failed},
                   'scienceqa100': data['scienceqa']}
        csv_rows, all_totals = [], {}
        for name, tasks in cohorts.items():
            ids = sorted(tasks); strata = [game[t] if name.startswith('balrog') else 'scienceqa' for t in ids]
            results[name] = {}
            for mode, drop in [('all_cycles',False),('omit_each_reply_terminal',True)]:
                array = np.stack([binned(tasks[t],drop) for t in ids])
                all_totals[name+'/'+mode] = dict(task_ids=ids, fields=FIELDS, counts=array.tolist())
                result = describe(array,strata)
                results[name][mode] = result
                csv_rows.extend(dict(cohort=name, mode=mode, **r) for r in result['bins'])
        write(out/'results/trends.json', results, exclusive=True)
        write(out/'results/task-counts.json', all_totals, exclusive=True)
        with (out/'results/bins.csv').open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
        plot(out,results)
        code=0
    except Exception as exc:
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json',dict(run_tag=out.name,run_type='formal',state='completed' if code==0 else 'failed',
        exit_code=code,check_passed=code==0,finished_at=now(),logs=run['logs'],error=error,
        completed_tasks=200 if code==0 else None, measured_source_responses=4834 if code==0 else None,
        methods=['hivis'],new_model_calls=0,results=results,
        statistics=run['statistics'],raw_results=str(out/'results/trends.json')))
    return code


def prepare():
    out,run=archive('formal','pilot2-normalized-cycle-progress','profile')
    directory(out/'results','# Cycle-progress statistics\n\nNo subdirectories. trends.json and bins.csv summarize trajectory-level deciles. task-counts.json contains additive counts by task and bin for reproducibility. Sources remain read-only; no ongoing extension results are included.')
    directory(out/'figures','# Normalized cycle progress\n\ncycle-progress.png/pdf/svg show HiViS acceptance on completed original100 BALROG tasks (including28 successes) and100 ScienceQA questions. Dashed line restricts BALROG to72 failed64-turn tasks. Left includes all cycles. Right symmetrically omits the final verification cycle of every reply, then renormalizes task progress. Bands:5000 task-bootstrap95% intervals, stratified by game for BALROG. Missing decile contributions from very short tasks are reported in results/bins.csv. Progress is relative, not equal absolute context length.')
    paths=[Path(__file__).resolve(),ROOT/'sdbench/metrics.py']
    for name,source in SOURCES.items():
        paths.extend([source/'run.json',source/'summary.json',*sorted((source/'results').glob(PATTERNS[name]))])
    paths.append(Path(read(SOURCES['balrog']/'run.json')['manifest']))
    shutil.copyfile(__file__,out/'analysis-source.py')
    run.update(purpose='Check whether HiViS acceptance decreases over normalized task-level speculative progress in BALROG versus ScienceQA, including uniform terminal-cycle sensitivity.',
        question='Does BALROG show sustained within-task degradation that is absent in the static ScienceQA control?',
        source_runs={k:str(v) for k,v in SOURCES.items()},analysis_only=True,
        input_hashes={str(p):digest(p) for p in paths},
        budget=dict(gpu_count=0,new_model_calls=0,source_tasks=200,source_responses=4834,bootstrap_replicates=REPLICATES),
        statistics=dict(axis='Concatenate verification cycles across each task in agent-turn order; assign midpoint (i+0.5)/N to deciles. ScienceQA is one reply per task.',
            acceptance='Sum accepted_committed / sum length(proposed_token_ids) on selected verified paths; root excluded. Also retain accepted_verified and accepted length.',
            aggregation='Pooled count ratios, not mean step ratios; equal-task means also provided. Missing bins are not zero-filled.',
            sensitivity='Remove exactly the final cycle of every reply in BOTH datasets and renormalize. Keep original all-cycle results; no answer/quality/performance filtering.',
            uncertainty='5000 whole-task bootstrap draws; stratify BALROG by game. Early20 versus late20 paired difference in percentage points.',seed=SEED),
        acceptance='Completed formal sources only; reproduce each response cycle counts/output; all100 tasks and4734 BALROG replies plus100 ScienceQA replies accounted; preserve totals across bins.',
        limitations=['Relative progress does not equate absolute cycle count, context length, image count or generation length across datasets.',
            'BALROG uses cross-turn cache; ScienceQA static run has no cross-turn history. This comparison concerns acceptance counts, not isolated cache speedups.',
            'The failed72 cohort is outcome-conditioned; original100 pooled curves are dominated by long trajectories.',
            'Flat-looking curves do not establish statistical equivalence. Terminal removal is an explicit sensitivity analysis, not the primary all-cycle metric.'])
    seal(out,run,[ROOT/'envs/qwen-msd/bin/python','-B','-u',__file__,'execute','--run-dir',out])
    code=subprocess.run(['bash',str(out/'launch.sh')],cwd=ROOT).returncode
    print(out,flush=True)
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','prepare-replot','replot']);p.add_argument('--run-dir',type=Path)
    p.add_argument('--source-run',type=Path)
    a=p.parse_args()
    if a.action=='prepare-replot':
        raise SystemExit(prepare_replot(a.source_run.resolve()))
    raise SystemExit(prepare() if a.action=='prepare' else (replot(a.run_dir) if a.action=='replot' else execute(a.run_dir)))
