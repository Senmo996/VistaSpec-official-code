#!/usr/bin/env python3
"""Freeze an interim measurement snapshot; analyze only fully observed HiViS tasks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.analyze_cycle_progress import binned, describe, SEED, REPLICATES


def read(path):
    return json.loads(Path(path).read_text())


def prefix_rows(path, size):
    """Read a frozen byte prefix; ignore a concurrently incomplete last record."""
    with Path(path).open('rb') as stream:
        while stream.tell() < size:
            line = stream.readline(size - stream.tell())
            if not line.endswith(b'\n'):
                break
            if line.strip():
                yield json.loads(line)


def prepare(sources):
    out, run = archive('debug', 'sokoban-interim-cycle-trend', 'profile')
    directory(out/'results', '# Interim results\n\nFrozen measurements, complete-task coverage, per-task bin counts and bootstrap trend summaries. No subdirectories; new derived tables belong here.')
    directory(out/'figures', '# Interim figure\n\n[PNG](cycle-progress.png), [PDF](cycle-progress.pdf), [SVG](cycle-progress.svg) show only fully observed HiViS tasks; this is a diagnostic interim analysis.')
    snapshot = []; raw = []; seen = set()
    for source in sources:
        if read(source/'run.json')['run_type'] != 'formal':
            raise ValueError('Expected formal source measurements')
        for path in sorted((source/'results').glob('*group?-measurements.jsonl')):
            for row in prefix_rows(path, path.stat().st_size):
                key = (row['request_id'], row['method'])
                if key in seen:
                    raise ValueError('Duplicate measurement in source snapshot')
                seen.add(key)
                snapshot.append(dict(source_run=str(source), measurement=row))
        for path in sorted((source/'results').glob('group?-hivis-attempt*.jsonl')):
            raw.append(dict(path=str(path), bytes=path.stat().st_size))
    episodes = {p.parent.name: read(p) for p in (sources[0]/'episodes').glob('*/summary.json')}
    write(out/'results/measurement-snapshot.json', snapshot, exclusive=True)
    write(out/'results/episode-snapshot.json', episodes, exclusive=True)
    shutil.copyfile(__file__, out/'analysis-source.py')
    paths = [Path(__file__), ROOT/'scripts/multimodal_transfer/analyze_cycle_progress.py', out/'results/measurement-snapshot.json', out/'results/episode-snapshot.json']
    run.update(purpose='Interim Sokoban HiViS acceptance trend from completed task traces only; exclude incomplete tasks from normalized progress, preserve all outcomes and output differences.',
        analysis_only=True, source_runs=list(map(str, sources)), snapshot_at=now(), raw_prefixes=raw,
        input_hashes={str(p): digest(p) for p in paths},
        budget=dict(gpu_count=0, new_model_calls=0, bootstrap_replicates=REPLICATES, wall_clock_limit=None),
        seed=SEED, statistical_unit='Task; early0-20% versus late80-100% cumulative speculative cycles; omit each reply terminal cycle and renormalize.',
        acceptance='Unique formal measurements and exact cycle reconstruction; complete-task-only cohort; preserved counts, task-cluster bootstrap intervals, figure exports, summary and real exit status.',
        limitations='Exploratory debug analysis of an unfinished formal run. Completed-task selection and failed source episodes limit generalization; not a final100-task result.')
    seal(out, run, [ROOT/'envs/qwen-msd/bin/python', '-B', '-u', __file__, 'execute', '--run-dir', out])
    append_once(out/'README.md', '[Results](results/README.md) contain frozen inputs and statistics; [figures](figures/README.md) contain interim exports.')
    launch(out, run)
    print(out, flush=True)


def execute(out):
    import numpy as np
    run = read(out/'run.json'); code = 1; error = None; details = {}
    try:
        for path, sha in run['input_hashes'].items():
            if digest(path) != sha:
                raise ValueError('Frozen input changed: '+path)
        episodes = read(out/'results/episode-snapshot.json')
        snap = read(out/'results/measurement-snapshot.json')
        measured = {}; by_task = defaultdict(list)
        for item in snap:
            row = item['measurement']
            if row['method'] != 'hivis':
                continue
            key = (item['source_run'], row['worker_label'], row['request_id'])
            measured[key] = row; by_task[row['task_id']].append(row)
        full = sorted(t for t, rows in by_task.items() if sorted(r['turn'] for r in rows) == list(range(episodes[t]['model_turns'])))
        if not full:
            raise ValueError('No complete HiViS task')
        tasks = defaultdict(list); found = set(); prefixes = []
        for spec in run['raw_prefixes']:
            path = Path(spec['path']); source = str(path.parents[1]); h = hashlib.sha256(); left = spec['bytes']
            with path.open('rb') as f:
                while left:
                    chunk = f.read(min(left, 1024*1024))
                    if not chunk: raise ValueError('Raw prefix truncated')
                    h.update(chunk); left -= len(chunk)
            prefixes.append(dict(**spec, sha256=h.hexdigest()))
            for record in prefix_rows(path, spec['bytes']):
                response = record['response']; key = (source, path.stem, response['request_id'])
                if key not in measured or measured[key]['task_id'] not in full:
                    continue
                if key in found or response['status'] != 'ok':
                    raise ValueError('Duplicate or invalid trace')
                found.add(key); row = measured[key]; cycles = record['cycles']
                if [t for c in cycles for t in c['committed_token_ids']] != row['output_token_ids']:
                    raise ValueError('Trace token mismatch')
                if any(c['cycle_index'] != i or c['proposal_kind'] != 'tree' for i,c in enumerate(cycles)):
                    raise ValueError('Invalid speculative cycle sequence')
                arr = np.array([[c['accepted_committed'], len(c['proposed_token_ids']), c['accepted_verified'], 1,
                    int(c['accepted_committed'] < c['accepted_verified'])] for c in cycles], dtype=float)
                for i,k in enumerate(['accepted_committed','proposed_path_token_count','accepted_verified','verification_cycle_count']):
                    if arr[:,i].sum() != response['metrics'][k]: raise ValueError('Cycle metric mismatch')
                tasks[row['task_id']].append((row['turn'],arr))
        for t in full:
            tasks[t].sort(key=lambda v:v[0])
            if [v[0] for v in tasks[t]] != list(range(episodes[t]['model_turns'])):
                raise ValueError('Missing complete-task trace')
        write(out/'results/raw-prefix-identities.json', prefixes, exclusive=True)
        arrays = {mode:np.stack([binned(tasks[t], drop) for t in full]) for mode,drop in [('omit_each_reply_terminal',True),('all_cycles',False)]}
        results = {}; task_rows = []; counts = {}
        cohorts = dict(complete=full, non_token_limit=[t for t in full if episodes[t]['termination'] != 'token_limit'])
        cohorts['driver_hivis'] = [t for t in full if by_task[t][0]['lane'] in [1,3]]
        cohorts['replay_hivis'] = [t for t in full if by_task[t][0]['lane'] in [0,2]]
        for name, ids in cohorts.items():
            if not ids: continue
            ix = [full.index(t) for t in ids]; results[name] = {}
            for mode, array in arrays.items():
                arr = array[ix]
                if not np.all(arr[:,:,1] > 0): raise ValueError('Insufficient within-task bin coverage')
                stats = describe(arr, ['sokoban']*len(ids))
                early = arr[:,:2].sum(1); late = arr[:,-2:].sum(1)
                delta = 100*(late[:,0]/late[:,1]-early[:,0]/early[:,1])
                rng = np.random.default_rng(SEED)
                equal_ci = np.quantile(delta[rng.integers(len(ids), size=(REPLICATES,len(ids)))].mean(1), [.025,.975]).tolist()
                stats.update(tasks_declining=int((delta<0).sum()), task_delta_median_pp=float(np.median(delta)),
                    equal_task_delta_mean_pp=float(delta.mean()), equal_task_delta_ci95=equal_ci)
                results[name][mode] = stats
                if name == 'complete':
                    counts[mode] = dict(task_ids=full, counts=arr.tolist())
                    if mode == 'omit_each_reply_terminal':
                        for i,t in enumerate(ids):
                            task_rows.append(dict(task_id=t, turns=len(tasks[t]), termination=episodes[t]['termination'],
                                lane=by_task[t][0]['lane'], early_percent=float(100*early[i,0]/early[i,1]), late_percent=float(100*late[i,0]/late[i,1]), delta_pp=float(delta[i])))
        write(out/'results/trends.json', results, exclusive=True)
        write(out/'results/task-counts.json', counts, exclusive=True)
        write(out/'results/task-deltas.json', task_rows, exclusive=True)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
        fig,ax = plt.subplots(figsize=(7,4.6)); bins = results['complete']['omit_each_reply_terminal']['bins']; x = [b['start_percent']+5 for b in bins]
        ax.fill_between(x,[b['ci95_low'] for b in bins],[b['ci95_high'] for b in bins],color='#7865AB',alpha=.15,linewidth=0)
        ax.plot(x,[b['acceptance_percent'] for b in bins],color='#7865AB',marker='o',linewidth=2,label=f'Sokoban: {len(full)} complete traces')
        ax.plot(x,[b['equal_task_mean_percent'] for b in bins],color='#247BA0',linestyle='--',linewidth=1.6,label='Equal task weighting')
        ax.set(xlim=(0,100),ylim=(0,100),xlabel='Speculative-cycle progress within a task (%)',ylabel='Committed draft acceptance (%)')
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.2); ax.legend(frameon=False)
        fig.tight_layout()
        for ext in ['png','pdf','svg']: fig.savefig(out/'figures'/('cycle-progress.'+ext),dpi=240,bbox_inches='tight')
        plt.close(fig)
        details = dict(snapshot_at=run['snapshot_at'], total_method_responses=len(snap), hivis_responses=len(measured),
            completed_hivis_tasks=len(full), complete_task_responses=sum(len(tasks[t]) for t in full),
            excluded_partial_tasks={t:dict(measured=len(rs),expected=episodes[t]['model_turns']) for t,rs in by_task.items() if t not in full},
            source_successes=sum(episodes[t]['success'] for t in full), termination_counts=dict(Counter(episodes[t]['termination'] for t in full)),
            primary=results['complete']['omit_each_reply_terminal'], raw_results=str(out/'results'), figures=str(out/'figures'), new_model_calls=0)
        code = 0
    except BaseException as exc:
        traceback.print_exc(); error = dict(type=type(exc).__name__,message=str(exc))
    write(out/'summary.json', dict(run_tag=out.name,run_type='debug',state='completed' if code==0 else 'failed',check_passed=code==0,
        exit_code=code,finished_at=now(),logs=run['logs'],error=error,**details,interpretation=run['limitations']))
    return code


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['prepare','execute']); p.add_argument('--source-runs',nargs='+',type=Path); p.add_argument('--run-dir',type=Path); a=p.parse_args()
    if a.action == 'prepare': prepare([s.resolve() for s in a.source_runs])
    else: raise SystemExit(execute(a.run_dir))
