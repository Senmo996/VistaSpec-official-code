#!/usr/bin/env python3
"""Auditable, task-clustered analysis of the fixed pilot-1 success cohorts."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.alfworld_runs import ROOT, append_once, directory, digest, now, write
from scripts.common.figures import panel_titles_below

SOURCE = ROOT / 'outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3'
METHODS = ('ar', 'eagle3', 'dflash')
BENCHES = ('alfworld', 'balrog')
COUNT_KEYS = ('accepted_committed', 'proposed_path_token_count', 'verification_cycle_count', 'committed_token_count')
TIME_KEYS = ('model_seconds', 'prefill_seconds', 'decode_seconds')
SEED = 20261030
REPS = 10000


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def canonical(value):
    """Image paths and request IDs are storage identities, not model inputs."""
    if isinstance(value, list):
        return [canonical(x) for x in value]
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items() if k not in ('path', 'request_id')}
    return value


def bootstrap_weights(strata, reps=REPS, seed=SEED):
    """Keep task strata counts fixed, and use one weight per task for all methods."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    weights = np.zeros((reps, len(strata)), dtype=np.int32)
    for label in sorted(set(strata)):
        ids = np.flatnonzero(strata == label)
        draws = rng.integers(0, len(ids), size=(reps, len(ids)))
        for column, idx in enumerate(ids):
            weights[:, idx] = (draws == column).sum(axis=1)
    return weights


def ratio(numerator, denominator, weights):
    numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
    assert numerator.shape == denominator.shape and np.all(denominator >= 0)
    assert denominator.sum() > 0
    draws_num = weights @ numerator
    draws_den = weights @ denominator
    draws = draws_num[draws_den > 0] / draws_den[draws_den > 0]
    assert len(draws) >= len(weights) * .99
    return {'estimate': float(numerator.sum() / denominator.sum()),
            'ci95': np.quantile(draws, [.025, .975]).tolist()}, draws


def load_selected():
    tasks, wanted, evidence = [], defaultdict(dict), {}
    for bench in BENCHES:
        selection = SOURCE / 'results/selection' / (bench + '.json')
        evidence[str(selection)] = digest(selection)
        chosen = json.loads(selection.read_text())
        assert chosen['run_type'] == 'formal' and chosen['selection_frozen']
        assert len(chosen['selected']) == 100
        for item in chosen['selected']:
            sample = item['sample']
            task = {'benchmark': bench, 'task_id': sample['task_id'], 'origin': item['origin'],
                    'split': sample.get('split', 'procedural_seed'),
                    'stratum': sample['split'] if bench == 'alfworld' else sample['game'],
                    'task_type': sample.get('task_type', sample.get('game')), 'methods': {}}
            for method in METHODS:
                record = item['methods'][method]
                path = Path(record['path'])
                assert digest(path) == record['sha256']
                ep = json.loads(path.read_text())
                assert ep == record['summary'] and ep['run_type'] == 'formal' and ep['success']
                evidence[str(path)] = record['sha256']
                rp = path.parent / 'responses.jsonl'
                evidence[str(rp)] = digest(rp)
                responses = [json.loads(line) for line in rp.open()]
                assert all(x['measurement_valid'] and x['status'] == 'ok' for x in responses)
                assert len(responses) == ep['metrics']['measured_responses']
                assert sum(x['completion_tokens'] for x in responses) == ep['metrics']['completion_tokens']
                for key in TIME_KEYS:
                    assert np.isclose(sum(x['timings'][key] for x in responses), ep['metrics']['timings'][key], rtol=1e-9)
                # Include the whole episode in the exclusion interval to avoid
                # inferring request-level timestamps that were not recorded.
                finished = datetime.fromisoformat(ep['updated_at'])
                started = finished - timedelta(seconds=ep['episode_wall_seconds'])
                diagnostic_overlap = any('group-0-launch-0000-balrog-dflash' in x['worker_output'] for x in responses) and (
                    started <= datetime.fromisoformat('2026-10-25T19:17:33+08:00') and
                    finished >= datetime.fromisoformat('2026-10-25T19:16:07+08:00'))
                task['methods'][method] = {'summary_path': str(path), 'summary_sha256': record['sha256'],
                    'diagnostic_overlap': diagnostic_overlap, 'episode_wall_seconds': ep['episode_wall_seconds'],
                    'metrics': ep['metrics'], 'responses': []}
                for position, row in enumerate(responses):
                    key = row['request_id']; file = row['worker_output']
                    assert key not in wanted[file]
                    wanted[file][key] = (task, method, position, row)
            tasks.append(task)
    assert len(tasks) == 200
    return tasks, wanted, evidence


def audit_raw(tasks, wanted, evidence):
    request_pattern = re.compile(rb'"request_id"\s*:\s*"([^"\\]+)"')
    receipts, records, config_counts = [], [], Counter()
    for index, (path, needed) in enumerate(sorted(wanted.items())):
        h = hashlib.sha256(); seen = set(); offset = 0
        with open(path, 'rb') as f:
            for line in f:
                h.update(line)
                hit = request_pattern.search(line)
                rid = hit.group(1).decode() if hit else None
                if rid not in needed:
                    offset += len(line); continue
                record = json.loads(line); response = record['response']
                if response['status'] != 'ok':
                    offset += len(line); continue
                assert rid not in seen, (path, rid)
                seen.add(rid)
                task, method, position, compact = needed[rid]
                meta = response['metadata']; comp = meta['comparison']
                tokens = response['output_token_ids']
                assert len(tokens) == compact['completion_tokens']
                assert response['stop_reason'] == compact['finish_reason']
                assert meta['input_token_count'] == compact['prompt_tokens']
                assert response['method'] == method
                assert [t for cycle in record['cycles'] for t in cycle['committed_token_ids']] == tokens
                for key in COUNT_KEYS:
                    assert response['metrics'][key] == compact['decode_metrics'][key]
                for key in TIME_KEYS:
                    assert np.isclose(response['timings'][key], compact['timings'][key], rtol=1e-10)
                clean_comp = canonical(comp)
                placement = clean_comp.pop('target_placement', {})
                uniform = {k: v for k, v in clean_comp.items() if k not in (
                    'input_token_ids_sha256', 'images', 'processed_image_tensors', 'converted_tool_message_indices')}
                uniform.update(versions=meta['versions'], timing_mode=meta['timing_mode'],
                               target_feature_mode=meta['target_feature_mode'])
                config_hash = fingerprint(uniform); config_counts[config_hash] += 1
                if config_counts[config_hash] == 1:
                    receipts.append({'configuration_sha256': config_hash, 'configuration': uniform})
                row = {'benchmark': task['benchmark'], 'task_id': task['task_id'], 'method': method,
                    'position': position, 'request_id': rid, 'origin': task['origin'], 'split': task['split'],
                    'stratum': task['stratum'], 'task_type': task['task_type'],
                    'output_tokens': len(tokens), 'input_tokens': meta['input_token_count'],
                    'image_count': meta['image_count'], 'visual_tokens': meta['visual_token_count'],
                    'history_policy': meta.get('history_policy'),
                    'image_sizes': sorted(set((i['width'], i['height']) for i in comp['images'])),
                    'output_token_sha256': fingerprint(tokens), 'stop_reason': response['stop_reason'],
                    'input_and_conditions_sha256': fingerprint(clean_comp),
                    'canonical_request_sha256': fingerprint(canonical(response['request'])),
                    'target_split_layer': placement.get('split_layer'), 'configuration_sha256': config_hash,
                    'draft_revision': meta.get('draft_revision'), 'worker_session': record.get('worker_session'),
                    'source_file': path, 'byte_offset': offset, 'raw_line_sha256': hashlib.sha256(line).hexdigest(),
                    **{k: float(response['timings'][k]) for k in TIME_KEYS},
                    **{k: int(response['metrics'][k]) for k in COUNT_KEYS}}
                task['methods'][method]['responses'].append(row)
                records.append(row); offset += len(line)
        assert seen == set(needed), (path, len(seen), len(needed))
        evidence[path] = h.hexdigest()
        if index % 10 == 0:
            print(json.dumps({'phase': 'raw_audit', 'files_done': index+1, 'files_total': len(wanted), 'responses': len(records)}), flush=True)
    assert len(config_counts) == 1, config_counts
    for task in tasks:
        for method in METHODS:
            task['methods'][method]['responses'].sort(key=lambda x: x['position'])
        ref = task['methods']['ar']['responses']
        task['exact_input_output'] = True
        task['uniform_split16'] = True
        for method in METHODS:
            rr = task['methods'][method]['responses']
            assert len(rr) == len(ref)
            for a, b in zip(ref, rr):
                for k in ('output_token_sha256', 'stop_reason', 'input_and_conditions_sha256', 'canonical_request_sha256'):
                    task['exact_input_output'] &= a[k] == b[k]
                task['uniform_split16'] &= b['target_split_layer'] == 16
        task['diagnostic_overlap'] = any(v['diagnostic_overlap'] for v in task['methods'].values())
        task['primary_eligible'] = task['exact_input_output'] and task['uniform_split16'] and not task['diagnostic_overlap']
    return records, receipts, config_counts


def analyze(tasks):
    scopes = {
        'all_selected': lambda t: True,
        'primary': lambda t: t['primary_eligible'],
        'new_only': lambda t: t['primary_eligible'] and t['origin'] == 'dflash_screened',
        'unseen_only': lambda t: t['primary_eligible'] and (t['benchmark'] != 'alfworld' or t['split'] == 'valid_unseen'),
        'seen_only': lambda t: t['primary_eligible'] and (t['benchmark'] != 'alfworld' or t['split'] == 'valid_seen'),
    }
    stats, distributions = {}, {}
    for scope, include in scopes.items():
        stats[scope] = {}; distributions[scope] = {}
        for bi, bench in enumerate(BENCHES):
            selected = [t for t in tasks if t['benchmark'] == bench and include(t)]
            weights = bootstrap_weights([t['stratum'] for t in selected], seed=SEED+bi)
            arrays = {}
            for m in METHODS:
                arrays[m] = {k: np.array([sum(x[k] for x in t['methods'][m]['responses']) for t in selected])
                             for k in (*TIME_KEYS, *COUNT_KEYS, 'output_tokens', 'input_tokens')}
                arrays[m]['responses'] = np.array([len(t['methods'][m]['responses']) for t in selected])
            table = {'tasks': len(selected), 'strata': dict(Counter(t['stratum'] for t in selected)),
                     'task_ids': [t['task_id'] for t in selected], 'methods': {}}
            distributions[scope][bench] = {}
            for m in METHODS:
                a = arrays[m]; ar = arrays['ar']; metrics = {}; ds = {}
                pairs = {'model_speedup': (ar['model_seconds'], a['model_seconds']),
                         'decode_speedup': (ar['decode_seconds'], a['decode_seconds']),
                         'prefill_fraction': (a['prefill_seconds'], a['model_seconds']),
                         'mean_input_tokens': (a['input_tokens'], a['responses']),
                         'mean_output_tokens': (a['output_tokens'], a['responses'])}
                if m != 'ar':
                    pairs.update(acceptance_rate=(a['accepted_committed'], a['proposed_path_token_count']),
                                 accepted_length=(a['accepted_committed'], a['verification_cycle_count']))
                for key, (num, den) in pairs.items(): metrics[key], ds[key] = ratio(num, den, weights)
                table['methods'][m] = {'totals': {k: float(v.sum()) for k, v in a.items()}, **metrics}
                distributions[scope][bench][m] = ds
            stats[scope][bench] = table
        contrasts = {}
        for m in METHODS[1:]:
            contrasts[m] = {}
            for metric in ('model_speedup', 'decode_speedup', 'acceptance_rate', 'accepted_length'):
                aa = distributions[scope]['alfworld'][m][metric]
                bb = distributions[scope]['balrog'][m][metric]
                x = stats[scope]['alfworld']['methods'][m][metric]['estimate']
                y = stats[scope]['balrog']['methods'][m][metric]['estimate']
                draws = aa / bb
                contrasts[m][metric + '_text_over_multimodal'] = {'estimate': x/y, 'ci95': np.quantile(draws,[.025,.975]).tolist()}
        stats[scope]['contrast'] = contrasts
    return stats


def workload_and_accounting(tasks, stats):
    """Descriptive workloads and an exact timing identity; not a causal ablation."""
    from itertools import permutations
    workloads, accounting = {}, {}
    for scope in ('all_selected', 'primary', 'new_only'):
        workloads[scope] = {}; accounting[scope] = {}
        for bench in BENCHES:
            ids = set(stats[scope][bench]['task_ids'])
            chosen = [t for t in tasks if t['benchmark'] == bench and t['task_id'] in ids]
            rows = [r for t in chosen for r in t['methods']['ar']['responses']]
            desc = {'tasks': len(chosen), 'responses': len(rows),
                    'turns_per_task': len(rows)/len(chosen),
                    'image_sizes': sorted(set(tuple(s) for r in rows for s in r['image_sizes'])),
                    'history_policies': dict(Counter(r['history_policy'] for r in rows))}
            for key in ('input_tokens', 'output_tokens', 'image_count', 'visual_tokens', *TIME_KEYS):
                a = np.array([r[key] for r in rows], dtype=float)
                desc[key] = {'mean': float(a.mean()), 'median': float(np.median(a)),
                             'p90': float(np.quantile(a, .9)), 'max': float(a.max()), 'total': float(a.sum())}
            desc['ar_decode_tokens_per_second'] = sum(r['output_tokens'] for r in rows)/sum(r['decode_seconds'] for r in rows)
            desc['ar_model_minus_phase_seconds'] = sum(r['model_seconds']-r['prefill_seconds']-r['decode_seconds'] for r in rows)
            workloads[scope][bench] = desc
        for method in METHODS[1:]:
            factors = {}
            for bench in BENCHES:
                a = stats[scope][bench]['methods']['ar']['totals']
                d = stats[scope][bench]['methods'][method]['totals']
                factors[bench] = [a['prefill_seconds']/(a['prefill_seconds']+a['decode_seconds']),
                                  a['prefill_seconds']/d['prefill_seconds'],
                                  a['decode_seconds']/d['decode_seconds']]
            def speed(x):
                f, p, d = x
                return 1/(f/p+(1-f)/d)
            x, y = factors['alfworld'], factors['balrog']
            contributions = np.zeros(3)
            for order in permutations(range(3)):
                state = list(x)
                for i in order:
                    before = speed(state); state[i] = y[i]
                    contributions[i] += (speed(state)-before)/6
            gap = speed(y)-speed(x)
            assert np.isclose(sum(contributions), gap, atol=1e-12)
            accounting[scope][method] = {'factor_order': ['ar_prefill_fraction', 'prefill_speedup', 'decode_speedup'],
                'factors': factors, 'phase_speedups': {b: speed(v) for b,v in factors.items()},
                'alfworld_with_balrog_prefill_fraction_only': speed([y[0], x[1], x[2]]),
                'gap_balrog_minus_alfworld': gap, 'shapley_speedup_contributions': contributions.tolist(),
                'shapley_gap_fraction': (contributions/gap).tolist(),
                'interpretation': 'Accounting identity on measured phase times; counterfactual is arithmetic, not measured caching or a causal modality experiment.'}
    return workloads, accounting


def render(out, stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir = directory(out/'figures', '# Diagnostic figures\n\nVector PDF and a PNG preview of the uniformly placed cohort. Values come from ../results/statistics.json; error bars resample tasks, not repeated timing measurements.\n')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42,
                         'ps.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1, 3, figsize=(11,3.5), constrained_layout=True)
    scopes = stats['primary']; colors = ['#0072B2','#D55E00']
    for ax, key, title in zip(axes, ('model_speedup','decode_speedup','prefill_fraction'),
                              ('(a) Model speedup','(b) Decode-only speedup','(c) AR prefill share')):
        methods = METHODS[1:] if key != 'prefill_fraction' else ('ar',)
        for bi, b in enumerate(BENCHES):
            values = [scopes[b]['methods'][m][key] for m in methods]
            scale = 100 if key=='prefill_fraction' else 1
            y = np.array([v['estimate'] for v in values])*scale
            ci = np.array([v['ci95'] for v in values])*scale
            x = np.arange(len(methods))+(bi-.5)*.32
            ax.bar(x, y, width=.3, color=colors[bi], label=b.upper() if b=='alfworld' else 'BALROG', zorder=3)
            ax.errorbar(x, y, yerr=np.maximum(0, np.vstack([y-ci[:,0],ci[:,1]-y])), fmt='none', color='#222222', capsize=3, lw=1, zorder=4)
            for xx, yy in zip(x,y): ax.annotate(f'{yy:.2f}'+('%' if key=='prefill_fraction' else '×'),(xx,yy),(0,7),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(np.arange(len(methods)), ['EAGLE-3','DFlash'] if len(methods)==2 else ['AR baseline'])
        ax.grid(axis='y', alpha=.2, zorder=0)
        ax.set_ylim(0, ax.get_ylim()[1]*1.2)
        ax.set_ylabel('Fraction of model time (%)' if key=='prefill_fraction' else 'Ratio of summed times')
    axes[0].legend(frameon=False, loc='upper left', fontsize=9)
    fig.suptitle(f"Frozen success cohorts · uniform 16/32 placement · ALFWorld n={scopes['alfworld']['tasks']}, BALROG n={scopes['balrog']['tasks']}",fontsize=11)
    panel_titles_below(fig, axes, ('(a) Model speedup','(b) Decode-only speedup','(c) AR prefill share'), fontsize=11)
    paths=[]
    for ext in ('pdf', 'png'):
        p=figdir/('pilot1-gap-diagnosis.'+ext); fig.savefig(p,dpi=220,bbox_inches='tight'); paths.append(str(p))
    plt.close(fig)
    return paths


def prepare():
    import shlex
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-')+'pilot1-gap-diagnosis-'+uuid.uuid4().hex[:6]
    topic=directory(ROOT/'outputs/experiments/debug/success-conditioned-agent', '# Success-conditioned Agent diagnostics\n\nEach dated run retains its protocol, evidence and summary.\n')
    out=topic/stamp; out.mkdir()
    logdir=directory(ROOT/'outputs/logs/profile/debug', '# Profiling diagnostics\n\nUnique RUN_TAG.LAUNCH_ID prefixes identify launcher logs and final statuses.\n')
    lid=datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid.uuid4().hex[:6]; prefix=logdir/(stamp+'.'+lid)
    run={'run_tag':stamp,'run_type':'debug','created_at':now(),'launch_id':lid,
         'purpose':'Diagnose why pilot-1 ALFWorld model speedups are below BALROG using frozen formal records; no inference or cache changes.',
         'analysis_only':True,'source_run':str(SOURCE),'source_run_type':'formal',
         'source_selections':{b:{'path':str(SOURCE/'results/selection'/(b+'.json')),'sha256':digest(SOURCE/'results/selection'/(b+'.json'))} for b in BENCHES},
         'primary_cohort':'Exact input tensor/token and generated-token/stop agreement; every response split_layer=16; exclude documented affinity-diagnostic overlap. No speed or acceptance filtering.',
         'sensitivity_cohorts':['all frozen 100 per benchmark, mixed historical placements labelled','newly screened only','ALFWorld unseen only','ALFWorld seen only'],
         'metrics':'Ratios of sums; separate model, prefill and decode; token-weighted acceptance, cycle-weighted accepted length. Timing decomposition is descriptive accounting, not a causal intervention.',
         'uncertainty':{'method':'paired task-cluster percentile bootstrap, fixed ALFWorld split and BALROG game strata, independent benchmark draws','replicates':REPS,'seed':SEED,'coverage':.95},
         'limitations':['Success-conditioned samples, not population success rates.','Different tasks/prompts/lengths/scheduling do not isolate modality.','One measured trajectory per task/method; bootstrap omits repeated timing noise and systematic scheduling bias.','ALFWorld mixes seen and unseen validation; split sensitivities are exported.','BALROG provides image plus text observations.','Post-hoc diagnostic; no preregistered causal claim.'],
         'budget':{'gpu_count':0,'model_calls':0,'tasks':200,'episodes':600,'cpu_threads':2,'wall_clock_limit':None},
         'acceptance':['Verify frozen summaries, response counts and raw token/cycle/metric records.','Export all data and explicit primary exclusions.','Save reproducible statistics and timing decomposition with genuine exit status.'],
         'logs':{'launcher':str(prefix)+'.launcher.log','status':str(prefix)+'.status'},
         'source_code':{str(Path(__file__).resolve()):digest(__file__),str(ROOT/'scripts/common/alfworld_runs.py'):digest(ROOT/'scripts/common/alfworld_runs.py')}}
    command=[str(ROOT/'envs/qwen-msd/bin/python'),'-B','-u',str(Path(__file__).resolve()),'execute','--run-dir',str(out)]
    run['command']=command; write(out/'run.json',run,exclusive=True)
    write(out/'summary.json',{'run_tag':stamp,'run_type':'debug','state':'prepared','exit_code':None},exclusive=True)
    tmp=directory(ROOT/'outputs/tmp/debug'/stamp,'# Analysis scratch\n\nRegenerable matplotlib configuration/cache only; final figures and evidence live in the experiment archive.\n')
    (out/'launch.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd '+shlex.quote(str(ROOT))+'\nexport OPENBLAS_NUM_THREADS=2\nexport OMP_NUM_THREADS=2\nexport MPLCONFIGDIR='+shlex.quote(str(tmp/'matplotlib'))+'\nexec bash scripts/launch_job.sh '+shlex.join([stamp,run['logs']['status'],*command])+' > '+shlex.quote(run['logs']['launcher'])+' 2>&1\n')
    (out/'README.md').write_text('# Pilot 1 speedup-gap diagnosis\n\n'+run['purpose']+'\n\n[Protocol](run.json), [summary](summary.json), [launcher](launch.sh). Generated evidence and figures are linked when complete.\n')
    append_once(topic/'README.md',f'- [{stamp}]({stamp}/README.md): pilot-1 prefill/decode gap diagnosis, no inference.')
    rel=out.relative_to(ROOT/'outputs')
    append_once(ROOT/'outputs/README.md',f'### debug: success-conditioned-agent `{stamp}`\n\nPilot-1 gap diagnosis using archived formal results, no inference. [run]({rel}/run.json), [summary]({rel}/summary.json), [log]({Path(run["logs"]["launcher"]).relative_to(ROOT/"outputs")}), [status]({Path(run["logs"]["status"]).relative_to(ROOT/"outputs")}).')
    print(out,flush=True)


def execute(out):
    run=json.loads((out/'run.json').read_text())
    result={'run_tag':out.name,'run_type':'debug','analysis_only':True,'logs':run['logs'],'exit_code':1,'state':'failed'}
    try:
        for p,h in run['source_code'].items(): assert digest(p)==h
        for v in run['source_selections'].values(): assert digest(v['path'])==v['sha256']
        tasks,wanted,evidence=load_selected()
        records,receipts,configs=audit_raw(tasks,wanted,evidence)
        res=directory(out/'results','# Diagnostic evidence\n\n[tasks.json](tasks.json): all 200 tasks. [requests.jsonl](requests.jsonl): raw record offsets and hashes. [statistics.json](statistics.json): task-bootstrap estimates. [workload.json](workload.json): request-length and phase distributions. [accounting.json](accounting.json): descriptive timing decomposition. [source-hashes.json](source-hashes.json): provenance. [exclusions.json](exclusions.json): every primary exclusion. [audit.json](audit.json): verification counts/configuration.\n')
        write(res/'source-hashes.json',evidence,exclusive=True)
        write(res/'audit.json',{'tasks':len(tasks),'episodes':600,'responses':len(records),'worker_files':len(wanted),'configuration_counts':dict(configs),'examples':receipts},exclusive=True)
        with (res/'requests.jsonl').open('x') as f:
            for row in records:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        write(res/'tasks.json',tasks,exclusive=True)
        exclusions=[{k:t[k] for k in ('benchmark','task_id','exact_input_output','uniform_split16','diagnostic_overlap')} for t in tasks if not t['primary_eligible']]
        write(res/'exclusions.json',exclusions,exclusive=True)
        print(json.dumps({'phase':'statistics','primary_counts':dict(Counter(t['benchmark'] for t in tasks if t['primary_eligible'])),'exclusions':len(exclusions)}),flush=True)
        stats=analyze(tasks); write(res/'statistics.json',stats,exclusive=True)
        workloads,accounting=workload_and_accounting(tasks,stats)
        write(res/'workload.json',workloads,exclusive=True); write(res/'accounting.json',accounting,exclusive=True)
        figures=render(out,stats)
        result.update(state='completed',exit_code=0,check_passed=True,source_tasks=200,source_episodes=600,raw_responses=len(records),
                      exact_tasks=dict(Counter(t['benchmark'] for t in tasks if t['exact_input_output'])),
                      primary_counts={b:stats['primary'][b]['tasks'] for b in BENCHES},primary=stats['primary'],
                      exclusions=exclusions,figures=figures,source_results=str(res),new_inference_calls=0,limitations=run['limitations'])
        append_once(out/'README.md','[Results](results/README.md) contain source verification, all cohorts and accounting. [Figures](figures/README.md) contain PDF/PNG exports. This is a debug analysis of existing formal measurements, with zero new model calls.')
    except BaseException as e:
        traceback.print_exc();result['error']={'type':type(e).__name__,'message':str(e)}
    result['finished_at']=now();write(out/'summary.json',result)
    print(json.dumps({'state':result['state'],'exit_code':result['exit_code'],'run':str(out)},ensure_ascii=False),flush=True)
    return result['exit_code']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','execute']);parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:raise SystemExit(execute(args.run_dir))

