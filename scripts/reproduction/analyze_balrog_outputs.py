#!/usr/bin/env python3
"""Read-only CPU audit of completed BALROG outputs; never changes model settings."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import reproduce_balrog as base
from sdbench.formal_run import _signals


def text_metrics(text):
    # Case-insensitive words/numbers; preserve numbers, remove formatting punctuation.
    words = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text.lower())
    windows = [tuple(words[i:i+16]) for i in range(max(0, len(words)-15))]
    counts = Counter(windows)
    top, frequency = counts.most_common(1)[0] if counts else ((), 0)
    changes = [0] * (len(words)+1)
    for i, window in enumerate(windows):
        if counts[window] >= 3:
            changes[i] += 1
            changes[i+16] -= 1
    active, covered = 0, 0
    for difference in changes[:-1]:
        active += difference
        covered += active > 0
    split = max(0, len(words)-512)
    prior = set(windows[:max(0, split-15)])
    tail = windows[split:]
    return {'word_number_count': len(words), 'unique_word_number_count': len(set(words)),
        'repeated_16gram_fraction': 1-len(counts)/len(windows) if windows else None,
        'three_occurrence_16gram_coverage': covered/len(words) if words else None,
        'tail_512_reused_16gram_fraction': sum(w in prior for w in tail)/len(tail) if tail else None,
        'most_frequent_16gram': ' '.join(top), 'most_frequent_16gram_count': frequency,
        'thought_open': text.startswith('<|channel>thought\n'), 'thought_closed': '<channel|>' in text,
        'wait_count': words.count('wait'), 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
        'chars': len(text)}


def periodic_suffix(tokens):
    best = {'period_tokens': None, 'suffix_tokens': 0, 'full_repetitions': 0}
    for period in range(1, min(257, len(tokens)//3+1)):
        i = len(tokens)-1
        while i >= period and tokens[i] == tokens[i-period]:
            i -= 1
        span = len(tokens)-1-i+period
        if span >= max(128, 3*period) and span > best['suffix_tokens']:
            best = {'period_tokens': period, 'suffix_tokens': span, 'full_repetitions': span//period}
    return best


def prepare(source):
    source = source.resolve()
    tag = base.new_tag('balrog-output-repetition-audit')
    out, launch_id, logs = base.create_archive(ROOT, 'debug', tag)
    base.directory(out/'results', 'Read-only snapshots, per-response metrics and copied capped outputs; manual annotations may be added with their provenance.')
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'execute', '--run-dir', str(out)]
    run = {'run_tag': tag, 'run_type': 'debug', 'purpose': 'Distinguish repeated output from sustained reasoning in capped BALROG responses',
        'questions': ['Are capped outputs repetitive?', 'Do they close the thought channel?', 'Do AR and SD produce the same capped output on matched inputs?'],
        'source_run': str(source), 'source_run_sha256': base.sha256(source/'run.json'),
        'budget': {'wall_seconds': 600, 'cpu_processes': 1, 'gpu_count': 0, 'model_calls': 0, 'max_episodes': 300, 'max_responses': 20000},
        'metrics': {'words': 'lowercase ASCII words and numbers, punctuation removed, numbers preserved',
            'repeated_16gram_fraction': '1 - distinct contiguous 16-word windows / total windows',
            'three_occurrence_16gram_coverage': 'fraction of word positions covered by exact 16-word windows occurring at least three times',
            'tail_512_reused_16gram_fraction': 'fraction of final 512-word windows already present completely before this tail',
            'interpretation': 'Descriptive repetition evidence, not a calibrated semantic classifier; weak-overlap cases require manual review'},
        'command': command, 'logs': logs, 'launch_id': launch_id, 'tmux_session': 'audit-'+tag,
        'script_sha256': base.sha256(Path(__file__)), 'created_at': base.now().isoformat()}
    base.write_json(out/'run.json', run, exclusive=True)
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nset -o noclobber\ncd '+shlex.quote(str(ROOT))+'\n'
    launcher += 'exec bash scripts/launch_job.sh '+shlex.join([tag, logs['status'], *command])+' > '+shlex.quote(logs['launcher'])+' 2>&1\n'
    (out/'launch.sh').write_text(launcher)
    base.index_run(ROOT, out, 'debug', logs)
    subprocess.run(['tmux','new-session','-d','-s',run['tmux_session'],'-c',str(ROOT),'bash',str(out/'launch.sh')],check=True)
    print(json.dumps({'run_dir':str(out),'tmux_session':run['tmux_session'],'logs':logs}),flush=True)


def execute(out):
    run=json.loads((out/'run.json').read_text())
    base.write_json(out/'started.json', {'started_at':base.now().isoformat()}, exclusive=True)
    code,error,summary=1,None,{}
    try:
        with _signals(run['budget']['wall_seconds']):
            if base.sha256(Path(__file__)) != run['script_sha256']:
                raise ValueError('Analysis source changed')
            source=Path(run['source_run'])
            if base.sha256(source/'run.json') != run['source_run_sha256']:
                raise ValueError('Formal input changed')
            snapshot_at=base.now().isoformat()
            terminal={'environment_terminated','environment_step_limit','turn_limit','output_token_limit','context_token_limit','model_error'}
            episodes, rows, capped, provenance=[],[],[],[]
            for path in sorted((source/'results/episodes').glob('*/*/episode-summary.json')):
                ep=json.loads(path.read_text())
                if ep['termination'] not in terminal:
                    continue
                data=(path.parent/'responses.jsonl').read_bytes()
                if data and not data.endswith(b'\n'):
                    raise ValueError('Terminal episode has incomplete response data')
                episodes.append(ep)
                provenance.append({'episode_summary':str(path.resolve()),'episode_summary_sha256':base.sha256(path),
                    'responses':str((path.parent/'responses.jsonl').resolve()),'responses_sha256':hashlib.sha256(data).hexdigest()})
                for line in data.splitlines():
                    row=json.loads(line)
                    text=(row.get('reasoning') or '')+'\n'+(row.get('content') or '')
                    key=ep['method']+'/'+ep['task_id']
                    record={'episode_key':key,'game':ep['game'],'method':ep['method'], 'request_id':row['request_id'],
                        'turn':row['turn'],'completion_tokens':row['completion_tokens'],'prompt_tokens':row['prompt_tokens'],
                        'finish_reason':row['finish_reason'],'status':row['status'],'action':row['action'],
                        'model_seconds':row.get('timings',{}).get('model_seconds'),'text_metrics':text_metrics(text)}
                    if row['finish_reason']=='length':
                        raw_path=path.parent/f'assistant-{row["turn"]-1:03d}.txt'
                        raw_text=raw_path.read_text()
                        record['text_metrics']=text_metrics(raw_text)
                        record['raw_text_path']=str(raw_path.resolve())
                        record['worker_output']=row['worker_output']
                        record['row']=row
                        copied=out/'results'/('capped-'+key.replace('/','--')+'.txt')
                        copied.write_text(raw_text)
                        record['snapshot_text']=str(copied.relative_to(out))
                        capped.append(record)
                    rows.append(record)
            if len(episodes)>300 or len(rows)>20000:
                raise ValueError('Analysis budget exceeded')
            base.write_json(out/'results/source-snapshot.json',{'snapshot_at':snapshot_at,'episodes':episodes,'provenance':provenance},exclusive=True)
            wanted=defaultdict(dict)
            for row in capped:
                wanted[row['worker_output']][row['request_id']]=row
            for path, requests in wanted.items():
                # Read at most the current file size; an active worker may append after this snapshot.
                with open(path,'rb') as handle:
                    data=handle.read(Path(path).stat().st_size)
                for line in data.splitlines(keepends=True):
                    if not line.endswith(b'\n'):
                        continue
                    raw=json.loads(line)
                    response=raw['response']
                    request_id=response['request_id']
                    if request_id not in requests:
                        continue
                    row=requests.pop(request_id)
                    tokens=response['output_token_ids']
                    text=response['output_text']
                    if len(tokens)!=row['completion_tokens'] or hashlib.sha256(text.encode()).hexdigest()!=row['text_metrics']['text_sha256']:
                        raise ValueError('Raw output does not match normalized archive')
                    row['raw_verified']=True
                    row['token_sha256']=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()
                    row['periodic_token_suffix']=periodic_suffix(tokens)
                    row['comparison']=response['metadata']['comparison']
                    row['raw_line_sha256']=hashlib.sha256(line).hexdigest()
                if requests:
                    raise ValueError('Missing raw worker records')
            groups=defaultdict(list)
            for row in capped:
                groups[row['episode_key'].split('/',1)[1]].append(row)
            pairs=[]
            for task, group in groups.items():
                for i, a in enumerate(group):
                    for b in group[i+1:]:
                        ca,cb=a['comparison'],b['comparison']
                        same=all(ca.get(k)==cb.get(k) for k in ('input_token_ids_sha256','processed_image_tensors','resolved_generation','chat_template_sha256','thinking_history_policy'))
                        pairs.append({'task_id':task,'methods':[a['method'],b['method']],'turns':[a['turn'],b['turn']],
                            'same_input_metadata':same,'same_output_tokens':a['token_sha256']==b['token_sha256']})
            for row in capped:
                row.pop('row')
            with (out/'results/response-metrics.jsonl').open('x') as handle:
                for row in rows:
                    handle.write(json.dumps(row,ensure_ascii=False)+'\n')
            base.write_json(out/'results/capped-details.json',capped,exclusive=True)
            base.write_json(out/'results/matched-capped-pairs.json',pairs,exclusive=True)
            def stats(selected):
                values=[r['text_metrics']['repeated_16gram_fraction'] for r in selected if r['text_metrics']['repeated_16gram_fraction'] is not None]
                return {'responses':len(selected),'tokens':sum(r['completion_tokens'] or 0 for r in selected),
                    'median_repeat_16gram_fraction':statistics.median(values) if values else None,
                    'minimum_repeat_16gram_fraction':min(values) if values else None,
                    'repeat_16gram_fraction_ge_0_5':sum(v>=.5 for v in values),
                    'top_16gram_count_ge_10':sum(r['text_metrics']['most_frequent_16gram_count']>=10 for r in selected),
                    'model_seconds':sum(r['model_seconds'] or 0 for r in selected)}
            summary={'source_run':str(source),'snapshot_at':snapshot_at,'scope':'Completed episodes only; inherited source episodes counted once; ongoing episodes excluded',
                'completed_episodes':len(episodes),'capped_episodes':len(capped),'all_responses':stats(rows),'capped':stats(capped),
                'eos':stats([r for r in rows if r['finish_reason']=='eos']),
                'eos_ge_2048_tokens':stats([r for r in rows if r['finish_reason']=='eos' and r['completion_tokens']>=2048]),
                'capped_per_method':dict(Counter(r['method'] for r in capped)),
                'capped_per_game':dict(Counter(r['game'] for r in capped)),
                'capped_turn_counts':dict(Counter(r['turn'] for r in capped)),
                'capped_unclosed_thought':sum(r['text_metrics']['thought_open'] and not r['text_metrics']['thought_closed'] for r in capped),
                'capped_without_action':sum(r['action'] is None for r in capped),
                'capped_with_periodic_suffix_ge_512_tokens':sum(r['periodic_token_suffix']['suffix_tokens']>=512 for r in capped),
                'matched_input_pairs':sum(p['same_input_metadata'] for p in pairs),
                'matched_input_output_pairs':sum(p['same_input_metadata'] and p['same_output_tokens'] for p in pairs),
                'ar_sd_matched_input_pairs':sum(p['same_input_metadata'] and 'ar' in p['methods'] for p in pairs),
                'ar_sd_matched_input_output_pairs':sum(p['same_input_metadata'] and p['same_output_tokens'] and 'ar' in p['methods'] for p in pairs),
                'raw_verified':sum(r['raw_verified'] for r in capped),'results':'results',
                'limitations':['Partial campaign snapshot, method task counts unequal; no method failure-rate comparison.',
                    'Repeated-word statistics are descriptive, not proof of the causal mechanism or semantic classification.',
                    'Read-only diagnosis of formal outputs; no tuning or new generation on these test cases.']}
            code=0
            print(json.dumps(summary,ensure_ascii=False),flush=True)
    except BaseException as exc:
        error={'type':type(exc).__name__,'message':str(exc)}
        traceback.print_exc()
    finally:
        summary.update(run_tag=run['run_tag'],run_type='debug',check_passed=code==0,exit_code=code,error=error,
            finished_at=base.now().isoformat(),logs=run['logs'])
        base.write_json(out/'summary.json',summary,exclusive=True)
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','execute'))
    parser.add_argument('--source-run',type=Path)
    parser.add_argument('--run-dir',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare':
        if args.source_run is None: parser.error('--source-run required')
        prepare(args.source_run)
    else:
        if args.run_dir is None: parser.error('--run-dir required')
        raise SystemExit(execute(args.run_dir.resolve()))
