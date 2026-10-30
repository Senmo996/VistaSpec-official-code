"""Frozen ALFWorld evaluation sampling, completion gates, and episode execution.

The episode protocol matches the development runner. This separate module avoids
changing either running experiment's sealed implementation.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, write, now, digest
from scripts.alfworld.alfworld_text import TASK_TYPES, SYSTEM, open_game, public_observation, observation_message, signature
from sdbench.balrog_sglang import ACTION_INSTRUCTION
from sdbench.balrog_formal import aggregate, fatal_error
from sdbench.client import WorkerError

METHODS = ('ar', 'eagle3', 'dflash')
TERMINAL = {'environment_terminated', 'output_token_limit', 'context_token_limit', 'turn_limit', 'model_error'}


def read(path):
    return json.loads(Path(path).read_text())


def select_samples(dataset, count=100, seed=20261024):
    """Proportional, deterministic sampling of official unseen tasks, without model scores."""
    dataset = Path(dataset)
    manifest = read(dataset / 'manifest.json')
    groups = {t: [] for t in TASK_TYPES}
    exclusions = []
    for name in manifest['games']:
        parts = Path(name).parts
        if 'valid_unseen' not in parts:
            continue
        kind = next((t for t in TASK_TYPES if any(p.startswith(t + '-') for p in parts)), None)
        data = read(dataset / name)
        if kind is None or 'movable' in name or 'Sliced' in name or data.get('solvable') is not True:
            exclusions.append(name)
            continue
        if digest(dataset / name) != manifest['files'][name]['sha256']:
            raise ValueError('Source game changed: ' + name)
        groups[kind].append(name)
    total = sum(map(len, groups.values()))
    if not 0 < count <= total or any(not v for v in groups.values()):
        raise ValueError('Insufficient eligible unseen tasks or missing task type')
    quota = {k: count * len(v) // total for k, v in groups.items()}
    ranked = sorted(groups, key=lambda k: (-(count * len(groups[k]) % total), TASK_TYPES.index(k)))
    for kind in ranked[:count - sum(quota.values())]:
        quota[kind] += 1
    selected = {}
    for kind, paths in groups.items():
        paths.sort(key=lambda p: (hashlib.sha256(f'{seed}:{p}'.encode()).hexdigest(), p))
        selected[kind] = paths[:quota[kind]]
    ordered = []
    for i in range(max(quota.values())):
        for kind in TASK_TYPES:
            if i < len(selected[kind]):
                name = selected[kind][i]
                ordered.append({'task_id': 'alfworld-' + hashlib.sha256(name.encode()).hexdigest()[:16],
                    'task_type': kind, 'split': 'valid_unseen', 'seed': seed,
                    'gamefile': str(dataset / name), 'gamefile_relative': name,
                    'gamefile_sha256': manifest['files'][name]['sha256']})
    if len(ordered) != count or len({s['task_id'] for s in ordered}) != count:
        raise ValueError('Sampling cardinality or uniqueness failed')
    audit = {'seed': seed, 'split': 'valid_unseen', 'eligible_count': total,
        'eligible_by_type': {k: len(v) for k, v in groups.items()}, 'selected_by_type': quota,
        'selected_count': count, 'excluded': exclusions,
        'rule': 'Proportional largest-remainder quotas; within-type SHA256(seed:path) order; interleave task types',
        'model_outputs_used': False, 'limitation': '100-task frozen subset, not the full 134-task official result'}
    return ordered, audit


def jobs_for(samples, block_size=5):
    jobs = []
    for block, start in enumerate(range(0, len(samples), block_size)):
        methods = METHODS[block % 3:] + METHODS[:block % 3]
        for method in methods:
            jobs.append({'key': f'block-{block:03d}-{method}', 'block': block, 'method': method,
                         'task_ids': [s['task_id'] for s in samples[start:start + block_size]]})
    return jobs


def exit_status(path):
    path = Path(path)
    if not path.exists():
        return None
    fields = dict(line.split('=', 1) for line in path.read_text().splitlines() if '=' in line)
    if 'exit_code' not in fields or not fields.get('finished_at'):
        raise ValueError('Malformed final status: ' + str(path))
    return int(fields['exit_code'])


def completion_gate(summary, code, kind):
    """A live process/complete-looking count alone never authorizes the next run."""
    if code is None:
        return False
    if code != 0 or summary.get('exit_code') != 0:
        raise RuntimeError(kind + ' prerequisite exited unsuccessfully')
    if summary.get('state') != 'completed':
        raise RuntimeError(kind + ' prerequisite has no successful completed summary')
    if kind == 'balrog':
        if summary.get('completed_episodes') != 300 or any(
                summary.get('per_method', {}).get(m, {}).get('completed_episodes') != 100 for m in METHODS):
            raise RuntimeError('BALROG is missing terminal episodes')
    elif kind == 'alfworld':
        if summary.get('check_passed') is not True or summary.get('decode_check', {}).get('passed') is not True:
            raise RuntimeError('ALFWorld development validation did not pass')
        episodes = summary.get('episodes', {})
        if set(episodes) != set(METHODS) or any(not e.get('closed_loop') or e.get('termination') not in TERMINAL - {'model_error'} for e in episodes.values()):
            raise RuntimeError('ALFWorld is missing a complete three-method closed loop')
    else:
        raise ValueError('Unknown prerequisite kind')
    return True


def episode(*, output_dir, run, sample, method, worker, progress=lambda **kw: None, resume_from=None):
    """Same messages, parser, actions and stopping policy as the verified smoke."""
    started = time.perf_counter()
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'README.md').write_text('# ALFWorld episode\n\nRequests, responses, assistant text and environment events are chronological. '
        '[episode-summary.json](episode-summary.json) gives termination, task outcome, timing and raw worker references. No subdirectories.\n')
    sample_type = run['run_type']
    env, rows, steps, invalid = None, [], 0, 0
    termination, success, feedback = 'running', False, ''
    restored = None
    first_retry = len(worker.retry_rows)
    messages = [{'role': 'system', 'content': SYSTEM}]
    def checkpoint():
        retries = worker.retry_rows[first_retry:]
        value = {'run_tag': run['run_tag'], 'run_type': sample_type, 'task_id': sample['task_id'],
            'task_type': sample['task_type'], 'split': sample['split'], 'seed': sample['seed'], 'method': method,
            'termination': termination, 'success': success, 'responses': len(rows), 'environment_steps': steps,
            'invalid_actions': invalid, 'episode_wall_seconds': time.perf_counter() - started,
            'metrics': aggregate(rows + retries), 'closed_loop': steps > 0 and any(r.get('environment_steps_before', 0) > 0 for r in rows),
            'oom_restarts': len(retries), 'updated_at': now()}
        if restored:
            value['episode_wall_seconds'] += restored['prior_wall_seconds']
            value['resume'] = {k: restored[k] for k in ('source', 'source_run_tag', 'start_turn', 'prior_wall_seconds', 'pending_request_id')}
        write(folder / 'episode-summary.json', value)
        return value
    checkpoint()
    try:
        env, state, obs = open_game(sample, run['dataset'])
        if signature(obs) != sample['initial_signature']:
            raise ValueError('Initial observation differs from the frozen sample')
        start_turn = 0
        if resume_from is not None:
            from scripts.success_subset.screening_recovery import restore_alfworld
            restored = restore_alfworld(resume_from, sample=sample, run=run, method=method, env=env, observation=obs)
            rows, messages, obs = restored['rows'], restored['messages'], restored['observation']
            steps, invalid, feedback = restored['steps'], restored['invalid'], restored['feedback']
            start_turn = restored['start_turn']
            for turn in range(start_turn):
                path = Path(resume_from) / f'assistant-{turn:03d}.txt'
                if not path.is_file():
                    raise ValueError('Missing archived assistant response')
                (folder / path.name).symlink_to(path.resolve())
        with (folder / 'requests.jsonl').open('x') as reqs, (folder / 'responses.jsonl').open('x') as resps, (folder / 'events.jsonl').open('x') as events:
            if restored:
                for handle, values in ((reqs, restored['requests']), (resps, rows), (events, restored['events'])):
                    for value in values:
                        handle.write(json.dumps(value, allow_nan=False) + '\n')
                    handle.flush()
            for turn in range(start_turn, run['max_turns']):
                messages.append(observation_message(obs, feedback))
                request = {'request_id': f'{run["run_tag"]}:{method}:{sample["task_id"]}:{turn}',
                    'benchmark': 'alfworld-text', 'task_id': sample['task_id'], 'turn_id': turn,
                    'messages': messages, 'generation': run['generation']}
                reqs.write(json.dumps(request, allow_nan=False) + '\n'); reqs.flush()
                progress(stage='generating', task_id=sample['task_id'], method=method, turn=turn + 1, environment_steps=steps)
                start, error, record, raw = time.perf_counter(), None, {}, str(worker.output)
                try:
                    record, elapsed, raw = worker.send(request)
                except WorkerError as exc:
                    error, record, elapsed = exc, exc.record or {}, time.perf_counter() - start
                    raw = str(worker.output)
                from sdbench.crafter_worker import normalize_worker_record
                row = normalize_worker_record(record, elapsed, obs['actions'])
                row.pop('raw_worker_record')
                row.update(request_id=request['request_id'], turn=turn + 1, worker_output=raw, environment_steps_before=steps)
                if error:
                    row['error'] = {'type': type(error).__name__, 'message': str(error)}
                rows.append(row)
                resps.write(json.dumps(row, allow_nan=False) + '\n'); resps.flush()
                (folder / f'assistant-{turn:03d}.txt').write_text(record.get('response', {}).get('output_text', ''))
                if row['finish_reason'] == 'length':
                    termination = 'output_token_limit'
                elif error or row['status'] == 'error':
                    detail = str(record.get('response', {}).get('error', {}).get('message', '')).lower()
                    termination = 'context_token_limit' if 'context budget' in detail else 'model_error'
                else:
                    messages.append({'role': 'assistant', 'content': row['content'], 'reasoning_content': row['reasoning']})
                    if row['action'] is None:
                        invalid += 1
                        feedback = 'Your previous answer had no single admissible action. ' + ACTION_INSTRUCTION
                    else:
                        feedback = ''
                        begin = time.perf_counter()
                        state, reward, done = env.step(row['action'])
                        steps += 1
                        obs = public_observation(state)
                        success = bool(state['won'])
                        events.write(json.dumps({'turn': turn + 1, 'action': row['action'], 'reward': float(reward),
                            'done': bool(done), 'won': success, 'environment_seconds': time.perf_counter() - begin,
                            'observation': obs, 'observation_signature': signature(obs)}, allow_nan=False) + '\n'); events.flush()
                        if done:
                            termination = 'environment_terminated'
                checkpoint()
                print(json.dumps({'method': method, 'task_id': sample['task_id'], 'turn': turn + 1,
                    'tokens': row['completion_tokens'], 'finish': row['finish_reason'], 'action': row['action'], 'termination': termination}), flush=True)
                if error and fatal_error(error):
                    raise error
                if termination != 'running':
                    break
            if termination == 'running':
                termination = 'turn_limit'
        return checkpoint()
    except BaseException as exc:
        termination = 'infrastructure_error'
        write(folder / 'error.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        checkpoint()
        if env is not None:
            env.close()


def merge_metrics(metrics):
    result = aggregate([])
    for item in metrics:
        for key in ('responses', 'measured_responses', 'completion_tokens', 'request_wall_seconds', 'metric_responses'):
            result[key] += item.get(key, 0)
        for key in ('timings', 'timing_observations', 'timed_completion_tokens', 'decode_counts'):
            for name, value in item.get(key, {}).items():
                result[key][name] = result[key].get(name, 0) + value
    c = result['decode_counts']
    result['acceptance_rate'] = c['accepted_committed'] / c['proposed_path_token_count'] if c['proposed_path_token_count'] else None
    result['mean_accepted_length'] = c['accepted_committed'] / c['verification_cycle_count'] if c['verification_cycle_count'] else None
    seconds = result['timings'].get('model_seconds', 0)
    result['model_tokens_per_second'] = result['timed_completion_tokens'].get('model_seconds', 0) / seconds if seconds else None
    return result


def summarize(out, run, state, **extra):
    episodes = [read(p) for p in sorted((out / 'results/episodes').glob('*/*/episode-summary.json'))]
    expected = {(s['task_id'], m) for s in read(out / 'samples.json') for m in METHODS}
    if len({(e['task_id'], e['method']) for e in episodes}) != len(episodes) or any(
            e.get('run_type') != 'formal' or (e['task_id'], e['method']) not in expected for e in episodes):
        raise ValueError('Duplicate, unexpected or non-formal result encountered')
    completed = [e for e in episodes if e['termination'] in TERMINAL]
    methods = {}
    for method in METHODS:
        current = [e for e in episodes if e['method'] == method]
        done = [e for e in completed if e['method'] == method]
        methods[method] = {**merge_metrics([e['metrics'] for e in current]),
            'completed_episodes': len(done), 'successful_episodes': sum(e['success'] for e in done),
            'success_rate_completed': sum(e['success'] for e in done) / len(done) if done else None,
            'episode_wall_seconds': sum(e['episode_wall_seconds'] for e in current)}
    value = {'run_tag': run['run_tag'], 'run_type': 'formal', 'state': state,
        'expected_samples': 100, 'expected_episodes': 300, 'started_episodes': len(episodes), 'completed_episodes': len(completed),
        'per_method': methods, 'metrics': merge_metrics([e['metrics'] for e in episodes]),
        'termination_counts': dict(Counter(e['termination'] for e in episodes)), 'updated_at': now(),
        'results': 'results/episodes', 'raw_worker_records': 'results/workers', 'logs': run['logs'],
        'metric_scope': 'All real episode attempts including invalid actions, truncations and OOM retry costs; warmup excluded',
        'timing_scope': 'Model/worker seconds exclude loading; episode wall includes initialization, environment, retry loading and archival. Different histories are not equal-work speedups.',
        'subset': '100 frozen valid_unseen tasks, not the complete ALFWorld benchmark', **extra}
    write(out / 'summary.json', value)
    return value
