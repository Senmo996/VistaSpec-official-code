"""Frozen, interleaved offline game episodes using persistent Gemma workers."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from .balrog_games import open_game
from .balrog_sglang import ACTION_INSTRUCTION
from .client import StreamWorkerClient, WorkerError, WorkerResponseError
from .crafter_worker import normalize_worker_record
from .formal_run import (BudgetExpired, RunInterrupted, _signals, canonical_sha256,
                         sha256_file, write_json)
from .metrics import summarize_cycles

ROOT = Path(__file__).resolve().parents[1]
GAMES = ('babyai-goto', 'babyai-pickup', 'babyai-open', 'baba-goto', 'baba-make-win')
METHODS = ('ar', 'eagle3', 'dflash')
COUNT_FIELDS = ('cycle_count', 'verification_cycle_count', 'proposal_count',
                'proposed_path_token_count', 'accepted_verified', 'accepted_committed',
                'committed_token_count')
TIME_FIELDS = ('prefill_seconds', 'decode_seconds', 'model_seconds', 'worker_seconds',
               'preprocess_seconds', 'cleanup_seconds')


def now():
    return datetime.now().astimezone().isoformat()


def directory(path, description):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if not (path / 'README.md').exists():
        (path / 'README.md').write_text(description + '\n')
    return path


def observation_signature(observation):
    img = observation['image'].convert('RGB')
    return canonical_sha256({'image_pixels_sha256': hashlib.sha256(img.tobytes()).hexdigest(),
        'image_size': list(img.size), 'text': dict(observation.get('text', {})),
        'mission': observation.get('mission')})


def schedule(samples, block_size=20):
    if len(samples) != 100 or Counter(s['game'] for s in samples) != Counter(dict.fromkeys(GAMES, 20)):
        raise ValueError('Expected exactly 20 samples of each of the five games')
    if [s['game'] for s in samples] != list(GAMES) * 20:
        raise ValueError('Games must alternate in the frozen five-game order')
    if len({s['task_id'] for s in samples}) != 100 or block_size != 20:
        raise ValueError('Expected unique tasks and the frozen 20-task mixed block')
    return [{'block': i // block_size, 'samples': samples[i:i + block_size],
             'methods': list(METHODS[i // block_size % 3:] + METHODS[:i // block_size % 3])}
            for i in range(0, len(samples), block_size)]


def aggregate(rows):
    """Aggregate counts, never average request acceptance rates or missing timings."""
    result = {'responses': len(rows), 'measured_responses': 0, 'completion_tokens': 0,
              'request_wall_seconds': 0.0, 'timings': {}, 'timing_observations': {},
              'timed_completion_tokens': {}, 'decode_counts': dict.fromkeys(COUNT_FIELDS, 0),
              'metric_responses': 0}
    for row in rows:
        if row.get('measurement_valid'):
            result['measured_responses'] += 1
            result['completion_tokens'] += row.get('completion_tokens') or 0
        result['request_wall_seconds'] += row.get('request_wall_seconds', 0)
        for key in TIME_FIELDS:
            value = row.get('timings', {}).get(key)
            if isinstance(value, (float, int)) and value >= 0:
                result['timings'][key] = result['timings'].get(key, 0.0) + value
                result['timing_observations'][key] = result['timing_observations'].get(key, 0) + 1
                result['timed_completion_tokens'][key] = result['timed_completion_tokens'].get(key, 0) + (row.get('completion_tokens') or 0)
        metrics = row.get('decode_metrics') or {}
        if all(type(metrics.get(k)) is int for k in COUNT_FIELDS):
            result['metric_responses'] += 1
            for key in COUNT_FIELDS:
                result['decode_counts'][key] += metrics[key]
    counts = result['decode_counts']
    result['acceptance_rate'] = (counts['accepted_committed'] / counts['proposed_path_token_count']
                                 if counts['proposed_path_token_count'] else None)
    result['mean_accepted_length'] = (counts['accepted_committed'] / counts['verification_cycle_count']
                                      if counts['verification_cycle_count'] else None)
    seconds = result['timings'].get('model_seconds', 0)
    result['model_tokens_per_second'] = result['timed_completion_tokens'].get('model_seconds', 0) / seconds if seconds else None
    return result


def fatal_error(error):
    if not isinstance(error, WorkerResponseError):
        return True
    response = (error.record or {}).get('response', {})
    detail = response.get('error', {})
    message = str(detail.get('message', '')).lower()
    return (detail.get('stage') in ('load', 'validate', 'cleanup', 'request')
            or any(word in message for word in ('nan', 'non-finite', 'nonfinite',
                       'out of memory', 'cuda error', 'device-side assert', 'illegal memory')))


def run_episode(*, sample, config, infer, output_dir, run_tag, method,
                worker_output, progress=lambda **kw: None, opener=open_game, run_type='formal', resume_from=None):
    """Count model decisions, preserve length/error metrics, stop at the frozen turn limit."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'README.md').write_text('Requests, normalized responses, raw assistant text, events and episode-summary.json; '
        'full token/cycle records are referenced by worker_output and request_id. Images are in [images](images/README.md).\n')
    images = directory(out / 'images', 'PNG observations in chronological order, including the final state.')
    rows, env, steps, invalid = [], None, 0, 0
    termination, success = 'running', False
    started = time.perf_counter()
    metadata = {}
    restored = None

    def checkpoint():
        value = {'run_tag': run_tag, 'run_type': run_type, 'task_id': sample['task_id'],
            'game': sample['game'], 'seed': sample['seed'], 'method': method,
            'termination': termination, 'success': success, 'environment_steps': steps,
            'invalid_actions': invalid, 'max_turns': config['max_turns'],
            'episode_wall_seconds': time.perf_counter() - started + (restored['prior_wall_seconds'] if restored else 0),
            'metrics': aggregate(rows), 'worker_output': str(worker_output),
            'metadata': metadata, 'updated_at': now()}
        if restored:
            value['resume'] = {key: restored[key] for key in ('source', 'source_run_tag', 'start_turn', 'prior_wall_seconds', 'recovery_depth')}
        write_json(out / 'episode-summary.json', value)
        return value

    def save_observation(obs, index):
        path = images / f'observation-{index:03d}.png'
        obs['image'].save(path)
        return path

    try:
        env, obs, metadata = opener(sample['game'], seed=sample['seed'],
            max_steps=config['max_turns'], profiles_path=config['profiles_path'])
        if metadata['max_steps'] != config['max_turns'] or observation_signature(obs) != sample['initial_signature']:
            raise ValueError('Environment limit or seeded initial observation differs from frozen sample')
        messages = [{'role': 'system', 'content': metadata['instructions'] + '\n\n' + ACTION_INSTRUCTION}]
        feedback = ''
        start_turn = 0
        if resume_from is not None:
            from .balrog_resume import restore_episode
            restored = restore_episode(resume_from, sample=sample, config=config, method=method,
                                       env=env, observation=obs, signature=observation_signature)
            rows, messages, obs = restored['rows'], restored['messages'], restored['observation']
            steps, invalid, success = restored['steps'], restored['invalid'], restored['success']
            start_turn = restored['start_turn']
            if restored['feedback']:
                feedback = 'Your previous answer had no single valid action. ' + ACTION_INSTRUCTION
            for index in range(start_turn):
                for old, new in ((Path(resume_from) / f'assistant-{index:03d}.txt', out / f'assistant-{index:03d}.txt'),
                                 (Path(resume_from) / 'images' / f'observation-{index:03d}.png', images / f'observation-{index:03d}.png')):
                    if not old.is_file():
                        raise ValueError('Missing archived prefix artifact: ' + str(old))
                    new.symlink_to(old.resolve())
        checkpoint()
        with (out / 'requests.jsonl').open('x') as requests, (out / 'responses.jsonl').open('x') as responses, (out / 'events.jsonl').open('x') as events:
            if restored:
                for handle, values in ((requests, restored['requests']), (responses, rows), (events, restored['events'])):
                    for value in values:
                        handle.write(json.dumps(value, allow_nan=False) + '\n')
                    handle.flush()
            for turn in range(start_turn, config['max_turns']):
                image_path = save_observation(obs, turn)
                texts = [v for v in obs.get('text', {}).values() if isinstance(v, str) and v]
                if feedback:
                    texts.append(feedback)
                messages.append({'role': 'user', 'content': [
                    {'type': 'text', 'text': 'Current observation:\n' + '\n\n'.join(texts)},
                    {'type': 'image', 'path': str(image_path), 'sha256': sha256_file(image_path)}]})
                request = {'request_id': f'{run_tag}:{method}:{sample["task_id"]}:{turn}',
                    'benchmark': 'balrog-' + sample['game'], 'task_id': sample['task_id'],
                    'turn_id': turn, 'messages': messages, 'generation': config['generation']}
                requests.write(json.dumps(request, allow_nan=False) + '\n')
                requests.flush()
                progress(task_id=sample['task_id'], game=sample['game'], method=method,
                         turn=turn + 1, stage='generating')
                begin, error, record = time.perf_counter(), None, {}
                try:
                    record = infer(request)
                except WorkerError as exc:
                    error, record = exc, exc.record or {}
                elapsed = time.perf_counter() - begin
                row = normalize_worker_record(record, elapsed, metadata['actions'])
                row.pop('raw_worker_record')
                row.update(turn=turn + 1, request_id=request['request_id'], worker_output=str(worker_output), execution_segment=run_tag)
                if error:
                    row.update(error={'type': type(error).__name__, 'message': str(error)}, status='error')
                    row['measurement_valid'] = bool(record.get('response', {}).get('output_token_ids') or row['timings'].get('model_seconds'))
                    if record.get('cycles'):
                        try:
                            row['decode_metrics'] = summarize_cycles(record['cycles'])
                        except ValueError:
                            row['metric_integrity'] = 'invalid; raw trace retained'
                rows.append(row)
                responses.write(json.dumps(row, allow_nan=False) + '\n')
                responses.flush()
                (out / f'assistant-{turn:03d}.txt').write_text(record.get('response', {}).get('output_text', ''))
                print(json.dumps({'task_id': sample['task_id'], 'method': method, 'turn': turn + 1,
                    'tokens': row['completion_tokens'], 'finish': row['finish_reason'], 'action': row['action']}), flush=True)
                if row['finish_reason'] == 'length':
                    termination = 'output_token_limit'
                elif error or row['status'] == 'error':
                    detail = str(record.get('response', {}).get('error', {}).get('message', '')).lower()
                    termination = 'context_token_limit' if 'context budget' in detail else 'model_error'
                else:
                    messages.append({'role': 'assistant', 'content': row['content'],
                                     'reasoning_content': row['reasoning']})
                    if row['action'] is None:
                        invalid += 1
                        feedback = 'Your previous answer had no single valid action. ' + ACTION_INSTRUCTION
                    else:
                        feedback = ''
                        action_start = time.perf_counter()
                        obs, reward, done, truncated, info = env.step(row['action'])
                        steps += 1
                        success = success or float(reward) > 0
                        event = {'turn': turn + 1, 'action': row['action'], 'reward': float(reward),
                            'terminated': bool(done), 'truncated': bool(truncated),
                            'environment_seconds': time.perf_counter() - action_start,
                            'observation_signature': observation_signature(obs)}
                        events.write(json.dumps(event, allow_nan=False) + '\n')
                        events.flush()
                        if done or truncated:
                            termination = 'environment_terminated' if done else 'environment_step_limit'
                checkpoint()
                progress(task_id=sample['task_id'], game=sample['game'], method=method,
                         turn=turn + 1, stage='response_saved', tokens=row['completion_tokens'])
                if error and fatal_error(error):
                    raise error
                if termination != 'running':
                    break
            if termination == 'running':
                termination = 'turn_limit'
            save_observation(obs, turn + 1)
        return checkpoint()
    except BaseException as exc:
        termination = ('budget_exhausted' if isinstance(exc, BudgetExpired) else 'interrupted'
                       if isinstance(exc, (KeyboardInterrupt, RunInterrupted)) else 'infrastructure_error')
        write_json(out / 'error.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        checkpoint()
        if env is not None:
            env.close()


def summarize_run(run_dir, run, *, state, active=None, exit_code=None, error=None):
    episodes, rows = [], []
    for path in sorted((run_dir / 'results/episodes').glob('*/*/episode-summary.json')):
        ep = json.loads(path.read_text())
        episodes.append(ep)
        response_file = path.parent / 'responses.jsonl'
        if response_file.exists():
            # Parallel controllers may observe the final record mid-write.
            # Only complete LF-terminated records belong to this snapshot.
            snapshot = response_file.read_text()
            complete = snapshot[:snapshot.rfind('\n') + 1]
            for line in complete.splitlines():
                if line:
                    row = dict(json.loads(line), method=ep['method'], game=ep['game'])
                    row.setdefault('execution_segment', ep.get('run_tag', run['run_tag']))
                    rows.append(row)
    completed = [e for e in episodes if e['termination'] in (
        'environment_terminated', 'environment_step_limit', 'turn_limit', 'output_token_limit', 'context_token_limit', 'model_error')]
    summary = {'run_tag': run['run_tag'], 'run_type': 'formal', 'state': state, 'exit_code': exit_code,
        'expected_samples': 100, 'expected_episodes': 300, 'started_episodes': len(episodes),
        'completed_episodes': len(completed), 'active': active, 'updated_at': now(),
        'metrics': aggregate(rows), 'per_method': {}, 'per_game_method': {},
        'termination_counts': dict(Counter(e['termination'] for e in episodes)),
        'results': 'results/episodes', 'raw_worker_records': 'results/workers',
        'metric_scope': 'All observed responses, including invalid actions, failed and truncated episodes; warmup excluded',
        'timing_scope': 'worker/model timing excludes loading; episode wall includes environment and archival overhead; no unequal-work speedup claim',
        'error': error, 'logs': run['logs']}
    for method in METHODS:
        summary['per_method'][method] = aggregate([r for r in rows if r['method'] == method])
        summary['per_method'][method]['completed_episodes'] = sum(e['method'] == method for e in completed)
        for game in GAMES:
            summary['per_game_method'][f'{game}/{method}'] = aggregate([r for r in rows if r['method'] == method and r['game'] == game])
    if run.get('continuation'):
        recovery = run['continuation']
        summary['continuation'] = {key: recovery[key] for key in ('source_run', 'source_run_tag', 'original_deadline')}
        summary['continuation']['inherited_completed_episodes'] = len(recovery['inherited_completed'])
        summary['continuation']['new_completed_episodes'] = len(completed) - len(recovery['inherited_completed'])
        summary['per_execution_segment'] = {}
        for segment in sorted({r['execution_segment'] for r in rows}):
            segment_rows = [r for r in rows if r['execution_segment'] == segment]
            summary['per_execution_segment'][segment] = {
                'metrics': aggregate(segment_rows),
                'per_method': {method: aggregate([r for r in segment_rows if r['method'] == method]) for method in METHODS},
                'target_split_layer': recovery['execution_segments'].get(segment, run['workers'])['ar']['target_split_layer']}
        summary['timing_scope'] += '; placement changed during recovery: compare per_execution_segment, not pooled speed ratios'
    write_json(run_dir / 'summary.json', summary)
    return summary


def execute(run_dir):
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / 'run.json').read_text())
    if run['run_type'] != 'formal':
        raise ValueError('Formal run required')
    for name, digest in json.loads((run_dir / 'seal.json').read_text()).items():
        if sha256_file(run_dir / name) != digest:
            raise ValueError('Frozen input changed: ' + name)
    for name, digest in run['source_hashes'].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError('Source changed: ' + name)
    samples = [json.loads(line) for line in (run_dir / 'samples.jsonl').read_text().splitlines()]
    blocks = schedule(samples)
    config = json.loads((run_dir / 'config.json').read_text())
    config['profiles_path'] = str(run_dir / 'profiles.json')
    state, code, active, error = 'running', 1, None, None
    with (run_dir / 'started.json').open('x') as handle:
        json.dump({'started_at': now(), 'pid': __import__('os').getpid()}, handle)
    def progress(**value):
        nonlocal active
        active = dict(value, updated_at=now())
        write_json(run_dir / 'live.json', active)
    try:
        deadline = config['absolute_deadline']
        remaining = 0 if deadline is None else datetime.fromisoformat(deadline).timestamp() - time.time()
        if deadline is not None and remaining <= 0:
            raise BudgetExpired('Original cumulative budget expired')
        with _signals(remaining), Path(run['logs']['wait']).open('x') as wait_log:
            for block in blocks:
                for method in block['methods']:
                    from scripts.decode.run_decode_matrix import wait_gpu
                    progress(method=method, block=block['block'], stage='waiting_gpu')
                    wait_gpu(config['gpu_uuid'], 65000, 600, wait_log)
                    key = f'block-{block["block"]:02d}-{method}'
                    raw_output = run_dir / f'results/workers/{key}.jsonl'
                    log_path = Path(run['logs']['launcher']).with_suffix(f'.{key}.worker.log')
                    client = StreamWorkerClient(python='envs/gemma/bin/python',
                        config=run_dir / f'workers/{method}.json', gpu_uuid=config['gpu_uuid'],
                        log_path=log_path, output_path=raw_output, cwd=ROOT, request_timeout=None)
                    known_response_errors, consecutive_model_errors = 0, 0
                    client.__enter__()
                    try:
                        progress(method=method, block=block['block'], stage='loading_and_warmup')
                        warmup = json.loads(json.dumps(config['warmup']))
                        warmup['request_id'] = f'{run["run_tag"]}:{key}:warmup'
                        warmup['generation'].update(temperature=0.0, repetition_penalty=1.0)
                        client.send(warmup)
                        for sample in block['samples']:
                            directory(run_dir / f'results/episodes/{method}', 'One directory per frozen task; see ../README.md for layout.')
                            episode = run_episode(sample=sample, config=config, infer=client.send,
                                output_dir=run_dir / f'results/episodes/{method}/{sample["task_id"]}',
                                run_tag=run['run_tag'], method=method, worker_output=raw_output, progress=progress)
                            if episode['termination'] in ('model_error', 'context_token_limit'):
                                known_response_errors += 1
                            consecutive_model_errors = consecutive_model_errors + 1 if episode['termination'] == 'model_error' else 0
                            if consecutive_model_errors >= 3:
                                raise RuntimeError('Three consecutive model errors; stopping for diagnosis')
                            summarize_run(run_dir, run, state=state, active=active)
                    finally:
                        worker_code = client.close()
                        write_json(run_dir / f'results/workers/{key}.exit.json', {
                            'exit_code': worker_code, 'known_response_errors': known_response_errors,
                            'worker_session': client.worker_session, 'finished_at': now(), 'log': str(log_path)})
                    if worker_code not in (0, 1) or (worker_code == 1 and not known_response_errors):
                        raise RuntimeError(f'Unexpected worker exit {worker_code}')
        code, state = 0, 'completed'
    except BudgetExpired as exc:
        code, state, error = 75, 'budget_exhausted', str(exc)
    except (KeyboardInterrupt, RunInterrupted) as exc:
        code, state, error = 130, 'interrupted', str(exc)
    except BaseException as exc:
        code, state, error = 1, 'diagnosis_required', {'type': type(exc).__name__, 'message': str(exc)}
        import traceback
        traceback.print_exc()
    finally:
        summary = summarize_run(run_dir, run, state=state, active=active, exit_code=code, error=error)
        if code == 0 and summary['completed_episodes'] != 300:
            code = 1
            summarize_run(run_dir, run, state='diagnosis_required', active=active, exit_code=code,
                          error='Incomplete matrix at successful exit')
        progress(stage=state, exit_code=code)
    return code
