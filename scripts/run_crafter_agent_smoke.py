#!/usr/bin/env python3
"""One recorded offline Crafter episode with the existing Gemma worker."""
import argparse
import hashlib
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/BALROG'))

from sdbench.balrog_sglang import play_episode
from sdbench.client import StreamWorkerClient, WorkerError
from sdbench.crafter_worker import local_messages, normalize_worker_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run = json.loads((run_dir / 'run.json').read_text())
    if run['run_type'] != 'smoke' or not 1 <= run['budget']['max_steps'] <= 8:
        raise ValueError('This entrypoint supports only the recorded bounded smoke')
    config = run['config']
    backend = json.loads(Path(config['worker_config']).read_text())
    if backend['method'] != 'ar' or not backend['enable_thinking'] or backend['native_tool_protocol']:
        raise ValueError('Expected thinking AR with plain image-user turns, without tool schemas')
    import crafter
    from balrog.environments.crafter import CrafterLanguageWrapper, get_instruction_prompt
    env = CrafterLanguageWrapper(crafter.Env(seed=config['seed'], size=(256, 256),
                area=(64, 64), view=(9, 9)), task='default', max_episode_steps=run['budget']['max_steps'])
    trajectory = run_dir / 'results/trajectory'
    result = {'run_tag': run['run_tag'], 'run_type': 'smoke', 'state': 'running',
              'check_passed': False, 'exit_code': None, 'logs': run['logs']}
    (run_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupt)
    code = 1
    try:
        with StreamWorkerClient(python='envs/gemma/bin/python', config=config['worker_config'],
                gpu_uuid=config['gpu_uuid'], log_path=run['logs']['worker'],
                output_path=run_dir / 'results/worker.jsonl', cwd=ROOT,
                request_timeout=None) as client, (run_dir / 'results/worker-requests.jsonl').open('x') as out:
            turn = 0
            def infer(payload, actions):
                nonlocal turn
                request = {'request_id': f'{run["run_tag"]}:turn:{turn}', 'benchmark': 'balrog-crafter',
                    'task_id': f'crafter-development-seed{config["seed"]}', 'turn_id': turn,
                    'messages': local_messages(payload['messages'], trajectory / 'images'),
                    'generation': {'max_new_tokens': payload['max_completion_tokens'],
                        'temperature': payload['temperature'], 'repetition_penalty': payload['repetition_penalty']}}
                out.write(json.dumps(request) + '\n')
                out.flush()
                print(f'generating_turn={turn} images={turn + 1}', flush=True)
                started = time.perf_counter()
                try:
                    record = client.send(request)
                except WorkerError as exc:
                    record = exc.record or {'error': {'type': type(exc).__name__, 'message': str(exc)}}
                elapsed = time.perf_counter() - started
                turn += 1
                return normalize_worker_record(record, elapsed, actions)
            result.update(play_episode(env, infer, trajectory, config['model'], get_instruction_prompt(),
                                       seed=config['seed'], max_steps=run['budget']['max_steps']))
            result['worker_session'] = client.worker_session
        passed = (result['model_requests'] > 0 and result['measured_responses'] == result['model_requests']
                  and result['environment_steps'] >= 2 and result['state_changes_observed'] > 0
                  and result['termination'] not in ('model_or_transport_error', 'output_token_limit'))
        result.update(check_passed=passed, state='passed' if passed else 'needs_diagnosis')
        code = 0 if passed else 1
    except BaseException as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        result.update(state='interrupted' if code == 130 else 'failed',
                      error={'type': type(exc).__name__, 'message': str(exc)})
        partial = trajectory / 'episode-summary.json'
        if partial.exists():
            result['partial_episode'] = json.loads(partial.read_text())
        raise
    finally:
        env.close()
        result.update(exit_code=code, finished_at=datetime.now().astimezone().isoformat())
        (run_dir / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
