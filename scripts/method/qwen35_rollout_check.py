"""Check the Qwen3.5 collection path on adjacent short and long development prompts."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import write, now
from sdbench.contracts import validate_response
from sdbench.sokoban_agent import parse_action, task_only_fixture
from scripts.method.qwen35_baselines import Baselines, torch
from scripts.method.qwen35_history import RolloutHistory


def check(out, run):
    source = Path(run['task_file'])
    lines = source.read_text().splitlines()
    backend = Baselines(run['matrix'], ['ar', 'dflash'])
    history = RolloutHistory()
    evidence = []
    task_prompt_only = run['matrix'].get('task_prompt_only', False)
    final_action_line = run['matrix'].get('final_action_line', False)
    for turn, limit in run['cases']:
        query = json.loads(lines[turn])['conditions']['full_history']
        if task_prompt_only:
            query = task_only_fixture(query, final_action_line=final_action_line)
        query['generation']['max_new_tokens'] = limit
        # Use the same recorded observations and prior actions for all three calls.
        for label in (['cached_dflash'] if turn in (run['cases'][0][0], run['cases'][2][0])
                      else ['cached_dflash', 'cold_dflash', 'cold_ar']):
            method = 'ar' if label == 'cold_ar' else 'dflash'
            start = time.perf_counter()
            row = backend.generate(method, query, 'sokoban',
                                   history=history if label=='cached_dflash' else None, record_cycles=True)
            wall = time.perf_counter() - start
            tokens = row['tokens']
            answer = backend.visible_answer(tokens)
            validate_response(dict(request_id=query['request_id'], backend='qwen35-fp32', method=method,
                              model='Qwen/Qwen3.5-9B', status='ok', metrics={}, timings=row['timings'],
                              stop_reason=row['stop_reason'], output_token_ids=tokens, output_text=answer),
                              request=query, cycles=row.pop('cycles'))
            evidence.append(dict(turn=turn, label=label, wall_seconds=wall, visible_answer=answer, **row))
            write(out/'results/checks.json', evidence)
            action = None
            if row['stop_reason'] == 'eos':
                try:
                    action = parse_action(answer, task_prompt_only=task_prompt_only, final_action_line=final_action_line)
                except ValueError as exc:
                    evidence[-1]['action_parse_error'] = str(exc)
            warm_turn = turn in (run['cases'][1][0], run['cases'][3][0])
            if label=='cached_dflash':
                reference = (tokens, row['stop_reason'], action)
                if warm_turn != (row['reused_prompt_tokens'] > 0):
                    raise ValueError('Unexpected prompt cache hit or miss')
                if warm_turn and not row['cached_images']:
                    raise ValueError('Expected verified historical vision features')
            elif reference != (tokens, row['stop_reason'], action):
                raise ValueError(f'Output differs for turn {turn}, {label}')
            evidence[-1]['action'] = action
            write(out/'results/checks.json', evidence)
            print(now(), turn, label, len(tokens), row.get('reused_prompt_tokens'), round(wall,2), flush=True)
    if not any(r['rejected_cycles'] > 0 for r in evidence if r['label']=='cached_dflash'):
        raise ValueError('Development fixtures did not exercise DFlash rejection')
    return dict(calls=len(evidence), history_source='frozen adjacent development requests', checks='results/checks.json',
                peak_gpu_bytes=[torch.cuda.max_memory_allocated(i) for i in (0,1)])


if __name__ == '__main__':
    out = Path(sys.argv[1])
    run = json.loads((out/'run.json').read_text())
    try:
        result = check(out, run)
    except BaseException as exc:
        write(out/'summary.json', dict(run_tag=out.name, run_type='smoke', state='failed', exit_code=1,
                                      check_passed=False, error=str(exc), finished_at=now(), logs=run['logs']))
        raise
    write(out/'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed', exit_code=0,
                                  check_passed=True, finished_at=now(), logs=run['logs'], **result))
