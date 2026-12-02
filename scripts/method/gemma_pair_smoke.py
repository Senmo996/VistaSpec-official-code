"""Two-GPU recovery smoke: actual failed requests and a near-limit capacity probe."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method import runs
from scripts.method.gemma_sd_check import config, PYTHON
from scripts.method.gemma_formal import METHODS, RECTIFIERS, gpu_table, active_project_gpus

PARENT = ROOT / 'outputs/experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17'


def prepare():
    table = gpu_table()
    assert not ({2, 3} & active_project_gpus(table)) and all(table[g]['memory'] < 500 for g in (2, 3))
    requests = []
    for p in map(Path, json.loads((PARENT / 'run.json').read_text())['jobs']['formal']):
        r = json.loads((p / 'run.json').read_text())
        if r['benchmark'] == 'osworld':
            continue
        live = json.loads((p / 'results/live.json').read_text())['current']
        task = live.get('task', live.get('task_id'))
        q = json.loads((p / 'episodes' / task / 'requests.jsonl').read_text().splitlines()[-1])
        requests.append(dict(benchmark=r['benchmark'], source=str(p), request=q))
    out, run = runs.archive('smoke', 'gemma-paired-long-recovery', 'profile')
    directory(out / 'results', '# results\n\nrecords.jsonl contains bounded long-request checks, inputs.json the exact '
              'requests and summary.json the validation. No formal speed measurements are reused from this run.')
    run.update(purpose='Validate two-GPU Gemma on all three actual failed long requests and a 57K-token capacity probe; '
               'AR, EAGLE-3, DFlash and complete ReTurn share the same split target.',
               gpu_indices=[2, 3], gpu_uuids=[table[g]['uuid'] for g in (2, 3)], target_split_layer=24,
               configs={m: dict(config(m, RECTIFIERS), target_split_layer=24) for m in METHODS},
               requests=requests, seed=0, source_parent=str(PARENT),
               budget=dict(gpu_count=2, project_gpu_limit=5, actual_failed_requests=3, synthetic_requests=1,
                           decode_tokens_per_method=64, retries=0, wall_clock_limit=None),
               acceptance='Paired tiny-model checks pass; three failed prompts complete with DFlash; five methods '
               'complete on the largest failed prompt and on the near-limit probe. Finite outputs/timings and no OOM.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in
                              [Path(__file__), *sorted((ROOT / 'sdbench').rglob('*.py'))]})
    runs.seal(out, run, [PYTHON, '-B', '-u', __file__, 'execute', '--run-dir', out])
    runs.launch(out, run)
    print(json.dumps(dict(run_dir=str(out), logs=run['logs'], tmux_session=run['tmux_session'])))


def execute(out):
    run = json.loads((out / 'run.json').read_text()); code, error, records = 1, None, []
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(run['gpu_uuids'])
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    try:
        for path, sha in run['source_hashes'].items():
            assert digest(ROOT / path) == sha, path
        subprocess.run([str(PYTHON), '-B', '-m', 'unittest', 'tests.test_gemma_placement', '-v'], check=True, cwd=ROOT)
        import torch
        from sdbench.backends.gemma import GemmaBackend
        from sdbench.runtime import prepare_messages
        base = GemmaBackend(run['configs']['eagle3'])
        backends = {m: base if m == 'eagle3' else base.sibling(run['configs'][m]) for m in METHODS}

        def length(q):
            messages, _ = prepare_messages(q['messages'])
            inputs = base.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt',
                add_generation_prompt=True, enable_thinking=False,
                processor_kwargs={'padding': False, 'truncation': False, 'return_mm_token_type_ids': True})
            return int(inputs['input_ids'].shape[1])

        plans = []
        for item in run['requests']:
            methods = METHODS if item['benchmark'] == 'crafter' else ('dflash',)
            plans.append(dict(name=item['benchmark'] + '-failed', request=item['request'], methods=list(methods)))
        probe = deepcopy(next(x['request'] for x in run['requests'] if x['benchmark'] == 'crafter'))
        n = length(probe)
        # Synthetic capacity input only; never used as an evaluation trajectory.
        probe['messages'][-2]['content'] += ' x' * (57000 - n)
        probe['request_id'] += ':capacity-probe'
        n = length(probe)
        if not 56000 <= n <= 57344:
            raise ValueError(f'Unexpected capacity probe length: {n}')
        plans.append(dict(name='near-limit-synthetic', request=probe, methods=list(METHODS)))
        write(out / 'results/inputs.json', plans, exclusive=True)
        with (out / 'results/records.jsonl').open('x') as f:
            for item in plans:
                for method in item['methods']:
                    q = dict(item['request'], generation=dict(max_new_tokens=64, temperature=0., repetition_penalty=1.))
                    for g in (0, 1):
                        torch.cuda.reset_peak_memory_stats(g)
                    print(now(), 'start', item['name'], method, flush=True)
                    response, _ = backends[method].generate(q)
                    record = dict(name=item['name'], method=method, response=response,
                                  peak_allocated_bytes=[torch.cuda.max_memory_allocated(g) for g in (0, 1)])
                    records.append(record);f.write(json.dumps(record) + '\n');f.flush()
                    backends[method].release_idle_resources()
                    print(now(), 'passed', item['name'], method, response['metadata']['input_token_count'],
                          'tokens', 'peak_GiB', [round(v / 2**30, 2) for v in record['peak_allocated_bytes']], flush=True)
        assert len(records) == 12
        code = 0
    except BaseException as exc:
        traceback.print_exc();error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='smoke', state='completed' if code == 0 else 'failed',
          exit_code=code, check_passed=code == 0, finished_at=now(), logs=run['logs'], error=error,
          completed=len(records), planned=12, raw_results=str(out / 'results/records.jsonl')))
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        raise SystemExit(execute(args.run_dir))
