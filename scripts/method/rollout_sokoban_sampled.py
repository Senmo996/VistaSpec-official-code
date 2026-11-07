"""Non-looping Sokoban histories for method evaluation: closed-loop episodes whose replies are *sampled*.

prepare --run-type smoke|formal [--tasks N] [--gpus 0,1,...]   archive a run and start it in tmux
execute --run-dir DIR                                           run all GPU lanes (called by the launcher)

Greedy Qwen2.5-VL-7B loops on Sokoban: almost every late reply repeats an earlier reply verbatim, which
inflates any history-copying drafter. Here the same fixed maps, prompt and episode driver
(sdbench/sokoban_agent.py) are used, but every reply is sampled (temperature/top-p below) by
scripts/method/sampling_worker.py, one process per GPU. The frozen per-turn requests keep the greedy
generation block, so they can later be replayed and measured with greedy decoding on these histories.
Controller interpreter: envs/sokoban; sampling interpreter: envs/qwen-msd.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

DATA = ROOT / 'outputs/data/sokoban/vagen-6x6-box1-min5-v1'
SAMPLING = dict(temperature=0.7, top_p=0.9, max_new_tokens=2048, seed=20261107)
MAX_TURNS = 64


class SamplingClient:
    def __init__(self, gpu, log_path):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        self.log = open(log_path, 'x')
        self.proc = subprocess.Popen([str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', str(ROOT / 'scripts/method/sampling_worker.py'),
                                      '--temperature', str(SAMPLING['temperature']), '--top-p', str(SAMPLING['top_p']),
                                      '--max-new-tokens', str(SAMPLING['max_new_tokens']), '--seed', str(SAMPLING['seed'])],
                                     cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True)
        ready = json.loads(self.proc.stdout.readline() or 'null')
        if not ready or not ready.get('ready'):
            raise RuntimeError('sampling worker failed to start; see ' + log_path)

    def __call__(self, request):
        self.proc.stdin.write(json.dumps(request) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('sampling worker exited; see its log')
        return json.loads(line)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=120)
        self.log.close()


def lane(path, index):
    from sdbench.sokoban_agent import run_episode
    out = Path(path)
    run = json.loads((out / 'run.json').read_text())
    gpu = run['gpus'][index]
    mine = run['samples'][index::len(run['gpus'])]
    prefix = run['logs']['launcher'].removesuffix('.launcher.log')
    done, failed, client = 0, [], None
    try:
        client = SamplingClient(gpu, prefix + f'.lane{index}.sampling.log')
        for sample in mine:
            write(out / 'episodes' / f'live-lane{index}.json', dict(at=now(), task_id=sample['task_id'], done=done))
            try:
                run_episode(sample, client, out / 'episodes' / sample['task_id'], max_turns=MAX_TURNS,
                            max_new_tokens=8192)
                done += 1
            except Exception as exc:
                traceback.print_exc()
                failed.append(dict(task_id=sample['task_id'], error=f'{type(exc).__name__}: {exc}'[:2000]))
    finally:
        if client is not None:
            client.close()
        write(out / 'episodes' / f'exit-lane{index}.json', dict(finished_at=now(), done=done, failed=failed))


def finalize(out, run):
    from collections import Counter
    episodes, repeats, replies, turns = [], 0, 0, Counter()
    for sample in run['samples']:
        d = out / 'episodes' / sample['task_id']
        if not (d / 'summary.json').exists():
            continue
        s = json.loads((d / 'summary.json').read_text())
        events = [json.loads(l) for l in (d / 'events.jsonl').open()]
        past = []
        for e in events:
            text = (e.get('output_text') or '').strip()
            if text:
                replies += 1
                repeats += text in past
                past.append(text)
        episodes.append(s)
        turns[s['model_turns']] += 1
    return dict(episodes=len(episodes), planned=len(run['samples']), successes=sum(e['success'] for e in episodes),
                terminations=dict(Counter(e['termination'] for e in episodes)),
                mean_model_turns=sum(e['model_turns'] for e in episodes) / max(1, len(episodes)),
                episodes_with_64_turns=sum(e['model_turns'] == MAX_TURNS for e in episodes),
                replies=replies, exact_repeat_replies=repeats)


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    children, code, error, result = [], 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        ctx = multiprocessing.get_context('spawn')
        for index in range(len(run['gpus'])):
            p = ctx.Process(target=lane, args=(str(out), index)); p.start(); children.append(p)
        while any(c.is_alive() for c in children):
            time.sleep(10)
        result = finalize(out, run)
        failed = sum(len(json.loads((out / 'episodes' / f'exit-lane{i}.json').read_text())['failed']) for i in range(len(run['gpus'])))
        result['failed_episodes'] = failed
        code = 0 if failed == 0 and result['episodes'] == result['planned'] and all(c.exitcode == 0 for c in children) else 1
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
              check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, **result,
              episodes_dir=str(out / 'episodes')))
    return code


def prepare(run_type, n_tasks, gpus):
    samples = [s for s in json.loads((DATA / 'samples.json').read_text()) if s['role'] == 'formal'][:n_tasks]
    out, run = archive(run_type, 'sokoban-sampled-histories', 'data')
    directory(out / 'episodes', '# episodes\n\nOne directory per task from sdbench/sokoban_agent.py: frozen greedy-form requests, '
              'events with the sampled replies, images and summary. live-/exit-lane*.json track the GPU lanes.')
    paths = [Path(__file__), ROOT / 'scripts/method/sampling_worker.py', ROOT / 'scripts/method/runs.py',
             ROOT / 'sdbench/sokoban_agent.py', ROOT / 'sdbench/multimodal_stage2.py', ROOT / 'sdbench/runtime.py']
    run.update(purpose=f'Non-looping Sokoban histories ({n_tasks} fixed maps, up to {MAX_TURNS} turns): the same episode driver '
               f'and prompt as the Sokoban formal run, but every reply sampled (temperature {SAMPLING["temperature"]}, '
               f'top-p {SAMPLING["top_p"]}) so that later greedy measurements are not dominated by verbatim repeats.',
               question='Provide long multimodal-agent histories without degenerate loops for evaluating drafter methods.',
               samples=samples, gpus=gpus, sampling=SAMPLING, max_turns=MAX_TURNS, data=str(DATA),
               budget=dict(gpu_count=len(gpus), model_calls=f'at most {n_tasks * MAX_TURNS} sampled replies',
                           wall_clock_limit=None, retries=0),
               acceptance='Every planned episode finished (any outcome); repeat rate of replies reported.',
               note='Frozen requests keep temperature 0: they are the inputs for later greedy measurement; sampling is recorded here.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, [str(ROOT / 'envs/sokoban/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'], tasks=len(samples), gpus=gpus)))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'formal'], default='smoke')
    parser.add_argument('--tasks', type=int, default=2)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.tasks, args.gpus.split(',')) if args.action == 'prepare' else execute(args.run_dir))
