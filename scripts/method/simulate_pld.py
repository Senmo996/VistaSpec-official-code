"""CPU simulation of prompt lookup (PLD) on Qwen2.5-VL requests that already have an AR output.

prepare --run-type debug|formal --source RUN_DIR [--source RUN_DIR ...]   archive a run and start it in tmux (CPU)
execute --run-dir DIR

PLD drafts only from tokens that are already committed, and greedy speculative decoding commits exactly the AR
output. Its cycles are therefore determined by the request and the AR output alone: each cycle drafts with
the rule of sdbench/backends/agent_baselines.py (pld_draft), accepts the longest prefix that matches the AR
output and adds one target token. Accepted length (committed tokens per cycle) is exact; the GPU is needed
only for timing. The run also reports two timing bounds from the source run on the same requests: the
optimistic one assumes a chain verification costs one AR step, the pessimistic one that it costs as much as
the 59-node HiViS tree verification per cycle (both measured on the same GPU pair).
Prompt token ids come from the same processor and chat template as the worker; the count is checked against
the AR row's input_tokens.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal
from sdbench.backends.agent_baselines import pld_draft

TARGET = ROOT / 'models/Qwen2.5-VL-7B-Instruct'


def simulate(prompt, output, ngram=4, max_draft=10):
    """Cycles of greedy PLD whose committed tokens are `output`: (cycles, drafted cycles, accepted tokens)."""
    ids, pos, cycles, drafted, accepted = list(prompt), 0, 0, 0, 0
    while pos < len(output):
        root = output[pos]  # the token the previous cycle added; the first comes from the prefill
        ids.append(root)
        pos += 1
        if pos >= len(output):
            break
        draft = pld_draft(ids, ngram, max_draft)
        n = 0
        while n < len(draft) and pos + n < len(output) and draft[n] == output[pos + n]:
            n += 1
        cycles += 1
        drafted += bool(draft)
        accepted += n
        ids.extend(output[pos:pos + n])
        pos += n
    return cycles, drafted, accepted


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        from transformers import AutoProcessor
        from sdbench.runtime import prepare_messages
        processor = AutoProcessor.from_pretrained(str(TARGET), local_files_only=True, use_fast=False,
                                                  min_pixels=3136, max_pixels=262144)
        per = []
        with (out / 'results' / 'per-request.jsonl').open('x') as stream:
            for src in map(Path, run['sources']):
                inputs = {(r['key'], r['turn']): r['item'] for r in map(json.loads, (src / 'inputs.jsonl').open())}
                rows = [json.loads(l) for p in sorted((src / 'results').glob('group?-measurements.jsonl')) for l in p.open()]
                by = defaultdict(dict)
                for r in rows:
                    by[(r['key'], r['turn'])][r['variant']] = r
                for k, cells in sorted(by.items()):
                    if 'ar' not in cells:
                        continue
                    ar, tree = cells['ar'], cells.get('hivis')
                    messages, _ = prepare_messages(inputs[k]['conditions']['full_history']['messages'])
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    images = [b['image'] for m in messages for b in m['content'] if b['type'] == 'image']
                    prompt = processor(text=[text], images=images or None, padding=False, return_tensors='pt')['input_ids'][0].tolist()
                    if len(prompt) != ar['input_tokens']:
                        raise ValueError(f'Prompt length {len(prompt)} differs from the AR row ({ar["input_tokens"]}) for {k}')
                    cycles, drafted, accepted = simulate(prompt, ar['output_token_ids'], run['ngram'], run['max_draft'])
                    step = ar['decode_seconds'] / max(1, len(ar['output_token_ids']) - 1)
                    tree_verify = tree['verify_seconds'] / tree['verification_cycle_count'] if tree and tree['verification_cycle_count'] else None
                    rec = dict(key=k[0], turn=k[1], benchmark=ar['benchmark'], source=str(src.relative_to(ROOT)), output_tokens=len(ar['output_token_ids']),
                               cycles=cycles, drafted_cycles=drafted, accepted=accepted, ar_step_seconds=step, tree_verify_seconds=tree_verify,
                               ar_decode_seconds=ar['decode_seconds'])
                    per.append(rec)
                    stream.write(json.dumps(rec) + '\n')
        result = {}
        for bench in sorted({r['benchmark'] for r in per}):
            sel = [r for r in per if r['benchmark'] == bench]
            cycles = sum(r['cycles'] for r in sel)
            committed = sum(r['output_tokens'] - 1 for r in sel)  # tokens after the prefill token
            optimistic = sum(r['ar_decode_seconds'] for r in sel) / sum(r['cycles'] * r['ar_step_seconds'] for r in sel)
            timed = [r for r in sel if r['tree_verify_seconds']]
            pessimistic = (sum(r['ar_decode_seconds'] for r in timed) /
                           sum(r['drafted_cycles'] * r['tree_verify_seconds'] + (r['cycles'] - r['drafted_cycles']) * r['ar_step_seconds'] for r in timed)) if timed else None
            result[bench] = dict(requests=len(sel), accepted_length=committed / cycles if cycles else None,
                                 drafted_cycle_share=sum(r['drafted_cycles'] for r in sel) / cycles if cycles else None,
                                 speedup_optimistic=optimistic, speedup_pessimistic=pessimistic)
        write(out / 'results' / 'summary-by-benchmark.json', result, exclusive=True)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, metrics=result))
    print(json.dumps(result, indent=1))
    return code


def prepare(run_type, sources):
    out, run = archive(run_type, 'pld-offline', 'profile')
    directory(out / 'results', '# results\n\nper-request.jsonl: simulated PLD cycles per request; summary-by-benchmark.json: '
              'accepted length and the two timing bounds. No subdirectories.')
    paths = [Path(__file__), ROOT / 'sdbench/backends/agent_baselines.py', ROOT / 'sdbench/runtime.py']
    run.update(purpose='Exact CPU simulation of prompt-lookup decoding (PLD) on requests with a recorded AR output: accepted length, '
               'and timing bounds from the AR and HiViS rows of the same run.',
               question='Is PLD worth a GPU measurement on these agent requests?',
               sources=[str(Path(s).resolve()) for s in sources], ngram=4, max_draft=10,
               budget=dict(gpu_count=0, model_calls=0, wall_clock_limit=None, retries=0),
               acceptance='Every prompt length matches its AR row; per-benchmark accepted length written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, ['env', 'CUDA_VISIBLE_DEVICES=', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug', 'formal'], default='debug')
    parser.add_argument('--source', action='append', type=Path, default=[])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.source) if args.action == 'prepare' else execute(args.run_dir))
