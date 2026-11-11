"""Do past images shift the target features that the HiViS drafter reads, and is that shift a correctable offset?

prepare --run-type debug [--pairs N]   archive a run and start it in tmux (one GPU pair, no decoding)
execute --run-dir DIR                  run the analysis (called by the launcher)

Input: late Sokoban turns replayed with the full history and with past images removed (cause analysis,
outputs token-identical in 155 of 160 requests). For each identical pair we teacher-force the shared
output through the target in both conditions and record the last-layer features at output positions,
which the drafter reads while decoding. We report how large the difference d = h_full - h_no_past_images
is, how much of it a per-request mean offset or a global direction explains, and the drafter's top-1
next-token agreement with the target under:
  full          features of the full-history request (what HiViS sees)
  no_images     features with past images removed (upper bound; changes the target context)
  oracle_mean   full features minus the request's own mean offset (not available at inference)
  global_mean   full features minus the mean offset of calibration tasks (disjoint from evaluated tasks)
Corrections are applied to the drafter input at output positions only; the drafter's prompt cache
always uses the full-history features. Teacher-forced top-1 agreement is a proxy for acceptance.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

CAUSE = ROOT / 'outputs/experiments/formal/agent-sd-cause-analysis'
FULL_RUN = CAUSE / '20261106-191248-draft-window-sokoban-268739'
NOIMG_RUN = CAUSE / '20261106-213839-sokoban-past-images-removed-055777'
WORKER = FULL_RUN / 'workers/hivis.json'


def load_pairs(limit):
    def requests(run):
        out = {}
        for line in (run / 'inputs.jsonl').open():
            rec = json.loads(line)
            out[(rec['task_id'], rec['turn'])] = rec['item']['conditions']['full_history']
        return out
    def outputs(run):
        out = {}
        for p in sorted((run / 'results').glob('group?-measurements.jsonl')):
            for line in p.open():
                r = json.loads(line)
                if r['variant'] == 'hivis':
                    out[(r['task_id'], r['turn'])] = r['output_token_ids']
        return out
    full_req, noimg_req = requests(FULL_RUN), requests(NOIMG_RUN)
    full_out, noimg_out = outputs(FULL_RUN), outputs(NOIMG_RUN)
    keys = sorted(k for k in noimg_req if k in full_req and k in full_out and k in noimg_out and full_out[k] == noimg_out[k])
    return [dict(key=k, full=full_req[k], noimg=noimg_req[k], output=full_out[k]) for k in keys[:limit]]


class Qwen3Probe:
    """Drafter input features of the Qwen3-VL EAGLE-3 setup: fc applied to the concatenated target layers."""

    def __init__(self, config):
        from sdbench.backends.qwen3vl_eagle3 import Qwen3VLEagle3Backend
        self.backend = Qwen3VLEagle3Backend(config)
        self.torch = self.backend.torch

    def generate(self, request):
        """Greedy target output (lossless speculative decoding), for requests without a recorded output."""
        import time
        response, _ = self.backend._generate(request, time.perf_counter())
        self.backend.release_idle_resources()
        return response['output_token_ids']

    def features(self, request, output):
        from sdbench.runtime import prepare_messages, resolve_generation
        b, torch = self.backend, self.torch
        messages, _ = prepare_messages(request['messages'])
        text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
        inputs = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')
        extra = torch.tensor([output], dtype=inputs['input_ids'].dtype)
        for key, value in (('input_ids', extra), ('attention_mask', torch.ones_like(extra)),
                           ('mm_token_type_ids', torch.zeros_like(extra))):
            inputs[key] = torch.cat((inputs[key], value.to(inputs[key].dtype)), dim=1)
        inputs = inputs.to(b.device)
        generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
        with torch.inference_mode(), torch.cuda.device(b.device):
            state = b._prefill_custom(inputs, generation)
            n = len(output)
            hidden = b.draft.fc(state['hidden'][:, -n:])
        b.release_idle_resources()
        return dict(hidden=hidden)


class Probe:
    def __init__(self, config):
        from sdbench.backends.hivis import HivisBackend
        self.backend = HivisBackend(config)
        self.torch = self.backend.torch

    def generate(self, request):
        """Greedy target output (lossless HiViS decoding), for requests without a recorded output."""
        import time
        response, _ = self.backend._generate(request, time.perf_counter())
        self.backend.release_idle_resources()
        return response['output_token_ids']

    def features(self, request, output):
        """Target last-layer features and ids of the HiViS-pruned sequence prompt + output."""
        from sdbench.runtime import prepare_messages, resolve_generation
        b, torch = self.backend, self.torch
        messages, _ = prepare_messages(request['messages'])
        text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
        inputs = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')
        prompt = inputs['input_ids'].shape[1]
        extra = torch.tensor([output], dtype=inputs['input_ids'].dtype)
        inputs['input_ids'] = torch.cat((inputs['input_ids'], extra), dim=1)
        inputs['attention_mask'] = torch.cat((inputs['attention_mask'], torch.ones_like(extra)), dim=1)
        inputs = inputs.to(b.device)
        generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
        with torch.inference_mode(), torch.cuda.device(b.device):
            state = b._prefill_custom(inputs, generation)
            ids = state['input_ids']
            positions = torch.arange(ids.shape[1], device=ids.device)[None]
            draft_ids, embeds, hidden, kept = b.utils.prune_image_tokens(ids, state['embeds'], state['hidden'],
                                                                         text_position_ids=positions, image_token_id=151655)
        n = len(output)
        return dict(ids=draft_ids, embeds=embeds, hidden=hidden, positions=kept, output_start=draft_ids.shape[1] - n)

    def top1(self, f, hidden_override=None):
        """Teacher-forced drafter top-1 agreement on output tokens 2..n (the first comes from the target)."""
        b, torch = self.backend, self.torch
        hidden = f['hidden'] if hidden_override is None else hidden_override
        with torch.inference_mode(), torch.cuda.device(b.device):
            b.draft.reset_kv()
            b.draft.reset()
            out, _ = b.draft(hidden[:, :-1], inputs_embeds=f['embeds'][:, 1:], position_ids=f['positions'][:, :-1],
                             use_cache=True)
            b.draft.reset_kv()
            start = f['output_start']
            # out[j] reads (hidden_j, embed_{j+1}) and predicts token j+2.
            pred = b.head(out[0, start - 1:-1]).argmax(-1)
            target = f['ids'][0, start + 1:]
            return int((pred == target).sum()), int(target.numel())


def analyze(out, run):
    import torch
    probe = Probe(json.loads(WORKER.read_text()))
    pairs = load_pairs(run['pairs'])
    tasks = sorted({p['key'][0] for p in pairs})
    calibration = set(tasks[:max(1, len(tasks) // 4)])  # whole tasks, so no turn of an evaluated task calibrates
    pairs.sort(key=lambda p: (p['key'][0] not in calibration, p['key']))
    offsets, rows, global_offset = [], [], None
    totals = defaultdict(lambda: [0, 0])
    for i, pair in enumerate(pairs):
        role = 'calibration' if pair['key'][0] in calibration else 'evaluation'
        if role == 'evaluation' and global_offset is None:
            global_offset = torch.stack(offsets).mean(0)
        full = probe.features(pair['full'], pair['output'])
        noimg = probe.features(pair['noimg'], pair['output'])
        n = len(pair['output'])
        hf, hn = full['hidden'][0, -n:], noimg['hidden'][0, -n:]
        d = (hf - hn).double()
        mean = d.mean(0)
        offsets.append(mean.float().cpu())
        row = dict(task_id=pair['key'][0], turn=pair['key'][1], role=role, output_tokens=n,
                   rel_norm=float(d.norm(dim=-1).mean() / hf.double().norm(dim=-1).mean()),
                   mean_share=float(mean.pow(2).sum() * n / d.pow(2).sum()))
        variants = {'full': None, 'oracle_mean': offsets[-1]}
        if role == 'evaluation':
            variants['global_mean'] = global_offset
        for name, offset in variants.items():
            override = None
            if offset is not None:
                override = full['hidden'].clone()
                override[0, -n:] -= offset.to(override)
            hit, count = probe.top1(full, override)
            row[name] = hit / count
            if role == 'evaluation':
                totals[name][0] += hit; totals[name][1] += count
        hit, count = probe.top1(noimg)
        row['no_images'] = hit / count
        if role == 'evaluation':
            totals['no_images'][0] += hit; totals['no_images'][1] += count
        rows.append(row)
        del full, noimg, hf, hn, d
        torch.cuda.empty_cache()
        write(out / 'results/live.json', dict(at=now(), done=i + 1, pairs=len(pairs)))
    stack = torch.stack(offsets)
    unit = stack / stack.norm(dim=-1, keepdim=True)
    cos = unit @ unit.T
    off_diag = cos[~torch.eye(len(offsets), dtype=torch.bool)]
    res = out / 'results'
    with (res / 'per-pair.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    summary = dict(pairs=len(rows), calibration_tasks=sorted(calibration),
                   evaluation_pairs=sum(r['role'] == 'evaluation' for r in rows),
                   relative_difference_norm=sum(r['rel_norm'] for r in rows) / len(rows),
                   per_request_mean_share=sum(r['mean_share'] for r in rows) / len(rows),
                   offset_direction_cosine=dict(mean=float(off_diag.mean()), min=float(off_diag.min())),
                   drafter_top1_evaluation={k: v[0] / v[1] for k, v in totals.items()},
                   scored_tokens_evaluation=totals['full'][1])
    write(res / 'drift.json', summary, exclusive=True)
    torch.save(stack, res / 'mean-offsets.pt')
    return summary


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, summary = 1, None, {}
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Source changed after preparation: ' + name)
        summary = analyze(out, run)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, drift=summary,
          raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, pairs, gpu_pair):
    out, run = archive(run_type, 'feature-drift', 'profile')
    directory(out / 'results', '# results\n\n[drift.json](drift.json) summarizes the feature shift and drafter agreement; '
              '[per-pair.jsonl](per-pair.jsonl) lists every request pair; mean-offsets.pt stores the per-request offsets. '
              'live.json shows progress. No subdirectories.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=f'Feature drift (Sokoban late turns, {pairs} output-identical pairs): how much do past images shift the '
               'target features the HiViS drafter reads, is the shift a shared offset, and does removing it restore '
               'teacher-forced drafter top-1 agreement? No decoding; one GPU pair.',
               question='Can a training-free feature correction undo the visual-history drift that hurts the drafter?',
               inputs=dict(full=str(FULL_RUN), no_past_images=str(NOIMG_RUN), worker=str(WORKER)), pairs=pairs,
               budget=dict(gpu_count=2, model_calls=f'{2 * pairs} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All selected pairs processed; drift statistics and drafter agreement written.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    env_gpu = ','.join(gpu_pair)
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={env_gpu}', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__,
                    'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug', 'smoke'], default='debug')
    parser.add_argument('--pairs', type=int, default=48)
    parser.add_argument('--gpus', default='4,5', help='two physical GPU indices for the target split')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.pairs, args.gpus.split(',')) if args.action == 'prepare' else execute(args.run_dir))
