"""Screening of a visual-lexicon prior for the drafter (component D2, training-free).

prepare --run-type debug [--tasks N] [--gpus a,b]
execute --run-dir DIR

HiViS hides visual tokens from the drafter, so tokens that describe the screen are hard to draft. The
target, however, has already encoded the current image: projecting its last-layer features at the
current image's visual-token positions through the LM head and averaging the probabilities gives a
distribution over words the image makes likely (a "visual lexicon"). Drafting could add
lambda * log P_vis to the drafter's log-probabilities when ranking candidates; verification is
unchanged, so decoding stays lossless.

Offline proxy: teacher-force each frozen late-turn output through the target, run the HiViS drafter on
the same features and report, for several lambda, the drafter's top-1 agreement and top-10 recall of the
target token, overall and on novel tokens (absent from the prompt text). Lambda is chosen on the first
half of the tasks of each benchmark (tuning) and reported on the second half (held out).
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
from scripts.method.analyze_feature_drift import Probe, WORKER

INPUT_RUN = ROOT / 'outputs/experiments/debug/agent-sd-method/20261107-160835-context-policy-screen-8bbda4'
LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
GATES = [1.01, 0.8, 0.5]  # apply the prior only where the drafter's max probability is below the gate (1.01 = always)
EARLY_TURNS = [0, 1, 2, 3]
IMAGE_TOKEN = 151655


def lexicon_features(probe, request, output):
    """Pruned drafter inputs plus log P_vis from the current image's visual-token features."""
    import torch
    from sdbench.runtime import prepare_messages, resolve_generation
    b = probe.backend
    messages, _ = prepare_messages(request['messages'])
    text = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [blk['image'] for m in messages for blk in m['content'] if blk['type'] == 'image']
    inputs = b.processor(text=[text], images=images or None, padding=False, truncation=False, return_tensors='pt')
    extra = torch.tensor([output], dtype=inputs['input_ids'].dtype)
    inputs['input_ids'] = torch.cat((inputs['input_ids'], extra), dim=1)
    inputs['attention_mask'] = torch.cat((inputs['attention_mask'], torch.ones_like(extra)), dim=1)
    inputs = inputs.to(b.device)
    generation = resolve_generation(dict(request['generation'], max_new_tokens=1), b.generation_config)
    with torch.inference_mode(), torch.cuda.device(b.device):
        state = b._prefill_custom(inputs, generation)
        ids = state['input_ids'][0]
        positions = (ids == IMAGE_TOKEN).nonzero().flatten().tolist()
        # The current image is the last contiguous visual-token span.
        span = [positions[-1]]
        for p in reversed(positions[:-1]):
            if p != span[-1] - 1:
                break
            span.append(p)
        span = sorted(span)
        logp = torch.log_softmax(b.head(state['hidden'][0, span]).float(), dim=-1)
        log_vis = torch.logsumexp(logp, dim=0) - torch.log(torch.tensor(float(len(span)), device=logp.device))
        text_positions = torch.arange(state['input_ids'].shape[1], device=state['input_ids'].device)[None]
        draft_ids, embeds, hidden, kept = b.utils.prune_image_tokens(state['input_ids'], state['embeds'], state['hidden'],
                                                                     text_position_ids=text_positions, image_token_id=IMAGE_TOKEN)
    n = len(output)
    return dict(ids=draft_ids, embeds=embeds, hidden=hidden, positions=kept, output_start=draft_ids.shape[1] - n,
                log_vis=log_vis, prompt_ids=set(draft_ids[0, :-n].tolist()), visual_tokens=len(span))


def drafter_logprobs(probe, f):
    import torch
    b = probe.backend
    with torch.inference_mode(), torch.cuda.device(b.device):
        b.draft.reset_kv(); b.draft.reset()
        out, _ = b.draft(f['hidden'][:, :-1], inputs_embeds=f['embeds'][:, 1:], position_ids=f['positions'][:, :-1], use_cache=True)
        b.draft.reset_kv()
        start = f['output_start']
        return torch.log_softmax(b.head(out[0, start - 1:-1]).float(), dim=-1), f['ids'][0, start + 1:]


def load_early_items(n_tasks):
    """Turns 0-3 of the same first tasks as the late-turn screen: short history, most novel screen words."""
    from scripts.method.run_context_policy import BALROG_RUN, SOKOBAN_MEASURED, SOKOBAN_SOURCE
    items = []
    manifest = json.loads(Path(json.loads((BALROG_RUN / 'run.json').read_text())['manifest']).read_text())
    own = [t for t in manifest['tasks'] if t['turns'] >= 64][:n_tasks]
    for i, t in enumerate(own):
        lines = {json.loads(l)['conditions']['full_history']['turn_id']: json.loads(l) for l in Path(t['task_file']).open()}
        for turn in EARLY_TURNS:
            items.append(dict(key='balrog/' + t['task_id'], turn=turn, split='tuning' if i < len(own) // 2 else 'held_out',
                              benchmark='balrog', request=lines[turn]['conditions']['full_history'],
                              output=lines[turn]['source_output']['token_ids']))
    source_ar = {}
    for p in sorted((SOKOBAN_MEASURED / 'results').glob('group?-measurements.jsonl')):
        for line in p.open():
            r = json.loads(line)
            if r['method'] == 'ar':
                source_ar[r['request_id']] = r['output_token_ids']
    taken = 0
    for d in sorted(d for d in (SOKOBAN_SOURCE / 'episodes').iterdir() if d.is_dir()):
        reqs = {}
        for line in (d / 'requests.jsonl').open():
            r = json.loads(line); r = r.get('request', r)
            reqs[r['turn_id']] = {k: v for k, v in r.items() if k != 'cache_namespace'}
        if not all(t in reqs and reqs[t]['request_id'] in source_ar for t in EARLY_TURNS + [31]):
            continue
        for turn in EARLY_TURNS:
            items.append(dict(key='sokoban/' + d.name, turn=turn, split='tuning' if taken < n_tasks // 2 else 'held_out',
                              benchmark='sokoban', request=reqs[turn], output=source_ar[reqs[turn]['request_id']]))
        taken += 1
        if taken == n_tasks:
            break
    return items


def load_items(n_tasks):
    tasks = json.loads((INPUT_RUN / 'tasks.json').read_text())
    keep = {}
    for bench in ('balrog', 'sokoban'):
        own = [t['key'] for t in tasks if t['benchmark'] == bench][:n_tasks]
        half = len(own) // 2
        keep.update({k: ('tuning' if i < half else 'held_out') for i, k in enumerate(own)})
    items = []
    for line in (INPUT_RUN / 'inputs.jsonl').open():
        rec = json.loads(line)
        if rec['key'] in keep:
            items.append(dict(key=rec['key'], turn=rec['turn'], split=keep[rec['key']], benchmark=rec['key'].split('/')[0],
                              request=rec['item']['conditions']['full_history'], output=rec['item']['source_output']['token_ids']))
    return items


def analyze(out, run):
    import torch
    probe = Probe(json.loads(WORKER.read_text()))
    items = load_early_items(run['tasks']) if run.get('turns') == 'early' else load_items(run['tasks'])
    counts = defaultdict(lambda: [0, 0, 0])  # (bench, split, subset, lambda) -> top1 hits, top10 hits, tokens
    lexicon_examples = []
    for i, item in enumerate(items):
        f = lexicon_features(probe, item['request'], item['output'])
        logp, target = drafter_logprobs(probe, f)
        novel = torch.tensor([t not in f['prompt_ids'] for t in target.tolist()], device=target.device)
        confident = logp.max(-1).values.exp()
        for gate in GATES:
            for lam in LAMBDAS:
                if gate < 1.01 and lam == 0.0:
                    continue
                on = (confident < gate).float()[:, None]
                score = logp + lam * on * f['log_vis'][None]
                top1 = score.argmax(-1) == target
                top10 = (score.topk(10, dim=-1).indices == target[:, None]).any(-1)
                for subset, m in (('all', torch.ones_like(novel)), ('novel', novel)):
                    c = counts[(item['benchmark'], item['split'], subset, (gate, lam))]
                    c[0] += int((top1 & m).sum()); c[1] += int((top10 & m).sum()); c[2] += int(m.sum())
        if i < 6:
            top = f['log_vis'].topk(15).indices.tolist()
            lexicon_examples.append(dict(key=item['key'], turn=item['turn'], visual_tokens=f['visual_tokens'],
                                         top_words=[probe.backend.processor.tokenizer.decode([t]) for t in top]))
        del f, logp
        torch.cuda.empty_cache()
        write(out / 'results/live.json', dict(at=now(), done=i + 1, items=len(items)))
    table = {f'{b}/{s}/{sub}/gate={g}/lambda={lam}': dict(top1=c[0] / c[2], top10=c[1] / c[2], tokens=c[2])
             for (b, s, sub, (g, lam)), c in sorted(counts.items()) if c[2]}
    configs = sorted({k[3] for k in counts})
    chosen = {}
    for bench in ('balrog', 'sokoban'):
        best = max(configs, key=lambda cfg: counts[(bench, 'tuning', 'all', cfg)][0] / max(1, counts[(bench, 'tuning', 'all', cfg)][2]))
        base = (1.01, 0.0)
        h0, hb = counts[(bench, 'held_out', 'all', base)], counts[(bench, 'held_out', 'all', best)]
        n0, nb = counts[(bench, 'held_out', 'novel', base)], counts[(bench, 'held_out', 'novel', best)]
        chosen[bench] = dict(gate_lambda_from_tuning=list(best), held_out_top1=[h0[0] / h0[2], hb[0] / hb[2]],
                             held_out_top10=[h0[1] / h0[2], hb[1] / hb[2]],
                             held_out_novel_top1=[n0[0] / max(1, n0[2]), nb[0] / max(1, nb[2])], held_out_tokens=h0[2])
    res = out / 'results'
    write(res / 'lexicon.json', dict(table=table, chosen=chosen, examples=lexicon_examples), exclusive=True)
    return dict(chosen=chosen, examples=lexicon_examples)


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
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, lexicon=summary,
          raw_results=str(out / 'results')))
    print(json.dumps(summary, indent=1))
    return code


def prepare(run_type, tasks, gpus, turns):
    out, run = archive(run_type, f'visual-lexicon-{turns}', 'profile')
    directory(out / 'results', '# results\n\n[lexicon.json](lexicon.json): drafter top-1 / top-10 agreement for each lambda, '
              'split into tuning and held-out tasks, overall and on novel tokens, plus example lexicons. No subdirectories.')
    paths = [Path(__file__), ROOT / 'scripts/method/runs.py', ROOT / 'scripts/method/analyze_feature_drift.py',
             *sorted((ROOT / 'sdbench').rglob('*.py'))]
    run.update(purpose=f'Visual-lexicon prior screening ({tasks} BALROG + {tasks} Sokoban tasks, late turns): does adding '
               'lambda * log P_vis, the averaged LM-head distribution of the current image\'s visual-token features, to the '
               'HiViS drafter scores raise teacher-forced top-1 agreement, especially on novel tokens? No decoding.',
               question='Can the target\'s own encoding of the current image tell the drafter which screen words to propose?',
               inputs=str(INPUT_RUN), tasks=tasks, turns=turns, early_turns=EARLY_TURNS, lambdas=LAMBDAS, gates=GATES, split='first half of each benchmark tunes lambda, second half is held out',
               budget=dict(gpu_count=2, model_calls=f'{tasks * 8} teacher-forced prefills', wall_clock_limit=None, retries=0),
               acceptance='All items processed; lambda chosen on tuning tasks and reported on held-out tasks.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, ['env', f'CUDA_VISIBLE_DEVICES={",".join(gpus)}', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__,
                    'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['smoke', 'debug'], default='debug')
    parser.add_argument('--tasks', type=int, default=12)
    parser.add_argument('--gpus', default='2,3')
    parser.add_argument('--turns', choices=['late', 'early'], default='late')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type, args.tasks, args.gpus.split(','), args.turns) if args.action == 'prepare' else execute(args.run_dir))
