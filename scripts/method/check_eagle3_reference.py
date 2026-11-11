"""Reference check of the Cloudriver EAGLE-3 checkpoint with MMSpec's own EAGLE-3 code, on CPU.

prepare [--run-type debug]   archive a run and start it in tmux (CPU only, FP32)
execute --run-dir DIR

Our agent backend (sdbench/backends/agent_baselines.py) gave this checkpoint an accepted length of about 0.2
on both short and long agent requests. This run asks whether MMSpec's reference pipeline
(method/eagle3/spec_model.py, specgenerate, as in evaluation/eval_eagle3_mmspec.py) does better on prompts of
the kind it was trained on: MMSpec's system prompt, one image and one question. Greedy, tree 59/5/10.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import digest, directory, now, write
from scripts.method.runs import archive, launch, seal

TARGET = ROOT / 'models/Qwen2.5-VL-7B-Instruct'
DRAFT = ROOT / 'models/EAGLE3-Qwen2.5-VL-7B-Cloudriver'
SHOTS = ROOT / 'outputs/data/gui-odyssey/71e0e7e2d169/raw/screenshots/data_0'
SYSTEM = ('A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, '
          'detailed, and polite answers to the human\'s questions.')  # MMSpec evaluation/utils.py build_prompt
QUESTIONS = ['Describe this image in detail.', 'What app is shown on this screen, and what can the user do next?']


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        import torch
        torch.cuda.synchronize = lambda *a, **k: None  # the reference code synchronizes CUDA; this run is CPU only
        torch.set_num_threads(run['threads'])
        sys.path.insert(0, str(ROOT / 'third_party/MMSpec'))
        from PIL import Image
        from transformers import AutoProcessor
        import inspect
        import method.eagle3.kv_cache as kv
        import method.eagle3.spec_model as spec
        from method.eagle3.spec_model import SpecModel
        # The reference cache allocator asserts CUDA devices; drop that assert only (no other change), so it runs on CPU.
        source = inspect.getsource(kv.initialize_past_key_values)
        if source.count('assert i.type == "cuda"') != 1:
            raise RuntimeError('Unexpected MMSpec kv_cache source')
        exec(source.replace('assert i.type == "cuda"', 'pass'), kv.__dict__)
        spec.initialize_past_key_values = kv.initialize_past_key_values
        model = SpecModel.from_pretrained(base_model_path=str(TARGET), spec_model_path=str(DRAFT), total_token=59, depth=5, top_k=10,
                                          torch_dtype=torch.float32, device_map={'': 'cpu'}).eval()
        processor = AutoProcessor.from_pretrained(str(TARGET), use_fast=True, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
        rows = []
        with (out / 'results' / 'per-prompt.jsonl').open('x') as stream:
            for image_path in run['images']:
                for question in QUESTIONS:
                    messages = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
                                {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
                    text = processor.apply_chat_template(messages, add_generation_prompt=True)
                    inputs = processor(images=[Image.open(image_path)], text=text, return_tensors='pt')
                    start = time.time()
                    with torch.inference_mode():
                        output_ids, new_token, idx, accept = model.specgenerate(**inputs, temperature=0.0, max_new_tokens=run['max_new_tokens'],
                                                                                log=True, return_acceptance_len=True)
                    row = dict(image=str(Path(image_path).relative_to(ROOT)), question=question, input_tokens=int(inputs['input_ids'].shape[1]),
                               new_tokens=int(new_token), cycles=int(idx) + 1, acceptance_length=float(accept) if not isinstance(accept, list) else accept,
                               seconds=time.time() - start,
                               output=processor.tokenizer.decode(output_ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))
                    rows.append(row)
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
                    print(json.dumps({k: v for k, v in row.items() if k != 'output'}), flush=True)
        result = dict(prompts=len(rows), tokens_per_cycle=sum(r['new_tokens'] for r in rows) / sum(r['cycles'] for r in rows))
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, **result))
    return code


def prepare(run_type):
    out, run = archive(run_type, 'eagle3-reference-check', 'profile')
    directory(out / 'results', '# results\n\nper-prompt.jsonl: one row per prompt (input tokens, new tokens, cycles, MMSpec acceptance length, output). No subdirectories.')
    images = sorted(SHOTS.glob('*.png'))[:2]
    paths = [Path(__file__), ROOT / 'third_party/MMSpec/method/eagle3/spec_model.py', ROOT / 'third_party/MMSpec/method/eagle3/cnets.py',
             ROOT / 'third_party/MMSpec/method/eagle3/utils.py']
    run.update(purpose='Does MMSpec\'s own EAGLE-3 pipeline reach a normal accepted length with the Cloudriver Qwen2.5-VL checkpoint on '
               'MMSpec-style single-image prompts? Separates a checkpoint problem from a fault in our agent backend.',
               images=[str(p) for p in images], max_new_tokens=96, threads=48,
               budget=dict(gpu_count=0, cpu_threads=48, prompts=2 * len(images), wall_clock_limit=None, retries=0),
               acceptance='Every prompt generates; tokens per cycle reported.',
               source_hashes={str(p.relative_to(ROOT)): digest(p) for p in paths})
    seal(out, run, ['env', 'CUDA_VISIBLE_DEVICES=', str(ROOT / 'envs/qwen-msd/bin/python'), '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug'], default='debug')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.run_type) if args.action == 'prepare' else execute(args.run_dir))
