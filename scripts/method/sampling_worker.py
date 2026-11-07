"""Sampling inference process for building non-looping agent histories (not used for measurement).

Reads one JSON request per stdin line and writes one JSON record per stdout line:
{"response": {"request_id", "output_text", "output_token_ids", "stop_reason", "sampling"}}.
The request's own `generation` block (greedy) is ignored here: histories are *sampled* with the
temperature / top-p / seed given on the command line, and the same frozen requests are later measured
with greedy decoding by the sdbench workers. BF16 and SDPA attention are used because these outputs
only form the history; they are never timed or compared token by token.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(ROOT / 'models/Qwen2.5-VL-7B-Instruct'))
    parser.add_argument('--temperature', type=float, required=True)
    parser.add_argument('--top-p', type=float, required=True)
    parser.add_argument('--max-new-tokens', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from sdbench.runtime import prepare_messages
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False,
                                              min_pixels=3136, max_pixels=262144)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16,
                                                               attn_implementation='sdpa', device_map={'': 'cuda:0'}).eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    sampling = dict(temperature=args.temperature, top_p=args.top_p, max_new_tokens=args.max_new_tokens, base_seed=args.seed,
                    dtype='bfloat16', attention='sdpa')
    print(json.dumps({'ready': True, 'sampling': sampling}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        messages, _ = prepare_messages(request['messages'])
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [b['image'] for m in messages for b in m['content'] if b['type'] == 'image']
        inputs = processor(text=[text], images=images or None, padding=False, return_tensors='pt').to('cuda:0')
        seed = (args.seed + int(hashlib.sha256(request['request_id'].encode()).hexdigest()[:8], 16)) % (2 ** 31)
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=0,
                                 max_new_tokens=args.max_new_tokens)
        ids = out[0, inputs['input_ids'].shape[1]:].tolist()
        stop = 'eos' if ids and ids[-1] in eos else 'length'
        if stop == 'eos':
            ids = ids[:-1]
        print(json.dumps({'response': dict(request_id=request['request_id'], output_token_ids=ids, stop_reason=stop,
                          output_text=processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                          input_tokens=int(inputs['input_ids'].shape[1]), sampling=dict(sampling, seed=seed))}), flush=True)


if __name__ == '__main__':
    main()
