#!/usr/bin/env python3
"""Finite synthetic FP32 SDPA kernel probe; never loads a model or benchmark."""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def probe():
    run = Path(sys.argv[1])
    config = json.loads((run / 'run.json').read_text())
    if config['run_type'] != 'debug' or (run / 'summary.json').exists():
        raise ValueError('a fresh debug run is required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != config['gpu_uuid']:
        raise ValueError('GPU UUID differs from the frozen run')
    wait_started = time.monotonic()
    session = config.get('wait_for_tmux')
    while session and subprocess.run(['tmux', 'has-session', '-t', session],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        if time.monotonic() - wait_started > config['budget']['wait_seconds']:
            raise TimeoutError('previous GPU session did not finish within waiting budget')
        print(json.dumps({'state':'waiting_for_previous_session', 'session':session}), flush=True)
        time.sleep(10)
    from scripts.decode.run_decode_matrix import wait_gpu
    with (ROOT / config['wait_log']).open('x') as log:
        wait_gpu(config['gpu_uuid'], 78000, 60, log)
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    results = []
    for head_dim in (256, 512):
        for query_length, key_length in ((1024, 1024), (1, 2048), (8, 2048), (8, 4061)):
            for aligned_mask in (False, True):
                if key_length % 8 == 0 and aligned_mask:
                    continue
                shape = dict(head_dim=head_dim, query_length=query_length,
                             key_length=key_length, aligned_mask_storage=aligned_mask)
                try:
                    q = torch.randn(1, 16, query_length, head_dim, device='cuda', dtype=torch.float32)
                    k = torch.randn(1, 16, key_length, head_dim, device='cuda', dtype=torch.float32)
                    v = torch.randn_like(k)
                    offset = key_length - query_length
                    allowed = torch.arange(key_length, device='cuda')[None, :] <= \
                              (offset + torch.arange(query_length, device='cuda'))[:, None]
                    # Include a bidirectional image block during prefill, like Gemma vision masking.
                    if query_length == key_length:
                        allowed[10:50, 10:50] = True
                    width = ((key_length + 7) // 8 * 8) if aligned_mask else key_length
                    backing = torch.full((1, 1, query_length, width), float('-inf'), device='cuda')
                    mask = backing[..., :key_length]
                    mask.masked_fill_(allowed[None, None], 0.0)
                    with sdpa_kernel(SDPBackend.MATH):
                        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    tick = time.monotonic()
                    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                        actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(actual, reference, rtol=5e-4, atol=1e-4)
                    results.append({**shape, 'status':'passed', 'seconds':time.monotonic()-tick,
                                    'max_abs_error':float((actual-reference).abs().max()),
                                    'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
                except Exception as error:
                    results.append({**shape, 'status':'failed', 'error_type':type(error).__name__, 'error':str(error)})
                print(json.dumps(results[-1]), flush=True)
                if time.monotonic() - started > config['budget']['seconds']:
                    raise TimeoutError('finite probe budget exhausted')
    # A raw unaligned bias is diagnostic; the padded view must work for deployment.
    required = [row for row in results if row['key_length'] % 8 == 0 or row['aligned_mask_storage']]
    passed = all(row['status'] == 'passed' for row in required)
    summary = {'run_tag':config['run_tag'], 'run_type':'debug', 'status':'passed' if passed else 'failed',
               'exit_code':0 if passed else 1, 'gpu_uuid':config['gpu_uuid'], 'torch':torch.__version__,
               'results':results, 'scope':'synthetic kernel support only; not full-model correctness or speed',
               'finished_at':datetime.now().astimezone().isoformat(), 'elapsed_seconds':time.monotonic()-started}
    with (run / 'summary.json').open('x') as handle:
        json.dump(summary, handle, indent=2)
        handle.write('\n')
    return summary['exit_code']


def main():
    run = Path(sys.argv[1])
    config = json.loads((run / 'run.json').read_text())
    if (run / 'summary.json').exists():
        raise FileExistsError('probe has already finished')
    def stopped(signum, frame):
        raise TimeoutError(f'probe interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, stopped)
    try:
        return probe()
    except BaseException as error:
        summary = {'run_tag':config['run_tag'], 'run_type':'debug', 'status':'failed',
                   'exit_code':124 if isinstance(error, TimeoutError) else 1,
                   'error_type':type(error).__name__, 'error':str(error),
                   'finished_at':datetime.now().astimezone().isoformat()}
        if not (run / 'summary.json').exists():
            with (run / 'summary.json').open('x') as stream:
                json.dump(summary, stream, indent=2)
        print(json.dumps(summary), flush=True)
        return summary['exit_code']


if __name__ == '__main__':
    sys.exit(main())
