#!/usr/bin/env python3
"""Cache exact CUDA wheels through a local mirror; verify upstream SHA256."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import bootstrap_reproduction as bootstrap

def operation():
    import hashlib
    destination = bootstrap.directory(ROOT / 'outputs/cache/reproduction-wheels',
        'Exact torch/torchvision cu128 wheels, verified against the official PyTorch index SHA256. '
        'Cache only; restore with scripts/reproduction/cache_reproduction_torch.py.')
    environment = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    environment.update(no_proxy='*', NO_PROXY='*')
    for name, digest in bootstrap.CUDA_WHEELS.items():
        target = destination / name
        temporary = Path(os.environ['TMPDIR']) / name
        if not target.exists():
            url = 'https://mirrors.nju.edu.cn/pytorch/whl/cu128/' + name.replace('+', '%2B')
            bootstrap.run_command(['aria2c', '--split=16', '--max-connection-per-server=16',
                '--min-split-size=1M', '--max-tries=1', '--connect-timeout=15', '--timeout=30',
                '--file-allocation=none', '--auto-file-renaming=false', '--allow-overwrite=false',
                '--console-log-level=warn', '--summary-interval=60', '--download-result=hide',
                '--checksum=sha-256=' + digest, '--dir', temporary.parent, '--out', name, url],
                env=environment, timeout=900)
        candidate = target if target.exists() else temporary
        sha = hashlib.sha256()
        with candidate.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                sha.update(block)
        if sha.hexdigest() != digest:
            raise ValueError('Wheel differs from official SHA256: ' + name)
        if not target.exists():
            candidate.rename(target)
        print('Verified wheel:', name, flush=True)


if __name__ == '__main__':
    raise SystemExit(bootstrap.recorded_operation(ROOT, 'cuda-wheel-cache', operation))
