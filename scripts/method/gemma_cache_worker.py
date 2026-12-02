"""Opt-in stream worker for verified Gemma collection prefix reuse."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from sdbench.stream_worker import serve
    from scripts.method.gemma_cached_backend import GemmaCachedBackend
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker-session')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        return serve(sys.stdin, config, stream, factory=GemmaCachedBackend,
                     worker_session=args.worker_session)


if __name__ == '__main__':
    raise SystemExit(main())
