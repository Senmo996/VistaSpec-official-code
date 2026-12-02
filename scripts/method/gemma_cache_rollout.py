"""Use the checked prefix-cache worker for collection, then the original formal measurement.

Only this controller process substitutes the worker command. The established
collector retains candidate order, replay validation, frozen data and budgets.
Formal measurement is a fresh process using gemma_formal.py and its original backend.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sdbench.client import StreamWorkerClient


class CachedCollectionClient(StreamWorkerClient):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.config.get('collection_cache') != 'verified_prompt_prefix_v1':
            raise ValueError('Cached worker requires an explicit collection_cache config')
        self.command = [str(self.python), '-B', '-u', str(ROOT / 'scripts/method/gemma_cache_worker.py'),
                        *self.command[5:]]


def execute(out):
    import sdbench.client
    from scripts.method import gemma_formal
    run = gemma_formal.read(out / 'run.json')
    adoption = run.get('collection_optimization', {})
    if not adoption.get('validation_runs'):
        raise ValueError('Cached collection must reference accepted validation runs')
    for path in adoption['validation_runs']:
        summary = gemma_formal.read(ROOT / path / 'summary.json')
        if not summary.get('check_passed') or not summary.get('adoption_ready'):
            raise ValueError('Cache validation gate is not accepted: ' + path)
    original = sdbench.client.StreamWorkerClient
    sdbench.client.StreamWorkerClient = CachedCollectionClient
    try:
        return gemma_formal.execute(out)
    finally:
        sdbench.client.StreamWorkerClient = original


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['execute'])
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(execute(args.run_dir))
