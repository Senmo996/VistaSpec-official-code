#!/usr/bin/env python3
"""Preserve a failed checkout and restore only the pinned runtime source tree."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction import bootstrap_reproduction as bootstrap


def operation():
    records = bootstrap.manifest_records(ROOT, 'third_party')
    record = next(r for r in records if r['name'] == 'Minigrid-BALROG')
    path = bootstrap.resource_path(ROOT, 'third_party', record)
    if subprocess.run(['pgrep', '-x', 'git'], capture_output=True).returncode == 0:
        raise ValueError('A git process is still present; do not move a possibly active checkout')
    if bootstrap.git(path, 'rev-parse', 'HEAD').strip() != record['commit']:
        raise ValueError('Unexpected source revision; inspect before recovery')
    archived = Path(os.environ['TMPDIR']) / 'minigrid-interrupted-checkout'
    path.rename(archived)
    (Path(os.environ['TMPDIR']) / 'path-map.json').write_text(json.dumps({str(path): str(archived)}, indent=2))
    path.mkdir()
    bootstrap.git(path, 'init')
    bootstrap.git(path, 'remote', 'add', 'origin', record['url'])
    bootstrap.git(path, 'config', 'remote.origin.promisor', 'true')
    bootstrap.git(path, 'config', 'remote.origin.partialclonefilter', 'blob:none')
    bootstrap.git(path, 'config', 'core.sparseCheckout', 'true')
    (path / '.git/info/sparse-checkout').write_text('/*\n!/docs/\n!/figures/\n')
    bootstrap.git(path, 'fetch', '--depth', '1', '--filter=blob:none', 'origin', record['commit'])
    bootstrap.git(path, 'checkout', '--detach', record['commit'])
    bootstrap.check_checkout(path, record['commit'])
    for item in records:
        bootstrap.ensure_source(ROOT, item)


if __name__ == '__main__':
    raise SystemExit(bootstrap.recorded_operation(ROOT, 'source-checkout-rebuild', operation))
