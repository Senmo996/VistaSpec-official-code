#!/usr/bin/env python3
"""Resume the pinned HiViS weight, retaining the old stopped range-download evidence."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch
from scripts.multimodal_transfer.prepare_msd_viskip import fetch_weight
from scripts.multimodal_transfer.prepare_multimodal_stage2 import fetch
from scripts.multimodal_transfer.check_msd_backend import file_identity

NAME = 'HiViS-Qwen2.5-VL-7B-Instruct'


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error = 1, None
    try:
        for name, sha in run['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise ValueError('Preparation source changed: ' + name)
        record = run['model']
        receipts = []
        for item in record['files']:
            receipts.append(fetch_weight(record, item, run, out) if item['path'] == 'model.safetensors'
                            else fetch(record, item, {}, Path(run['tmp_dir'])))
        identities = {item['path']: file_identity(ROOT / 'models' / NAME / item['path']) for item in record['files']}
        write(out / 'results/model.json', {'model': record, 'files': receipts,
              'identities': identities, 'verified_at': now()}, exclusive=True)
        manifest_path = ROOT / 'models/manifest.json'
        manifest = json.loads(manifest_path.read_text())
        selected = next(x for x in manifest['models'] if x['name'] == NAME)
        selected.update(status='verified', verification_receipt=str((out / 'results/model.json').relative_to(ROOT)))
        write(manifest_path, manifest)
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = {'type': type(exc).__name__, 'message': str(exc)}
    write(out / 'summary.json', {'run_tag': out.name, 'run_type': 'smoke', 'exit_code': code,
          'state': 'completed' if code == 0 else 'failed', 'check_passed': code == 0,
          'error': error, 'finished_at': now(), 'logs': run['logs'], 'gpu_calls': 0,
          'note': 'Weight integrity only; no model or context-capacity claims.'})
    return code


def prepare():
    record = next(x for x in json.loads((ROOT / 'models/manifest.json').read_text())['models'] if x['name'] == NAME)
    old = ROOT / 'outputs/experiments/smoke/multimodal-agent-transfer/20261028-100423-qwen-vispec-hivis-resources-cb00f1'
    if json.loads((old / 'summary.json').read_text()).get('exit_code') is None:
        raise ValueError('Old resource task has not terminated')
    out, run = archive('smoke', 'hivis-checkpoint-resume', purpose='other')
    directory(out / 'results', '# HiViS integrity evidence\n\nPinned file receipts and old-to-new partial download mappings.')
    sources = ['scripts/multimodal_transfer/prepare_hivis.py', 'scripts/multimodal_transfer/prepare_msd_viskip.py',
               'scripts/multimodal_transfer/prepare_multimodal_stage2.py', 'scripts/multimodal_transfer/stage2_runs.py']
    run.update(purpose='Restore the official HiViS Qwen2.5 draft selected for AR/HiViS/HiViS+ViSkip at total context 65535',
               model=record, resume_from=str(old),
               source_hashes={name: digest(ROOT / name) for name in sources},
               budget={'gpu_calls': 0, 'model_bytes': sum(x['size'] for x in record['files']),
                       'attempts_per_segment': 3, 'stall_timeout_seconds': 120, 'wall_clock_limit': None})
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps({'run_dir': str(out), 'tmux_session': run['tmux_session'], 'logs': run['logs']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'execute'])
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare() if args.action == 'prepare' else execute(args.run_dir))
