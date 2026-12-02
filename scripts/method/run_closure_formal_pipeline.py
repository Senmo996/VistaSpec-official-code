#!/usr/bin/env python3
"""Coordinated formal execution pipeline for all 5 supplementary closure experiments on GPUs 0..5.

Lane B (GPU 1, single-GPU profile checks, ~115 min):
  - Exp 5a: analyze_rectifier_headroom.py --run-type formal --model qwen25 --tasks 3 --gpus 1
  - Exp 5b: analyze_position_compaction.py --run-type formal --tasks 3 --gpus 1 --headroom <5a_dir>

Lane A (GPUs 2..5, and (0, 1) automatically once free):
  - Stage A1 (Exp 1 train): 4-fold LOBO multi-depth C3 training on GPUs 2,3,4,5
  - Stage A2 (Exp 3):       Single-turn zero-hidden-history safety on ScienceQA + AI2D (200 requests)
  - Stage A3 (Exp 1+2):     24-task (760-request) C3 objective & zero-shot LOBO decoding ablation
  - Stage A4 (Exp 4):       Qwen3.5-9B Sokoban 50-task (400-request) C1/C2/C3 & K={4,8,16} ablation

Strictly verifies exit_code == 0 and check_passed == true after every stage before advancing.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
PY_QWEN25 = ROOT / 'envs/qwen-msd/bin/python'
PY_QWEN35 = ROOT / 'envs/qwen35/bin/python'
STATE_PATH = ROOT / 'outputs/logs/eval/formal/closure_formal_pipeline_state.json'
LOCK_GPU1 = ROOT / 'outputs/logs/profile/formal/gpu1_exp5.lock'

_state_lock = threading.Lock()
STATE = {
    'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    'lane_a_stage': 'starting',
    'lane_b_stage': 'starting',
    'runs': {},
    'error': None,
    'all_passed': False,
}


def save_state(**updates):
    with _state_lock:
        STATE.update(updates)
        STATE['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_suffix('.tmp')
        tmp.write_text(json.dumps(STATE, indent=2) + '\n')
        tmp.replace(STATE_PATH)


def record_run(key, info):
    with _state_lock:
        STATE['runs'][key] = info
    save_state()


def log(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


def run_prepare(cmd):
    log(f'PREPARE: {" ".join(str(x) for x in cmd)}')
    out = subprocess.check_output([str(x) for x in cmd], cwd=ROOT, text=True)
    log(f'PREPARE_OUT: {out.strip()}')
    return json.loads(out)


def wait_for_gpus_free(gpu_indices, timeout_s=120):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        raw = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
            text=True,
        )
        mem = {}
        for line in raw.strip().splitlines():
            i_s, m_s = [x.strip() for x in line.split(',')]
            mem[int(i_s)] = int(m_s)
        if all(mem.get(g, 99999) < 500 for g in gpu_indices):
            return
        time.sleep(5)
    raise RuntimeError(f'Timed out waiting for GPUs {gpu_indices} to drop below 500 MiB')


def wait_for_run(label, run_dir_str, status_path_str):
    run_dir = Path(run_dir_str)
    status_path = Path(status_path_str)
    summary_path = run_dir / 'summary.json'
    while True:
        if status_path.exists():
            txt = status_path.read_text()
            if 'exit_code=' in txt:
                # Give summary.json up to 5s to flush if status wrote right after Python return
                time.sleep(2)
                s = json.loads(summary_path.read_text())
                if s.get('state') != 'completed' or s.get('check_passed') is not True or s.get('exit_code') != 0:
                    raise RuntimeError(f'{label} failed: {s}')
                log(f'COMPLETED OK: {label} -> {run_dir.name}')
                return s
        if summary_path.exists():
            s = json.loads(summary_path.read_text())
            if s.get('state') in ('completed', 'failed'):
                if s.get('state') != 'completed' or s.get('check_passed') is not True or s.get('exit_code') != 0:
                    raise RuntimeError(f'{label} failed: {s}')
                log(f'COMPLETED OK: {label} -> {run_dir.name}')
                return s
        time.sleep(25)


def run_lane_b():
    LOCK_GPU1.parent.mkdir(parents=True, exist_ok=True)
    LOCK_GPU1.write_text(f'locked_at={time.strftime("%Y-%m-%dT%H:%M:%S%z")}\n')
    try:
        save_state(lane_b_stage='exp5_headroom')
        wait_for_gpus_free([1], timeout_s=60)
        h_info = run_prepare([
            PY_QWEN25, '-B', 'scripts/method/analyze_rectifier_headroom.py',
            'prepare', '--run-type', 'formal', '--model', 'qwen25', '--tasks', '3', '--gpus', '1',
        ])
        record_run('exp5_headroom', h_info)
        wait_for_run('exp5_headroom', h_info['run_dir'], h_info['logs']['status'])

        save_state(lane_b_stage='exp5_position_compaction')
        wait_for_gpus_free([1], timeout_s=90)
        p_info = run_prepare([
            PY_QWEN25, '-B', 'scripts/method/analyze_position_compaction.py',
            'prepare', '--run-type', 'formal', '--tasks', '3', '--gpus', '1',
            '--headroom', h_info['run_dir'],
        ])
        record_run('exp5_position_compaction', p_info)
        wait_for_run('exp5_position_compaction', p_info['run_dir'], p_info['logs']['status'])
        save_state(lane_b_stage='completed')
    finally:
        LOCK_GPU1.unlink(missing_ok=True)


def verify_completed_run(run_dir_str, label):
    run_dir = Path(run_dir_str)
    s = json.loads((run_dir / 'summary.json').read_text())
    if s.get('state') != 'completed' or s.get('check_passed') is not True or s.get('exit_code') != 0:
        raise RuntimeError(f'Cannot resume: {label} ({run_dir}) is not completed+passed: {s}')
    log(f'VERIFIED COMPLETED: {label} -> {run_dir.name}')
    return s


def run_lane_a(resume=False, prev_ablation_dir=None):
    if resume:
        lobo_ckpts = dict(STATE['runs']['exp1_lobo_checkpoints'])
        for fold in STATE['runs']['exp1_lobo_train']['folds']:
            verify_completed_run(fold['run_dir'], f"lobo_no_{fold['exclude_benchmark']}")
        for b, ck in lobo_ckpts.items():
            if not Path(ck).exists():
                raise FileNotFoundError(f'Missing LOBO checkpoint {ck} for {b}')
        verify_completed_run(STATE['runs']['exp3_static_safety']['run_dir'], 'exp3_static_safety')
    else:
        # Stage A1: 4-fold LOBO formal training on GPUs 2, 3, 4, 5
        save_state(lane_a_stage='exp1_lobo_train')
        wait_for_gpus_free([2, 3, 4, 5], timeout_s=60)
        lobo_out = run_prepare([
            PY_QWEN25, '-B', 'scripts/method/run_c3_closure.py',
            'prepare-lobo', '--run-type', 'formal', '--exclude-bench', 'all', '--gpus', '2,3,4,5',
        ])
        record_run('exp1_lobo_train', lobo_out)
        lobo_ckpts = {}
        for fold in lobo_out['folds']:
            b = fold['exclude_benchmark']
            s = wait_for_run(f'lobo_no_{b}', fold['run_dir'], fold['logs']['status'])
            ck = Path(s['checkpoint'])
            if not ck.exists():
                raise FileNotFoundError(f'Missing LOBO checkpoint {ck}')
            lobo_ckpts[b] = str(ck)
        record_run('exp1_lobo_checkpoints', lobo_ckpts)

        # Stage A2: Single-turn zero-hidden-history safety check (200 ScienceQA + AI2D requests)
        save_state(lane_a_stage='exp3_static_safety')
        wait_for_gpus_free([2, 3, 4, 5], timeout_s=120)
        stat_info = run_prepare([
            PY_QWEN25, '-B', 'scripts/method/run_c3_closure.py',
            'prepare-static', '--run-type', 'formal', '--max-pairs', '3',
        ])
        record_run('exp3_static_safety', stat_info)
        wait_for_run('exp3_static_safety', stat_info['run_dir'], stat_info['logs']['status'])

    # Stage A3: 24-task (760-request) C3 objective & 4-fold zero-shot LOBO decoding ablation
    save_state(lane_a_stage='exp1_exp2_ablation', error=None)
    wait_for_gpus_free([0, 1, 2, 3, 4, 5] if resume else [2, 3, 4, 5], timeout_s=120)
    abl_cmd = [
        PY_QWEN25, '-B', 'scripts/method/run_c3_closure.py',
        'prepare-ablation', '--run-type', 'formal', '--max-pairs', '3',
    ]
    if prev_ablation_dir:
        prev_list = prev_ablation_dir if isinstance(prev_ablation_dir, list) else [prev_ablation_dir]
        for pd in prev_list:
            abl_cmd.extend(['--reuse-shards-from', str(pd)])
    for b in ('balrog', 'sokoban', 'crafter', 'osworld'):
        abl_cmd.extend(['--lobo', f'{b}={lobo_ckpts[b]}'])
    abl_info = run_prepare(abl_cmd)
    record_run('exp1_exp2_ablation', abl_info)
    wait_for_run('exp1_exp2_ablation', abl_info['run_dir'], abl_info['logs']['status'])

    # Stage A4: Qwen3.5-9B Sokoban 50-task (400-request) component breakdown & K={4,8,16} sweep
    save_state(lane_a_stage='exp4_qwen35_sokoban_ablation')
    wait_for_gpus_free([0, 1, 2, 3, 4, 5] if resume else [2, 3, 4, 5], timeout_s=120)
    q35_info = run_prepare([
        PY_QWEN35, '-B', 'scripts/method/qwen35_sokoban_ablation.py',
        'prepare', '--run-type', 'formal', '--max-pairs', '3',
    ])
    record_run('exp4_qwen35_sokoban_ablation', q35_info)
    wait_for_run('exp4_qwen35_sokoban_ablation', q35_info['run_dir'], q35_info['logs']['status'])
    save_state(lane_a_stage='completed')


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', action='store_true', help='Resume from Stage A3 using verified completed runs in state JSON')
    args = ap.parse_args()

    if args.resume:
        prev_state = json.loads(STATE_PATH.read_text())
        STATE.update(prev_state)
        STATE['resumed_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        STATE['error'] = None
        STATE['all_passed'] = False
        LOCK_GPU1.unlink(missing_ok=True)
        verify_completed_run(STATE['runs']['exp5_headroom']['run_dir'], 'exp5_headroom')
        verify_completed_run(STATE['runs']['exp5_position_compaction']['run_dir'], 'exp5_position_compaction')
        save_state(lane_b_stage='completed')
        prev_abls = []
        for k in ('exp1_exp2_ablation_attempt1', 'exp1_exp2_ablation_attempt2', 'exp1_exp2_ablation'):
            rd = STATE['runs'].get(k, {}).get('run_dir')
            if rd and rd not in prev_abls:
                prev_abls.append(rd)
        if 'exp1_exp2_ablation' in STATE['runs']:
            attempt_idx = 1
            while f'exp1_exp2_ablation_attempt{attempt_idx}' in STATE['runs']:
                attempt_idx += 1
            STATE['runs'][f'exp1_exp2_ablation_attempt{attempt_idx}'] = STATE['runs']['exp1_exp2_ablation']
        try:
            run_lane_a(resume=True, prev_ablation_dir=prev_abls)
        except BaseException as exc:
            traceback.print_exc()
            save_state(lane_a_stage='failed', error=repr(exc))
            raise SystemExit(1)
        save_state(all_passed=True, finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        log('ALL 5 FORMAL CLOSURE EXPERIMENTS COMPLETED AND VERIFIED.')
        return

    lane_b_err = []

    def _target_b():
        try:
            run_lane_b()
        except BaseException as exc:
            traceback.print_exc()
            lane_b_err.append(repr(exc))
            save_state(lane_b_stage='failed', error=repr(exc))

    t_b = threading.Thread(target=_target_b, name='lane-b-exp5', daemon=False)
    t_b.start()
    try:
        run_lane_a()
    except BaseException as exc:
        traceback.print_exc()
        save_state(lane_a_stage='failed', error=repr(exc))
        t_b.join()
        raise SystemExit(1)

    t_b.join()
    if lane_b_err:
        raise SystemExit(1)
    save_state(all_passed=True, finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    log('ALL 5 FORMAL CLOSURE EXPERIMENTS COMPLETED AND VERIFIED.')


if __name__ == '__main__':
    main()
