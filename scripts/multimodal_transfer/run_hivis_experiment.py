#!/usr/bin/env python3
"""Persistently gate the authorized HiViS reruns on actual completed checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, seal, launch


def wait(out, path, stage):
    path = Path(path)
    run = json.loads((path / 'run.json').read_text())
    while True:
        state = json.loads((path / 'summary.json').read_text())
        status = Path(run['logs']['status'])
        write(out / 'live.json', dict(stage=stage, dependency=str(path), state=state.get('state'), at=now()))
        if state.get('exit_code') is not None and status.exists():
            fields = dict(line.split('=', 1) for line in status.read_text().splitlines() if '=' in line)
            if state['exit_code'] != 0 or fields.get('exit_code') != '0' or not state.get('check_passed'):
                raise ValueError('Prerequisite failed: ' + str(path))
            return state
        print(json.dumps(dict(at=now(), waiting_for=stage, dependency=str(path))), flush=True)
        time.sleep(30)


def prepare_child(out, label, python, script, arguments, children):
    command = [str(ROOT / python), '-B', str(ROOT / script), 'prepare', *map(str, arguments)]
    print(json.dumps(dict(stage='preparing', child=label, command=command)), flush=True)
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    path = out / 'results' / (label + '-prepare.log')
    path.write_text(result.stdout)
    if result.returncode:
        raise ValueError(f'Child preparation failed ({label}); inspect {path}')
    metadata = None
    for line in result.stdout.splitlines():
        try:
            candidate = json.loads(line)
        except ValueError:
            continue
        if isinstance(candidate, dict) and 'run_dir' in candidate:
            metadata = candidate
    if metadata is None:
        raise ValueError('Child preparation did not return run_dir: ' + label)
    children[label] = metadata['run_dir']
    write(out / 'children.json', children)
    print(json.dumps(dict(stage='launched', child=label, **metadata)), flush=True)
    return Path(metadata['run_dir'])


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    children = dict(run['existing_children'])
    code, error, screen_summary = 1, None, None
    try:
        for path, sha in run['source_hashes'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Frozen orchestration source changed: ' + path)
        write(out / 'children.json', children, exclusive=True)
        wait(out, run['model_run'], 'short_native_correctness')
        if run.get('candidate_check'):
            wait(out, run['candidate_check'], 'gemma_priority_candidate_identity')
            if digest(run['candidate_manifest']) != run['candidate_manifest_sha256']:
                raise ValueError('Priority candidate manifest changed')
        wait(out, run['capacity_run'], 'capacity_65535_and_agent_pilot')
        validation = prepare_child(out, 'static_validation', 'envs/qwen-msd/bin/python', 'scripts/multimodal_transfer/run_stage2_static.py',
            ['--run-type', 'smoke', '--data-run', run['data_run'], '--model-run', run['model_run'],
             '--prerequisite', run['capacity_run']], children)
        wait(out, validation, 'static_validation')
        static = prepare_child(out, 'static_formal', 'envs/qwen-msd/bin/python', 'scripts/multimodal_transfer/run_stage2_static.py',
            ['--run-type', 'formal', '--data-run', run['data_run'], '--model-run', run['model_run'],
             '--prerequisite', validation, '--prerequisite', run['capacity_run']], children)
        screening = prepare_child(out, 'screening_formal', 'envs/balrog-games/bin/python', 'scripts/multimodal_transfer/screen_stage2_balrog.py',
            ['--pilot', run['capacity_run'], '--static-run', static, '--model-run', run['model_run'],
             '--cpu-check', run['cpu_run'],
             *(['--candidate-manifest', run['candidate_manifest']] if run.get('candidate_manifest') else [])], children)
        wait(out, static, 'static_test100')
        screen_summary = wait(out, screening, 'balrog_success100_screening')
        if not screen_summary.get('target_reached'):
            raise ValueError('Frozen 300-candidate pool ended before 100 successes; preserve all outcomes and do not expand automatically')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type='formal', state='completed' if code == 0 else 'failed',
        exit_code=code, check_passed=code == 0, finished_at=now(), logs=run['logs'], children=children,
        error=error, selected_balrog_tasks=screen_summary.get('selected_count') if screen_summary else None,
        workload='Orchestration of new validation, fixed static test100 and fresh success100 screening; measured results remain in formal child runs.',
        next_stage='Selected-task full-history and no-history formal replay plus cross-condition analysis remain separate; this controller does not claim that analysis is complete.'))
    return code


def prepare(model, capacity, cpu, data, candidate_check=None, supersedes=None):
    out, run = archive('formal', 'hivis-65535-gemma-priority-reruns' if candidate_check else 'hivis-65535-authorized-reruns', 'eval')
    directory(out / 'results', '# Child preparation records\n\nExact preparation commands and outputs; child runs retain independent type, logs and real exit status.')
    scripts = ['scripts/multimodal_transfer/run_hivis_experiment.py', 'scripts/multimodal_transfer/run_stage2_static.py', 'scripts/multimodal_transfer/screen_stage2_balrog.py']
    run.update(purpose='Rerun all previously executed MSD conditions using AR/HiViS/HiViS+ViSkip at total context 65535, after actual correctness and capacity gates',
        question='Does the selected official multimodal draft accelerate static QA, and which new BALROG candidates succeed under the common configuration?',
        experiment_plan='docs/research/multimodal-agent-transfer.md', model_run=str(model), capacity_run=str(capacity), cpu_run=str(cpu), data_run=str(data),
        existing_children=dict(model_check=str(model), capacity_and_agent_check=str(capacity)),
        budget=dict(static_tasks=100, static_methods=3, validation_tasks=8, balrog_candidates=300,
            balrog_target_successes=100, max_turns=64, max_new_tokens=8192, max_context_tokens=65535,
            gpu_count=8, formal_wall_clock_limit=None, automatic_retries=0),
        seed=1234, code_version=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        source_hashes={name:digest(ROOT/name) for name in scripts},
        acceptance='All prerequisites and both new formal runs exit zero; static100 complete and exact; newly screened BALROG100 frozen. No conversion of old MSD/smoke results into new formal data.')
    if candidate_check:
        check = json.loads((candidate_check / 'summary.json').read_text())
        if not check.get('check_passed') or check.get('exit_code') != 0:
            raise ValueError('Priority candidate check must have passed')
        run.update(candidate_check=str(candidate_check), candidate_manifest=check['candidate_manifest'],
                   candidate_manifest_sha256=digest(check['candidate_manifest']),
                   candidate_policy='Gemma all-method-success100 first, then deduplicated original new candidates; at most 300 total, fresh Qwen success screening',
                   supersedes=str(supersedes) if supersedes else None)
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare','execute'])
    for name in ('run-dir','model-run','capacity-run','cpu-run','data-run','candidate-check','supersedes'):
        p.add_argument('--'+name, type=Path)
    a=p.parse_args()
    raise SystemExit(prepare(a.model_run.absolute(),a.capacity_run.absolute(),a.cpu_run.absolute(),a.data_run.absolute(),
                            a.candidate_check.absolute() if a.candidate_check else None,
                            a.supersedes.absolute() if a.supersedes else None)
                     if a.action=='prepare' else execute(a.run_dir))
