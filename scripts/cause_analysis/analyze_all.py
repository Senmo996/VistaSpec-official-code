"""Run every zero-model-call cause analysis on existing results and archive them as one analysis run.

prepare   archive a run and start it in tmux
execute --run-dir DIR   run each analyze_*.py with the interpreter it needs and write results/<name>.json
"""
import argparse, json, subprocess, sys, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cause_analysis.runs import archive, launch, seal
from scripts.common.alfworld_runs import digest, directory, now, write

ANALYSES = {  # name: (interpreter, what it shows)
    'image_turn_trend': ('python3', 'Gemma image ablation: accepted length by turn with vs without images'),
    'token_sources': ('envs/gemma/bin/python', 'Gemma image ablation: acceptance by token source (prompt copy / self copy / novel)'),
    'history_ablation': ('python3', 'HiViS on BALROG: accepted length by turn, full history vs no history'),
    'late_token_sources': ('envs/qwen-msd/bin/python', 'HiViS full history: token sources and acceptance early vs late'),
    'overhead': ('python3', 'HiViS identical outputs: speedup loss split into acceptance and per-cycle cost'),
    'visual_words': ('envs/gemma/bin/python', 'Gemma image ablation: words over-represented with images (what the novel content is)'),
    'gemma_trajectory': ('python3', 'Gemma EAGLE-3/DFlash acceptance along trajectories, BALROG vs ALFWorld'),
    'draft_window': ('python3', 'Draft-only attention window runs: task-paired changes with bootstrap intervals'),
    'window_token_sources_balrog': ('envs/qwen-msd/bin/python', 'BALROG draft-window run: token sources and hit rate by phase and variant'),
    'window_token_sources_sokoban': ('envs/qwen-msd/bin/python', 'Sokoban draft-window run: token sources and hit rate by phase and variant'),
    'past_images': ('python3', 'Sokoban late turns: past images removed vs full history, task-paired, incl. identical outputs'),
}
SCRIPTS = {'window_token_sources_balrog': 'window_token_sources', 'window_token_sources_sokoban': 'window_token_sources'}
BALROG_WINDOW = 'outputs/experiments/formal/agent-sd-cause-analysis/20261106-141918-draft-window-late-balrog-047410'
SOKOBAN_WINDOW = 'outputs/experiments/formal/agent-sd-cause-analysis/20261106-191248-draft-window-sokoban-268739'
SOKOBAN_PAST_IMAGES = 'outputs/experiments/formal/agent-sd-cause-analysis/20261106-213839-sokoban-past-images-removed-055777'
EXTRA_ARGS = {'draft_window': [BALROG_WINDOW, SOKOBAN_WINDOW], 'window_token_sources_balrog': [BALROG_WINDOW],
              'window_token_sources_sokoban': [SOKOBAN_WINDOW], 'past_images': [SOKOBAN_PAST_IMAGES, SOKOBAN_WINDOW]}


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    results, code, error = {}, 1, None
    try:
        for name, (python, _) in ANALYSES.items():
            script = ROOT / 'scripts/cause_analysis' / f'analyze_{SCRIPTS.get(name, name)}.py'
            target = out / 'results' / f'{name}.json'
            print(json.dumps(dict(at=now(), analysis=name)), flush=True)
            proc = subprocess.run([python, '-B', str(script), str(target), *EXTRA_ARGS.get(name, [])], cwd=ROOT, text=True, capture_output=True)
            print(proc.stdout[-4000:], flush=True)
            if proc.returncode != 0:
                raise RuntimeError(f'{name} failed: {proc.stderr[-2000:]}')
            results[name] = str(target.relative_to(out))
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], state='completed' if code == 0 else 'failed',
          check_passed=code == 0, exit_code=code, finished_at=now(), logs=run['logs'], error=error, results=results), )
    return code


def prepare():
    out, run = archive('formal', 'existing-data-analyses', 'profile')
    directory(out / 'results', '# results\n\nOne JSON per analysis; see the run README and docs/research/agent-sd-cause-analysis.md.')
    scripts = sorted({ROOT / 'scripts/cause_analysis' / f'analyze_{SCRIPTS.get(n, n)}.py' for n in ANALYSES}) + [Path(__file__)]
    run.update(purpose='Zero-model-call cause analyses on existing formal results (image ablation, experiment one/two traces).',
               analyses={k: v[1] for k, v in ANALYSES.items()},
               sources=['outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3',
                        'outputs/experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc',
                        'outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a',
                        'outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b',
                        'outputs/experiments/formal/balrog-reproduction', 'outputs/experiments/formal/success-conditioned-agent',
                        'outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df',
                        BALROG_WINDOW, SOKOBAN_WINDOW, SOKOBAN_PAST_IMAGES],
               budget=dict(gpu_count=0, model_calls=0), source_hashes={str(p.relative_to(ROOT)): digest(p) for p in scripts})
    seal(out, run, [sys.executable, '-B', '-u', __file__, 'execute', '--run-dir', out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), tmux_session=run['tmux_session'], logs=run['logs'])))
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'execute']); p.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    raise SystemExit(prepare() if a.action == 'prepare' else execute(a.run_dir))
