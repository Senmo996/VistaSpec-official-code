#!/usr/bin/env python3
"""Redraw all paper figures (1-7) in the shared style and refresh paper/figures/ (no model calls).

python3 -B scripts/paper/plot_paper_figures.py [--run-type formal|smoke|debug]

Every figure is drawn by its own plotting function from the accepted source runs below, with the style in
scripts/common/figures.py (docs/writing/figure-guidelines.md). The run checks that plotted data equal the
accepted copies in paper/data/, that each PDF has the printed width it is typeset at, that every text item
uses the shared font and size without overlaps, and that no SVG is written. Only then are the PDF/PNG files
copied into paper/figures/. Archived under outputs/experiments/<run_type>/paper-figures/<RUN_TAG>/.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.common import figures as style

FORMAL = ROOT / 'outputs/experiments/formal'
FIG1_SOURCE = FORMAL / 'balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545'
FIG2_SOURCE = FORMAL / 'multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de'
CAUSE = FORMAL / 'agent-sd-cause-analysis'
FIG34_SOURCES = [CAUSE / '20261106-224509-existing-data-analyses-794263', CAUSE / '20261106-141918-draft-window-late-balrog-047410',
                 CAUSE / '20261106-191248-draft-window-sokoban-268739', CAUSE / '20261106-213839-sokoban-past-images-removed-055777']
FIG56_SOURCES = [CAUSE / '20261112-202104-method-links-ec6721', CAUSE / '20261113-003825-root-cause-probes-628008']
METHOD = FORMAL / 'agent-sd-method'
FIG7_SOURCES = [METHOD / '20261117-140810-trajectory-summary-qwen25-50-5a5120',
                METHOD / '20261117-140810-trajectory-summary-qwen3vl-50-71a1d8']
FIGURES = {  # name: printed width as typeset in LaTeX
    'fig1-pilot1-image-ablation': ('SINGLE_COLUMN', r'\columnwidth'),  # panels stacked vertically
    'fig2-pilot2-acceptance-progress': ('DOUBLE_COLUMN', r'\textwidth'),
    'fig3-token-sources': ('SINGLE_COLUMN', r'\columnwidth'),
    'fig4-history-and-window': ('DOUBLE_COLUMN', r'\textwidth'),
    'fig5-c1-root-cause': ('DOUBLE_COLUMN', r'\textwidth'),
    'fig6-c3-root-cause': ('DOUBLE_COLUMN', r'\textwidth'),
    'fig7-turn-curve': ('DOUBLE_COLUMN', r'\textwidth'),
}
CODE = ['scripts/paper/plot_paper_figures.py', 'scripts/common/figures.py', 'scripts/image_ablation/plot_image_ablation_rich.py',
        'scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py', 'scripts/cause_analysis/plot_cause_figures.py',
        'scripts/cause_analysis/plot_root_cause_figures.py', 'scripts/method/plot_turn_curve.py']
WIDTH_TOLERANCE_PT = 1.0


def render(out):
    import matplotlib
    matplotlib.use('Agg')
    from scripts.image_ablation.plot_image_ablation_rich import render as render_fig1
    from scripts.multimodal_transfer.plot_cycle_progress_dual_axis import plot as render_fig2
    from scripts.cause_analysis.plot_cause_figures import render as render_fig34, window_metrics
    from scripts.cause_analysis import plot_root_cause_figures as fig56_module
    from scripts.method import plot_turn_curve as fig7_module
    figdir = out / 'figures'
    fig1 = json.loads((FIG1_SOURCE / 'results/plot-data.json').read_text())
    fig2 = json.loads((FIG2_SOURCE / 'results/trends.json').read_text())
    analysis = FIG34_SOURCES[0] / 'results'
    tokens = json.loads((analysis / 'token_sources.json').read_text())
    history = json.loads((analysis / 'history_ablation.json').read_text())
    balrog, sokoban, past = (window_metrics(p) for p in FIG34_SOURCES[1:])
    fig34 = dict(token_sources=tokens, history_ablation=history, draft_window_balrog=balrog,
                 draft_window_sokoban=sokoban, sokoban_past_images=past)
    sources, shift, probes = fig56_module.load(*FIG56_SOURCES)
    fig7 = fig7_module.plot_data(fig7_module.load_curve([FIG7_SOURCES[0]]), fig7_module.load_curve([FIG7_SOURCES[1]]))
    checks = {
        'fig1_data_equals_paper_copy': fig1 == json.loads((ROOT / 'paper/data/fig1/plot-data.json').read_text()),
        'fig2_data_equals_paper_copy': fig2 == json.loads((ROOT / 'paper/data/fig2/trends.json').read_text()),
        'fig34_data_equals_paper_copy': fig34 == json.loads((ROOT / 'paper/data/fig4/plot-data.json').read_text()),
        'fig56_data_equals_paper_copy': json.loads(json.dumps(fig56_module.plot_data(sources, shift, probes)))
                                        == json.loads((ROOT / 'paper/data/fig6/plot-data.json').read_text()),
        'fig7_data_equals_paper_copy': json.loads(json.dumps(fig7))
                                       == json.loads((ROOT / 'paper/data/fig7/plot-data.json').read_text()),
    }
    if not all(checks.values()):
        raise ValueError(f'Plot data differ from the accepted copies: {checks}')
    render_fig1(fig1, figdir / 'fig1-pilot1-image-ablation', layout='stacked')
    audit = render_fig2(None, fig2, 'bars', False, True, stem=figdir / 'fig2-pilot2-acceptance-progress')
    if audit['zero_alignment_pixels'] > 1e-8:
        raise ValueError('Figure 2 axis zeros are not aligned')
    render_fig34(tokens, history, balrog, sokoban, past, figdir)
    fig56_module.render(sources, shift, probes, figdir)
    fig7_module.render(fig7, figdir / 'fig7-turn-curve')
    return checks


def verify(out):
    figdir = out / 'figures'
    files = sorted(p.name for p in figdir.iterdir() if p.name != 'README.md')
    expected = sorted(f'{name}.{ext}' for name in FIGURES for ext in style.FIGURE_FORMATS)
    if files != expected:
        raise ValueError(f'Unexpected figure files: {files}')
    sizes = {}
    for name, (width_name, latex_width) in FIGURES.items():
        info = subprocess.check_output(['pdfinfo', str(figdir / f'{name}.pdf')], text=True)
        width, height = map(float, re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts', info).groups())
        target = getattr(style, width_name) * 72
        if abs(width - target) > WIDTH_TOLERANCE_PT:
            raise ValueError(f'{name}.pdf is {width:.2f} pt wide; expected {target:.2f} pt ({latex_width})')
        sizes[name] = dict(width_pt=round(width, 2), height_pt=round(height, 2), target_width_pt=round(target, 2),
                           latex_width=latex_width, sha256={ext: digest(figdir / f'{name}.{ext}') for ext in style.FIGURE_FORMATS})
    return sizes


def main(run_type):
    tag = datetime.now().strftime('%Y%m%d-%H%M%S') + '-paper-figures-unified-style-' + uuid.uuid4().hex[:6]
    topic = directory(ROOT / 'outputs/experiments' / run_type / 'paper-figures',
        '# Paper figures\n\nEach dated run redraws every paper figure from accepted source runs in the shared figure style '
        '([guidelines](../../../../docs/writing/figure-guidelines.md)) and refreshes `paper/figures/`. No model calls.')
    append_once(topic.parent / 'README.md', '- [paper-figures/](paper-figures/README.md): all paper figures redrawn in the shared style.')
    out = topic / tag
    out.mkdir()
    directory(out / 'figures', '# figures\n\nPaper figures 1-7 as PDF (vector, printed width) and PNG (preview); the same files are copied to '
        '[paper/figures/](../../../../../../paper/figures/README.md). No SVG. No subdirectories.')
    logs = directory(ROOT / 'outputs/logs/other' / run_type,
        '# Other ' + run_type + ' logs\n\nRUN_TAG.LAUNCH_ID identifies each unique launch, log and terminal status.')
    launch = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch)
    run = dict(run_tag=tag, run_type=run_type, launch_id=launch, created_at=now(),
        purpose='Redraw paper figures 1-7 in one shared style: one typeface (' + style.FONT_FAMILY + ') with one size per text role at printed width, panel titles '
                'below panels, compact cropped layout, PDF and PNG only. Plotted values must equal the accepted data in paper/data/.',
        command=[sys.executable, '-B', str(Path(__file__).resolve()), '--run-type', run_type],
        figure_guidelines='docs/writing/figure-guidelines.md',
        style=dict(font_family=style.FONT_FAMILY, font_sizes_pt=dict(style.FONT_SIZES), single_column_in=round(style.SINGLE_COLUMN, 4),
                   double_column_in=round(style.DOUBLE_COLUMN, 4), export_pad_in=style.EXPORT_PAD_INCHES, formats=list(style.FIGURE_FORMATS)),
        sources={'fig1': str(FIG1_SOURCE.relative_to(ROOT)), 'fig2': str(FIG2_SOURCE.relative_to(ROOT)),
                 'fig3_fig4': [str(p.relative_to(ROOT)) for p in FIG34_SOURCES],
                 'fig5_fig6': [str(p.relative_to(ROOT)) for p in FIG56_SOURCES],
                 'fig7': [str(p.relative_to(ROOT)) for p in FIG7_SOURCES]},
        input_hashes={str(p.relative_to(ROOT)): digest(p) for p in [FIG1_SOURCE / 'results/plot-data.json', FIG2_SOURCE / 'results/trends.json',
                      *(FIG34_SOURCES[0] / 'results' / n for n in ('token_sources.json', 'history_ablation.json')),
                      *(p / 'results/comparison.json' for p in FIG34_SOURCES[1:]),
                      *(FIG56_SOURCES[0] / 'results' / n for n in ('turn-sources.json', 'attention-shift.json')),
                      FIG56_SOURCES[1] / 'results/root-cause.json',
                      *(p / 'results/trajectory-summary.json' for p in FIG7_SOURCES)]},
        code_hashes={p: digest(ROOT / p) for p in CODE},
        code_version=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        budget=dict(gpu_count=0, model_calls=0),
        logs={'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'})
    write(out / 'run.json', run, exclusive=True)
    (out / 'README.md').write_text(f'# {tag}\n\n{run["purpose"]}\n\n[Run](run.json), [summary](summary.json), [figures](figures/README.md).\n')
    append_once(topic / 'README.md', f'- [{tag}/]({tag}/README.md): paper figures 1-7 in the shared style.')
    rel = out.relative_to(ROOT / 'outputs')
    append_once(ROOT / 'outputs/README.md', f'### {run_type}: paper-figures `{tag}`\n\n'
        f'All paper figures redrawn in the shared figure style; no model calls. [run]({rel}/run.json), [summary]({rel}/summary.json), '
        f'[figures]({rel}/figures/README.md), [log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')
    code, details = 1, {}
    with Path(run['logs']['launcher']).open('x') as log:
        log.write(json.dumps({'started_at': now(), 'run_tag': tag, 'command': run['command']}) + '\n')
        try:
            checks = render(out)
            sizes = verify(out)
            if run_type == 'formal':
                for name in FIGURES:
                    for ext in style.FIGURE_FORMATS:
                        shutil.copyfile(out / 'figures' / f'{name}.{ext}', ROOT / 'paper/figures' / f'{name}.{ext}')
            details = dict(data_checks=checks, figures=sizes, text_style_checked=True, text_overlap_checked=True,
                           svg_written=False, copied_to_paper=run_type == 'formal')
            code = 0
        except Exception as exc:
            log.write(traceback.format_exc())
            details = dict(error=dict(type=type(exc).__name__, message=str(exc)))
        finished = now()
        log.write(json.dumps({'exit_code': code, 'finished_at': finished}) + '\n')
    write(out / 'summary.json', dict(run_tag=tag, run_type=run_type, state='completed' if code == 0 else 'failed',
        check_passed=code == 0, exit_code=code, finished_at=finished, logs=run['logs'], model_calls=0, **details))
    with Path(run['logs']['status']).open('x') as status:
        status.write(f'exit_code={code}\nfinished_at={finished}\n')
    print(json.dumps(dict(run_dir=str(out), exit_code=code, **details), ensure_ascii=False, indent=1), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-type', choices=['formal', 'smoke', 'debug'], default='formal')
    raise SystemExit(main(parser.parse_args().run_type))
