"""Per-turn speedup curve of the whole-trajectory main runs (no model calls).

python -B scripts/method/plot_turn_curve.py OUT_DIR --source RUN_DIR [--qwen3-source RUN_DIR ...]
Writes fig7-turn-curve.{pdf,png} and plot-data.json to OUT_DIR. Source arguments accept either
run_method_screen.py trajectory runs or archived summarize_trajectory.py runs (results/trajectory-summary.json).
The data are the per-stratum decode speedups: one point per sampled stratum (k-th of 8 equal parts of every
trajectory), placed at the stratum midpoint as a share of the trajectory. One panel per benchmark, drawn at
full text width. Style follows docs/writing/figure-guidelines.md. Dashed open markers are the original
drafters, solid filled markers the same drafter with ReTurn.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.figures import (DOUBLE_COLUMN, apply_style, check_axis_titles, check_no_text_overlap,
                                    check_text_style, panel_titles_below, save_figure)

RULE, MUTED = '#DCE3EB', '#6B7788'
HIVIS, MSD, EAGLE3 = '#2a78d6', '#eb6834', '#1baf7a'
BENCHMARKS = [('balrog', 'BALROG subset'), ('sokoban', 'Sokoban (VAGEN)'),
              ('crafter', 'Crafter'), ('osworld', 'OSWorld-Verified replay')]
LINES = [('hivis', HIVIS, '--', 'HiViS'), ('return', HIVIS, '-', 'HiViS + ReTurn'),
         ('msd', MSD, '--', 'MSD'), ('msd_return', MSD, '-', 'MSD + ReTurn'),
         ('eagle3_mnn', EAGLE3, '--', 'EAGLE-3'), ('eagle3_mnn_return', EAGLE3, '-', 'EAGLE-3 + ReTurn')]


def load_curve(sources):
    """Load turn_curve from trajectory-summary run(s) or raw run_method_screen run(s)."""
    if not sources:
        return {}
    if len(sources) == 1 and (Path(sources[0]) / 'results/trajectory-summary.json').exists():
        return json.loads((Path(sources[0]) / 'results/trajectory-summary.json').read_text())['turn_curve']
    from scripts.method.summarize_trajectory import analyze
    return analyze(sources)['turn_curve']


def plot_data(curve, qwen3_curve=None, samples=8):
    """Speedup per benchmark, line and stratum; x is the stratum midpoint in percent of the trajectory."""
    qwen3_curve = qwen3_curve or {}
    data = {}
    for bench, _ in BENCHMARKS:
        if bench not in curve:
            continue
        strata = sorted(curve[bench], key=int)
        entry = dict(position_percent=[(2 * int(s) + 1) * 50 / samples for s in strata])
        for v, *_ in LINES:
            src = curve[bench] if v in curve[bench][strata[0]] else qwen3_curve.get(bench)
            if src and v in src[strata[0]]:
                entry[v] = [src[s][v]['decode_speedup'] for s in strata]
        data[bench] = entry
    return data


def render(data, stem):
    apply_style()
    benches = [(b, n) for b, n in BENCHMARKS if b in data]
    fig, axes = plt.subplots(1, len(benches), figsize=(DOUBLE_COLUMN, 1.95), squeeze=False)
    axes = axes[0]
    active = [(v, c, ls, lbl) for v, c, ls, lbl in LINES if any(v in data[b] for b, _ in benches)]
    top = max(max(data[b][v]) for b, _ in benches for v, *_ in active if v in data[b])
    for ax, (bench, _) in zip(axes, benches):
        xs = data[bench]['position_percent']
        ax.axhline(1, color=MUTED, lw=.8, ls=':', zorder=1)
        for v, color, ls, label in active:
            if v not in data[bench]:
                continue
            ax.plot(xs, data[bench][v], color=color, ls=ls, lw=1.2, marker='o', ms=3,
                    mfc=color if ls == '-' else 'white', mec=color, mew=.8, label=label, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(0.4, top * 1.08)
        ax.set_xlabel('Progress (%)')
        ax.set_ylabel('Decode speedup (×)')
        ax.grid(axis='y', color=RULE, lw=.5, zorder=0)
    fig.align_xlabels(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = 3 if len(handles) > 4 else len(handles)
    fig.legend(handles, labels, loc='outside upper center', ncol=ncol, frameon=False)
    panel_titles_below(fig, axes, [f'({chr(97 + i)}) {n}' for i, (_, n) in enumerate(benches)])
    check_text_style(fig)
    check_no_text_overlap(fig)
    check_axis_titles(fig)
    save_figure(fig, stem)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--source', action='append', type=Path, required=True)
    parser.add_argument('--qwen3-source', action='append', type=Path, default=[])
    args = parser.parse_args()
    data = plot_data(load_curve(args.source), load_curve(args.qwen3_source))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'plot-data.json').write_text(json.dumps(data, indent=1) + '\n')
    render(data, args.out / 'fig7-turn-curve')
