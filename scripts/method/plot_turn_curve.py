"""Per-turn speedup curve of the whole-trajectory main runs (no model calls).

python -B scripts/method/plot_turn_curve.py OUT_DIR --source RUN_DIR [--source RUN_DIR ...]
Writes fig5-turn-curve.{pdf,png} and plot-data.json to OUT_DIR. The data are the per-stratum decode speedups of
summarize_trajectory.analyze: one point per sampled stratum (k-th of 8 equal parts of every trajectory), placed at
the stratum midpoint as a share of the trajectory. One panel per benchmark, drawn at full text width.
Style follows docs/writing/figure-guidelines.md. HiViS blue and MSD orange come from the palette of the cause
figures; dashed open markers are the original drafters, solid filled markers the same drafter with ReTurn.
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
HIVIS, MSD = '#2a78d6', '#eb6834'
BENCHMARKS = [('balrog', 'BALROG'), ('sokoban', 'Sokoban'), ('crafter', 'Crafter'), ('gui-odyssey', 'GUI-Odyssey')]
LINES = [('hivis', HIVIS, '--', 'HiViS'), ('recent2_rectifier', HIVIS, '-', 'HiViS + ReTurn'),
         ('msd', MSD, '--', 'MSD'), ('msd_recent2_rectifier', MSD, '-', 'MSD + ReTurn')]


def plot_data(curve, samples=8):
    """Speedup per benchmark, line and stratum; x is the stratum midpoint in percent of the trajectory."""
    data = {}
    for bench, _ in BENCHMARKS:
        if bench not in curve:
            continue
        strata = sorted(curve[bench], key=int)
        data[bench] = dict(position_percent=[(2 * int(s) + 1) * 50 / samples for s in strata],
                           **{v: [curve[bench][s][v]['decode_speedup'] for s in strata] for v, *_ in LINES})
    return data


def render(data, stem):
    apply_style()
    benches = [(b, n) for b, n in BENCHMARKS if b in data]
    fig, axes = plt.subplots(1, len(benches), figsize=(DOUBLE_COLUMN, 1.75), squeeze=False)
    axes = axes[0]
    top = max(max(data[b][v]) for b, _ in benches for v, *_ in LINES)
    for ax, (bench, name) in zip(axes, benches):
        xs = data[bench]['position_percent']
        ax.axhline(1, color=MUTED, lw=.8, ls=':', zorder=1)
        for v, color, ls, label in LINES:
            ax.plot(xs, data[bench][v], color=color, ls=ls, lw=1.2, marker='o', ms=3,
                    mfc=color if ls == '-' else 'white', mec=color, mew=.8, label=label, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(0.4, top * 1.08)
        ax.set_xlabel('Progress (%)')
        ax.set_ylabel('Decode speedup (×)')
        ax.grid(axis='y', color=RULE, lw=.5, zorder=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=len(LINES), frameon=False)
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
    args = parser.parse_args()
    from scripts.method.summarize_trajectory import analyze
    data = plot_data(analyze(args.source)['turn_curve'])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'plot-data.json').write_text(json.dumps(data, indent=1) + '\n')
    render(data, args.out / 'fig5-turn-curve')
