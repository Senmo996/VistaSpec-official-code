"""Paper figures for the root-cause chains of section 2.3 (no model calls).

python -B scripts/cause_analysis/plot_root_cause_figures.py OUT_DIR LINKS_RUN PROBES_RUN
  LINKS_RUN   analyze_method_links.py run (turn-sources.json, attention-shift.json)
  PROBES_RUN  run_root_cause_probes.py run (results/root-cause.json)
Writes fig5-c1-root-cause.{pdf,png}, fig6-c3-root-cause.{pdf,png} and plot-data.json.

Figure 5 (C1, history dilution), four panels at full text width:
  (a) share of reply 8-grams found in the system prompt plus the K most recent turns, relative to the whole history;
  (b) drafter attention mass on the two recent turns plus the current turn, by turn (E1);
  (c) drafter miss rate at clean-copy positions by turn (E1);
  (d) drafter top-1 as older turns are added back, adjacent or random (E2).
Figure 6 (C3, feature shift), three panels at full text width:
  (a) feature shift at reply rows by number of past images (all four benchmarks);
  (b) drafter top-1 when only the target features are swapped (E3);
  (c) prediction flip rate by quintile of shift relative to the drafter's logit margin (E5).
Style follows docs/writing/figure-guidelines.md through scripts/common/figures.py. Benchmark colors come from
the categorical palette already used in figures 3-4; dashed lines mark the second condition of a panel.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.figures import (DOUBLE_COLUMN, apply_style, check_axis_titles, check_no_text_overlap,
                                    check_text_style, panel_titles_below, save_figure)

RULE, MUTED = '#DCE3EB', '#6B7788'
BENCH = {'balrog': ('BALROG', '#2a78d6'), 'sokoban': ('Sokoban', '#6250d6'),
         'crafter': ('Crafter', '#1baf7a'), 'osworld': ('OSWorld', '#eb6834')}
CONDITIONS = [('A', 'Full', None), ('C', 'Gray\nimages', None), ('S1', 'Swap\nreplies', None),
              ('S2', 'Swap\nall text', None), ('B', 'No past\nimages', None)]
LINE = dict(lw=1.3, ms=3.2, mec='white', mew=.5, zorder=3)


def grid(ax):
    ax.grid(axis='y', color=RULE, lw=.5, zorder=0)


def coverage_panel(ax, sources):
    scopes = [('current', '0'), ('recent1', '1'), ('recent2', '2'), ('recent4', '4'), ('all', 'All')]
    for cohort, bench in (('balrog_window', 'balrog'), ('sokoban_window', 'sokoban')):
        share = sources['cohorts'][cohort]['coverage']['8gram']['of_full_history']
        name, color = BENCH[bench]
        ax.plot(range(len(scopes)), [100 * share[s] for s, _ in scopes], color=color, marker='o', label=name, **LINE)
    ax.set_xticks(range(len(scopes)), [l for _, l in scopes])
    ax.set_xlabel('Recent turns')
    ax.set_ylabel('Reply 8-grams found (%)')
    ax.set_ylim(0, 105)
    grid(ax)
    ax.legend(loc='lower right')


def attention_panel(ax, e1):
    for bench, r in e1.items():
        name, color = BENCH[bench]
        ax.plot([x['turn'] for x in r['by_turn']], [100 * (x['mass']['recent2'] + x['mass']['current']) for x in r['by_turn']],
                color=color, marker='o', **LINE)
    ax.set_xlabel('Interaction turn')
    ax.set_ylabel('Mass on recent turns (%)')
    ax.set_ylim(0, 100)
    grid(ax)


def miss_panel(ax, e1):
    top = 0
    for bench, r in e1.items():
        name, color = BENCH[bench]
        pts = [(x['turn'], 100 * x['clean_miss_rate']) for x in r['by_turn'] if x['clean_miss_rate'] is not None]
        ax.plot(*zip(*pts), color=color, marker='o', **LINE)
        top = max(top, max(y for _, y in pts))
    ax.set_xlabel('Interaction turn')
    ax.set_ylabel('Clean-copy misses (%)')
    ax.set_ylim(0, top * 1.15 + 1)
    grid(ax)


def dose_panel(ax, e2):
    ns = ['0', '2', '4', '8', '16', '32', 'all']
    for bench, r in e2.items():
        name, color = BENCH[bench]
        for mode, ls, marker in (('adjacent', '-', 'o'), ('random', '--', 's')):
            pts = [(i, r['cells'][f'{n}/any' if n in ('0', 'all') else f'{n}/{mode}']['top1']) for i, n in enumerate(ns)
                   if (f'{n}/any' if n in ('0', 'all') else f'{n}/{mode}') in r['cells']]
            ax.plot(*zip(*pts), color=color, marker=marker, ls=ls, **LINE)
    ax.set_xticks(range(len(ns)), ['0', '2', '4', '8', '16', '32', 'All'])
    ax.set_xlabel('Older turns added')
    ax.set_ylabel('Drafter top-1 (%)')
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + .3 * (hi - lo))  # headroom so the one-row legend sits above the curves
    grid(ax)
    ax.legend(handles=[Line2D([], [], color=MUTED, marker='o', lw=1.3, ms=3.2, label='Adjacent'),
                       Line2D([], [], color=MUTED, marker='s', lw=1.3, ms=3.2, ls='--', label='Random')],
              loc='upper center', ncol=2, columnspacing=.8, handlelength=1.6)


def figure5(sources, probes, out):
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COLUMN, 1.95))
    coverage_panel(axes[0], sources)
    attention_panel(axes[1], probes['E1'])
    miss_panel(axes[2], probes['E1'])
    dose_panel(axes[3], probes['E2'])
    fig.align_xlabels(axes)
    save(fig, axes, ['(a) Source of reply text', '(b) Recent-turn attention', '(c) Clean-copy misses',
                     '(d) Dose of older history'], out / 'fig5-c1-root-cause')


def shift_panel(ax, shift):
    for bench in ('balrog', 'crafter', 'osworld', 'sokoban'):
        name, color = BENCH[bench]
        pts = shift['benchmarks'][bench]['by_past_images']
        ax.plot([p['past_images'] for p in pts], [100 * p['relative_shift'] for p in pts], color=color, marker='o', label=name, **LINE)
    ax.set_xlabel('Past images in request')
    ax.set_ylabel('Feature shift (% of norm)')
    ax.set_ylim(0, None)
    grid(ax)
    ax.legend(loc='lower right', ncol=2, columnspacing=.8, handlelength=1.4)


def swap_panel(ax, e3):
    benches = [b for b in ('sokoban', 'crafter') if b in e3['benchmarks']]
    width = .8 / len(benches)
    lo = min(e3['benchmarks'][b]['top1'][c] for b in benches for c, _, _ in CONDITIONS)
    for k, bench in enumerate(benches):
        name, color = BENCH[bench]
        xs = [i + (k - (len(benches) - 1) / 2) * width for i in range(len(CONDITIONS))]
        ax.bar(xs, [e3['benchmarks'][bench]['top1'][c] for c, _, _ in CONDITIONS], width * .9, color=color, label=name, zorder=3)
    ax.set_xticks(range(len(CONDITIONS)), [label for _, label, _ in CONDITIONS], linespacing=1.0)
    ax.tick_params(axis='x', length=0)
    ax.set_xlabel('Target features read by the drafter')
    ax.set_ylabel('Drafter top-1 (%)')
    ax.set_ylim(max(0, 5 * int(lo / 5) - 10), 100)
    grid(ax)
    ax.legend(loc='upper left', ncol=2)


def flip_panel(ax, e5):
    for bench, r in e5.items():
        name, color = BENCH[bench]
        ax.plot(range(1, 6), [100 * q['flip_rate'] for q in r['quintiles']], color=color, marker='o', label=name, **LINE)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel('Shift-to-margin quintile')
    ax.set_ylabel('Prediction flip rate (%)')
    ax.set_ylim(0, None)
    grid(ax)
    ax.legend(loc='upper left')


def figure6(shift, probes, out):
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN, 1.95), gridspec_kw=dict(width_ratios=[1, 1.4, 1]))
    shift_panel(axes[0], shift)
    swap_panel(axes[1], probes['E3'])
    flip_panel(axes[2], probes['E5'])
    fig.align_xlabels(axes)
    save(fig, axes, ['(a) Shift grows with history', '(b) Swapping only the features', '(c) When the prediction flips'],
         out / 'fig6-c3-root-cause')


def save(fig, axes, titles, stem):
    panel_titles_below(fig, axes, titles)
    check_text_style(fig)
    check_no_text_overlap(fig)
    check_axis_titles(fig)
    save_figure(fig, stem)
    plt.close(fig)


def load(links_run, probes_run):
    links = Path(links_run) / 'results'
    return (json.loads((links / 'turn-sources.json').read_text()), json.loads((links / 'attention-shift.json').read_text()),
            json.loads((Path(probes_run) / 'results/root-cause.json').read_text()))


def render(sources, shift, probes, out):
    """Draw figures 5 and 6 into OUT; also used by scripts/paper/plot_paper_figures.py."""
    apply_style()
    out = Path(out)
    figure5(sources, probes, out)
    figure6(shift, probes, out)


def plot_data(sources, shift, probes):
    """The values drawn in figures 5 and 6 (paper/data/fig6/plot-data.json is the accepted copy)."""
    return dict(turn_sources={k: v['coverage']['8gram'] for k, v in sources['cohorts'].items()},
                shift_by_past_images={b: v['by_past_images'] for b, v in shift['benchmarks'].items()},
                e1=probes['E1'], e2={b: v['cells'] for b, v in probes['E2'].items()}, e3=probes['E3'], e5=probes['E5'])


def main(out, links_run, probes_run):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sources, shift, probes = load(links_run, probes_run)
    render(sources, shift, probes, out)
    (out / 'plot-data.json').write_text(json.dumps(plot_data(sources, shift, probes), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
