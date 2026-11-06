"""Paper figures for section 2.3 from archived cause-analysis results (no model calls).

python -B scripts/cause_analysis/plot_cause_figures.py OUT_DIR ANALYSIS_RUN DRAFT_WINDOW_RUN [SOKOBAN_DRAFT_WINDOW_RUN [SOKOBAN_PAST_IMAGES_RUN]]
Writes fig3-token-sources.{pdf,svg,png} and fig4-history-and-window.{pdf,svg,png} plus plot-data.json.
Colors: with image #2a78d6 and text only #1baf7a pass the categorical palette validator (light surface);
the text-only aqua is below 3:1 contrast, so every bar carries a direct value label. Neutral grays mark
reference conditions; orange marks the draft-window intervention.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, MUTED, RULE = '#26364A', '#6B7788', '#DCE3EB'
WITH_IMAGE, TEXT_ONLY = '#2a78d6', '#1baf7a'
REFERENCE, LATE, WINDOW, WINDOW_NARROW = '#B9C0C8', '#6B7280', '#eb6834', '#F2A27F'
NO_PAST_IMAGES, NO_PAST_IMAGES_WINDOW = '#6250d6', '#9085e9'


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': '#ABB6C4', 'axes.linewidth': .8,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': MUTED, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                    textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK)


def figure3(tokens, out):
    sources = [('prompt', 'Copied from\nprompt'), ('self', 'Copied from\nown output'), ('novel', 'Novel')]
    m = tokens['eagle3/with_image'], tokens['eagle3/text_only']
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), constrained_layout=True)
    width = .36
    for ax, key, title, ylim in ((axes[0], 'share', '(a) Share of output tokens', 60),
                                 (axes[1], 'drafted_rate', '(b) Tokens predicted by the draft', 100)):
        for k, (cond, color, label) in enumerate(((m[0], WITH_IMAGE, 'With image'), (m[1], TEXT_ONLY, 'Text only'))):
            xs = [i + (k - .5) * (width + .03) for i in range(3)]
            bars = ax.bar(xs, [100 * cond[s][key] for s, _ in sources], width, color=color, label=label, zorder=3)
            bar_labels(ax, bars, lambda v: f'{v:.1f}')
        ax.set_xticks(range(3), [l for _, l in sources])
        ax.set_ylim(0, ylim)
        ax.set_ylabel('%')
        ax.grid(axis='y', color=RULE, lw=.6, zorder=0)
        ax.set_title(title, fontsize=9, color=INK, loc='left')
        ax.tick_params(axis='x', length=0)
    axes[0].legend(loc='upper left', fontsize=7.5)
    save(fig, out / 'fig3-token-sources')


def window_metrics(run_dir):
    if run_dir is None:
        return None
    comparison = Path(run_dir) / 'results/comparison.json'
    return json.loads(comparison.read_text())['metrics'] if comparison.exists() else None


def figure4(history, balrog, sokoban, past, out):
    panels = [p for p in (('BALROG', balrog), ('Sokoban', sokoban)) if p[1] is not None]
    if sokoban is not None and past is not None:
        sokoban = dict(sokoban, **{'late/no_past_images': past['all/past_images_removed/hivis'],
                                   'late/no_past_images_window2048': past['all/past_images_removed/hivis_window2048']})
        panels = [(n, sokoban if n == 'Sokoban' else m) for n, m in panels]
    widths = [1.25] + [1.45 if (n == 'Sokoban' and past is not None) else 1 for n, _ in panels]
    fig, axes = plt.subplots(1, 1 + len(panels), figsize=(3.0 + 2.5 * sum(widths[1:]), 2.45), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=widths))
    ax = axes[0]
    bins = ['0-7', '8-15', '16-31', '32-47', '48-63']
    for cond, color, label, marker in (('full_history', WITH_IMAGE, 'Full history', 'o'),
                                       ('no_history', MUTED, 'Current observation only', 's')):
        ys = [history[f'{cond}/{b}']['accepted_length'] for b in bins]
        ax.plot(range(5), ys, color=color, lw=2, marker=marker, ms=5, mec='white', mew=1, label=label, zorder=3)
    ax.set_xticks(range(5), bins)
    ax.set_xlabel('Interaction turn')
    ax.set_ylabel('Accepted draft length (tokens)')
    ax.set_ylim(2.5, 5.4)
    ax.grid(axis='y', color=RULE, lw=.6, zorder=0)
    ax.legend(loc='upper right', fontsize=7)
    ax.set_title('(a) HiViS on BALROG', fontsize=9, color=INK, loc='left')
    for ax, (name, metrics) in zip(axes[1:], panels):
        labels = ['Early', 'Late', '4k\nwindow', '2k\nwindow']
        keys = ['early/hivis', 'late/hivis', 'late/hivis_window4096', 'late/hivis_window2048']
        colors = [REFERENCE, LATE, WINDOW, WINDOW_NARROW]
        if 'late/no_past_images' in metrics:
            labels += ['No past\nimages', 'No past\nimg. + 2k']
            keys += ['late/no_past_images', 'late/no_past_images_window2048']
            colors += [NO_PAST_IMAGES, NO_PAST_IMAGES_WINDOW]
        values = [metrics[k]['accepted_length'] for k in keys]
        bars = ax.bar(range(len(keys)), values, .62, color=colors, zorder=3)
        for b, k in zip(bars, keys):
            ax.annotate(f"{metrics[k]['accepted_length']:.2f}\n{metrics[k]['decode_speedup']:.2f}×",
                        (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2), textcoords='offset points',
                        ha='center', va='bottom', fontsize=6.8, color=INK, linespacing=1.05)
        ax.set_xticks(range(len(keys)), labels)
        ax.tick_params(axis='x', length=0, labelsize=7)
        ax.set_ylim(0, max(values) * 1.32)
        ax.grid(axis='y', color=RULE, lw=.6, zorder=0)
        ax.set_title(f'({chr(97 + panels.index((name, metrics)) + 1)}) Draft-only window, {name}', fontsize=9, color=INK, loc='left')
    axes[1].set_ylabel('Accepted draft length (tokens)')
    save(fig, out / 'fig4-history-and-window')


def save(fig, stem):
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=.02)
    plt.close(fig)


def main(out, analysis_run, draft_window_run, sokoban_run=None, past_images_run=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    results = Path(analysis_run) / 'results'
    tokens = json.loads((results / 'token_sources.json').read_text())
    history = json.loads((results / 'history_ablation.json').read_text())
    balrog, sokoban, past = window_metrics(draft_window_run), window_metrics(sokoban_run), window_metrics(past_images_run)
    figure3(tokens, out)
    figure4(history, balrog, sokoban, past, out)
    (out / 'plot-data.json').write_text(json.dumps(dict(token_sources=tokens, history_ablation=history,
                                                        draft_window_balrog=balrog, draft_window_sokoban=sokoban, sokoban_past_images=past), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
