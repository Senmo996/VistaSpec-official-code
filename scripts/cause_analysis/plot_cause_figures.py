"""Paper figures for section 2.3 from archived cause-analysis results (no model calls).

python -B scripts/cause_analysis/plot_cause_figures.py OUT_DIR ANALYSIS_RUN DRAFT_WINDOW_RUN [SOKOBAN_DRAFT_WINDOW_RUN [SOKOBAN_PAST_IMAGES_RUN]]
Writes fig3-token-sources.{pdf,png} and fig4-history-and-window.{pdf,png} plus plot-data.json.
Style follows docs/writing/figure-guidelines.md via scripts/common/figures.py: one font and size, figures drawn
at printed width (figure 3: one column, figure 4: full text width), panel titles below panels, tight crop.
Figure 3 is one panel with two y axes: token share as bars (left), draft-predicted rate as diamonds (right).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.figures import (DOUBLE_COLUMN, SINGLE_COLUMN, apply_style, check_axis_titles, check_no_text_overlap,
                                    check_text_style, panel_titles_below, save_figure)

MUTED, RULE = '#6B7788', '#DCE3EB'
WITH_IMAGE, TEXT_ONLY = '#2a78d6', '#1baf7a'
REFERENCE, LATE, WINDOW, WINDOW_NARROW = '#B9C0C8', '#6B7280', '#eb6834', '#F2A27F'
NO_PAST_IMAGES, NO_PAST_IMAGES_WINDOW = '#6250d6', '#9085e9'
SHARE_ALPHA = .45  # lighter bars set the share apart from the full-color predicted-rate diamonds


def bar_labels(ax, bars, texts):
    for b, text in zip(bars, texts):
        ax.annotate(text, (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 1.5),
                    textcoords='offset points', ha='center', va='bottom', linespacing=1.0)


def figure3(tokens, out):
    """One panel: bars give the share of output tokens by source (left axis); diamonds give the share of
    each kind of token the draft predicts (right axis). Left axis 0-100%, right axis 50-100% (user request);
    the left-axis grid lines also mark the right-axis ticks."""
    sources = [('prompt', 'Copied from\nprompt'), ('self', 'Copied from\nown output'), ('novel', 'Novel')]
    m = tokens['eagle3/with_image'], tokens['eagle3/text_only']
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN, 1.9))
    rate_ax = ax.twinx()
    width, marker = .38, dict(ls='none', marker='D', ms=4.2, mec='white', mew=.6)
    handles = []
    for k, (cond, color, label) in enumerate(((m[0], WITH_IMAGE, 'with image'), (m[1], TEXT_ONLY, 'text only'))):
        xs = [i + (k - .5) * (width + .02) for i in range(3)]
        share = [100 * cond[s]['share'] for s, _ in sources]
        rate = [100 * cond[s]['drafted_rate'] for s, _ in sources]
        bars = ax.bar(xs, share, width, color=color, alpha=SHARE_ALPHA, zorder=3, label=f'Share, {label}')
        bar_labels(ax, bars, [f'{v:.1f}' for v in share])
        line, = rate_ax.plot(xs, rate, color=color, zorder=4, label=f'Predicted, {label}', **marker)
        for x, r in zip(xs, rate):
            rate_ax.annotate(f'{r:.1f}', (x, r), xytext=(0, 4), textcoords='offset points', ha='center', va='bottom')
        handles.append((bars, line))
    ax.set_xticks(range(3), [l for _, l in sources], linespacing=1.0)
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    rate_ax.set_ylim(50, 100)
    rate_ax.set_yticks(range(50, 101, 10))
    ax.set_ylabel('Share of tokens (%)')
    rate_ax.set_ylabel('Predicted by draft (%)')
    rate_ax.spines['right'].set_visible(True)
    ax.grid(axis='y', color=RULE, lw=.5, zorder=0)
    ax.legend(handles=[h[0] for h in handles] + [h[1] for h in handles], loc='lower center', bbox_to_anchor=(.5, 1), ncol=2)
    check_text_style(fig)
    check_no_text_overlap(fig)
    check_axis_titles(fig)
    save_figure(fig, out / 'fig3-token-sources')
    plt.close(fig)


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
    widths = [1.12] + [2.12 if (n == 'Sokoban' and past is not None) else 1.05 for n, _ in panels]
    fig, axes = plt.subplots(1, 1 + len(panels), figsize=(DOUBLE_COLUMN, 2.0), gridspec_kw=dict(width_ratios=widths))
    ax = axes[0]
    bins = ['0-7', '8-15', '16-31', '32-47', '48-63']
    for cond, color, label, marker in (('full_history', WITH_IMAGE, 'Full history', 'o'),
                                       ('no_history', MUTED, 'Current obs. only', 's')):
        ys = [history[f'{cond}/{b}']['accepted_length'] for b in bins]
        ax.plot(range(5), ys, color=color, lw=1.4, marker=marker, ms=3.5, mec='white', mew=.6, label=label, zorder=3)
    ax.set_xticks(range(5), bins)
    ax.set_xlabel('Interaction turn')
    ax.set_ylabel('Accepted length (tokens)')
    ax.set_ylim(2.5, 5.4)
    ax.grid(axis='y', color=RULE, lw=.5, zorder=0)
    ax.legend(loc='lower left', bbox_to_anchor=(0, .2))
    titles = ['(a) HiViS on BALROG']
    for ax, (name, metrics) in zip(axes[1:], panels):
        labels = ['Early', 'Late', '4k', '2k']
        keys = ['early/hivis', 'late/hivis', 'late/hivis_window4096', 'late/hivis_window2048']
        colors = [REFERENCE, LATE, WINDOW, WINDOW_NARROW]
        if 'late/no_past_images' in metrics:
            labels += ['No past\nimages', 'No past\nimg. 2k']
            keys += ['late/no_past_images', 'late/no_past_images_window2048']
            colors += [NO_PAST_IMAGES, NO_PAST_IMAGES_WINDOW]
        values = [metrics[k]['accepted_length'] for k in keys]
        bars = ax.bar(range(len(keys)), values, .66, color=colors, zorder=3)
        bar_labels(ax, bars, [f"{metrics[k]['accepted_length']:.2f}\n{metrics[k]['decode_speedup']:.2f}×" for k in keys])
        ax.set_xticks(range(len(keys)), labels, linespacing=1.0)
        ax.set_xlabel('Context setting')
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-.55, len(keys) - .45)
        ax.set_ylim(0, max(values) * 1.38)
        ax.grid(axis='y', color=RULE, lw=.5, zorder=0)
        ax.set_ylabel('Accepted length (tokens)')
        titles.append(f'({chr(97 + len(titles))}) Draft-only window, {name}')
    fig.align_xlabels(axes)
    save(fig, axes, titles, out / 'fig4-history-and-window')


def save(fig, axes, titles, stem):
    panel_titles_below(fig, axes, titles)
    check_text_style(fig)
    check_no_text_overlap(fig)
    check_axis_titles(fig)
    save_figure(fig, stem)
    plt.close(fig)


def main(out, analysis_run, draft_window_run, sokoban_run=None, past_images_run=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = Path(analysis_run) / 'results'
    tokens = json.loads((results / 'token_sources.json').read_text())
    history = json.loads((results / 'history_ablation.json').read_text())
    balrog, sokoban, past = window_metrics(draft_window_run), window_metrics(sokoban_run), window_metrics(past_images_run)
    render(tokens, history, balrog, sokoban, past, out)
    (out / 'plot-data.json').write_text(json.dumps(dict(token_sources=tokens, history_ablation=history,
                                                        draft_window_balrog=balrog, draft_window_sokoban=sokoban, sokoban_past_images=past), indent=1))


def render(tokens, history, balrog, sokoban, past, out):
    """Draw figures 3 and 4 into OUT; also used by scripts/paper/plot_paper_figures.py."""
    apply_style()
    figure3(tokens, Path(out))
    figure4(history, balrog, sokoban, past, Path(out))


if __name__ == '__main__':
    main(*sys.argv[1:])
