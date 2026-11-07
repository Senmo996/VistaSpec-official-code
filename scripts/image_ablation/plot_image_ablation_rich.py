#!/usr/bin/env python3
"""Detailed 1x2 paper figure: dual-axis bars/throughput lines and paired distribution."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write
from scripts.image_ablation.ablation_runs import archive, seal

SOURCE = ROOT / 'outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3'
METHODS = ('eagle3', 'dflash')
THROUGHPUT_METHODS = ('ar', *METHODS)
LABELS = {'ar': 'AR', 'eagle3': 'EAGLE-3', 'dflash': 'DFlash'}
COLORS = {'ar': '#748294', 'eagle3': '#356A9A', 'dflash': '#C56846'}
CONDITION_COLORS = {'with_image': '#8EA6BA', 'text_only': '#337D72'}
MARKERS = {'eagle3': 'o', 'dflash': 'D'}
METRICS = (
    ('decode_speedup_ratio', 'Decode speedup', '× AR · decode only'),
    ('accepted_length_ratio', 'Accepted draft length', 'tokens / verification · excludes root'),
    ('decode_throughput_ratio', 'Decode throughput', 'tokens / second'),
)
KEYS = ('decode_seconds', 'output_tokens', 'accepted_committed', 'verification_cycle_count')


def prepare(run_type):
    out, run = archive(run_type, 'image-ablation-marginal-counts', 'profile')
    files = [SOURCE / p for p in ('run.json', 'summary.json', 'completion-verification.json',
                                 'results/comparison.json', 'results/combined-measurements.jsonl')]
    shutil.copyfile(__file__, out / 'plot-source.py')
    run.update(
        purpose='Clean 1x2 paper figure with panel titles below, retaining Task counts labels and scales on both accepted-length marginal histograms.',
        analysis_only=True, source_run=str(SOURCE), source_run_type='formal',
        source_hashes={str(p): digest(p) for p in files},
        code_hashes={str(Path(__file__).resolve()): digest(__file__)},
        code_snapshot='plot-source.py',
        model_and_data_versions='Inherited from the frozen formal source; no inference or model/data changes.',
        cohort='All 100 tasks and 1048 comparable turns. Includes every stopping type; excludes only the three original method-mismatch turns.',
        primary_metrics=['decode_speedup_ratio', 'accepted_length_ratio'],
        secondary_metrics=['decode_throughput_ratio'],
        figure_encoding={'x': 'method', 'bars_left_axis': '100 * method throughput / AR throughput within each input condition',
                         'bar_series': ['with_image', 'text_only'],
                         'lines_right_axis': 'with-image and text-only absolute decode throughput (tokens/s)',
                         'bar_intervals': '95% paired task bootstrap', 'lines': 'aggregate point estimates; categorical guides, not a time trend',
                         'throughput_methods': list(THROUGHPUT_METHODS),
                         'ar': 'Both condition bars are exactly 100 by normalization; their absolute throughputs differ.',
                         'accepted_length': 'Right panel: per-task total accepted draft tokens / total verification cycles, excluding root. X=with-image, Y=text-only; every task included. AR has no draft metric.',
                         'layout': 'Panel titles below axes; retain axes, legends, value labels, equality references and Task counts labels/scales on both marginal histograms. Remove narrative subtitles, footer, summary box and 20%-gain guide.',
                         'both_y_axes_start_at_zero': True},
        statistics={'replicates': 10000, 'seed': 20261030,
                    'resampling': 'Same paired task samples within fixed game strata as source; both primary-metric intervals must reproduce.',
                    'additional_statistic': 'Condition-wise AR-normalized bars use the same bootstrap draws; task medians are unweighted descriptive statistics.'},
        budget={'gpu_count': 0, 'new_model_calls': 0, 'cpu_threads': 2, 'wall_clock_limit': None},
        acceptance=['Source completion and hashes verified.', 'All original points and confidence intervals reproduced.',
                    'All 200 method-task points plotted without cropping; histograms count 100 tasks per method/condition.',
                    'PDF/PNG and data/caption archived.'],
        limitations=['Frozen replay; not a closed-loop task success comparison.',
                    'Image removal changes input length and output distribution.',
                    'Task bootstrap does not cover systematic hardware or timing effects.'])
    seal(out, run, [ROOT / 'envs/qwen-msd/bin/python', '-B', '-u', Path(__file__).resolve(), 'execute', '--run-dir', out])
    print(out, flush=True)


def collect_data():
    import numpy as np
    summary = json.loads((SOURCE / 'summary.json').read_text())
    cert = json.loads((SOURCE / 'completion-verification.json').read_text())
    assert summary['check_passed'] and summary['exit_code'] == 0 and cert['check_passed']
    comparison = json.loads((SOURCE / 'results/comparison.json').read_text())
    stats = comparison['statistics']['all_complete']
    excluded = set(comparison['coverage']['method_mismatch_turns'])
    sums = defaultdict(lambda: defaultdict(float))
    task_turns = defaultdict(set)
    games, cells = {}, set()
    with (SOURCE / 'results/combined-measurements.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r['source_request_id'] in excluded:
                continue
            cell = (r['source_request_id'], r['condition'], r['method'])
            assert cell not in cells
            cells.add(cell)
            s = sums[r['task_id'], r['condition'], r['method']]
            for key in KEYS:
                s[key] += r[key]
            task_turns[r['task_id']].add(r['source_request_id'])
            games[r['task_id']] = r['game']
    tasks = sorted(games)
    assert len(tasks) == 100 and len(cells) == 6288 and len(excluded) == 3
    assert sum(map(len, task_turns.values())) == stats['turns'] == 1048
    strata = defaultdict(list)
    for i, t in enumerate(tasks):
        strata[games[t]].append(i)
    rng = random.Random(20261030)
    samples = np.array([[rng.choice(members) for members in strata.values() for _ in members]
                        for _ in range(10000)], dtype=np.int32)
    totals, sampled = {}, {}
    for c in ('with_image', 'text_only'):
        for m in ('ar', *METHODS):
            for key in KEYS:
                v = np.array([sums[t, c, m][key] for t in tasks])
                totals[c, m, key] = float(v.sum())
                sampled[c, m, key] = v[samples].sum(axis=1)

    def value(pool, c, m, metric):
        if metric == 'decode_speedup_ratio':
            return pool[c, 'ar', 'decode_seconds'] / pool[c, m, 'decode_seconds']
        if metric == 'accepted_length_ratio':
            return pool[c, m, 'accepted_committed'] / pool[c, m, 'verification_cycle_count']
        return pool[c, m, 'output_tokens'] / pool[c, m, 'decode_seconds']

    effects, points, descriptions = [], [], {}
    for m in METHODS:
        for key, label, units in METRICS:
            image = value(totals, 'with_image', m, key)
            text = value(totals, 'text_only', m, key)
            draw = value(sampled, 'text_only', m, key) / value(sampled, 'with_image', m, key)
            ordered = np.sort(draw)
            lo, hi = float(ordered[250]), float(ordered[9749])
            ratio = text / image
            if key != 'decode_throughput_ratio':
                old = stats['bootstrap']['methods'][m][key]
                np.testing.assert_allclose([ratio, lo, hi], [old['point'], *old['ci95']], rtol=1e-11)
            effects.append(dict(method=m, metric=key, label=label, units=units,
                                with_image=image, text_only=text, ratio=ratio, ci95=[lo, hi],
                                gain_percent=100 * (ratio - 1), ci95_percent=[100 * (lo - 1), 100 * (hi - 1)]))
        group = []
        for t in tasks:
            image_count = sums[t, 'with_image', m]['accepted_committed']
            image_cycles = sums[t, 'with_image', m]['verification_cycle_count']
            text_count = sums[t, 'text_only', m]['accepted_committed']
            text_cycles = sums[t, 'text_only', m]['verification_cycle_count']
            assert image_cycles > 0 and text_cycles > 0
            image = image_count / image_cycles
            text = text_count / text_cycles
            p = dict(task_id=t, game=games[t], turns=len(task_turns[t]), method=m,
                     metric='mean_accepted_draft_length', with_image=image, text_only=text,
                     gain_percent=100 * (text / image - 1),
                     with_image_accepted_tokens=image_count, with_image_verification_cycles=image_cycles,
                     text_only_accepted_tokens=text_count, text_only_verification_cycles=text_cycles)
            points.append(p)
            group.append(p)
        for c in ('with_image', 'text_only'):
            weighted = sum(p[c+'_accepted_tokens'] for p in group) / sum(p[c+'_verification_cycles'] for p in group)
            np.testing.assert_allclose(weighted, stats['metrics'][c][m]['mean_accepted_length'], rtol=1e-11)
        descriptions[m] = dict(tasks_text_higher=sum(p['text_only'] > p['with_image'] for p in group),
                               median_gain_percent=float(np.median([p['gain_percent'] for p in group])))
    key = 'decode_throughput_ratio'
    image = value(totals, 'with_image', 'ar', key)
    text = value(totals, 'text_only', 'ar', key)
    ordered = np.sort(value(sampled, 'text_only', 'ar', key) / value(sampled, 'with_image', 'ar', key))
    lo, hi = float(ordered[250]), float(ordered[9749])
    ratio = text / image
    for c, measured in [('with_image', image), ('text_only', text)]:
        original = stats['metrics'][c]['ar']
        np.testing.assert_allclose(measured, original['output_tokens'] / original['timing_seconds']['decode_seconds'], rtol=1e-11)
    effects.append(dict(method='ar', metric=key, label='Decode throughput', units='tokens / second',
                        with_image=image, text_only=text, ratio=ratio, ci95=[lo, hi],
                        gain_percent=100 * (ratio - 1), ci95_percent=[100 * (lo - 1), 100 * (hi - 1)]))
    condition_bars = []
    for m in THROUGHPUT_METHODS:
        for c in ('with_image', 'text_only'):
            throughput = value(totals, c, m, 'decode_throughput_ratio')
            reference = value(totals, c, 'ar', 'decode_throughput_ratio')
            index = 100 * throughput / reference
            draw = 100 * value(sampled, c, m, 'decode_throughput_ratio') / value(sampled, c, 'ar', 'decode_throughput_ratio')
            ordered = np.sort(draw)
            low, high = float(ordered[250]), float(ordered[9749])
            np.testing.assert_allclose(index, 100 * value(totals, c, m, 'decode_speedup_ratio'), rtol=1e-11)
            np.testing.assert_allclose(index, 100 * stats['metrics'][c][m]['decode_speedup_vs_ar'], rtol=1e-11)
            if m == 'ar':
                np.testing.assert_allclose([index, low, high], [100, 100, 100], rtol=1e-12)
            condition_bars.append(dict(method=m, condition=c, ar100_index=index,
                                       ci95=[low, high], throughput=throughput, ar_throughput=reference))
    accepted_lengths = []
    for m in METHODS:
        for c in ('with_image', 'text_only'):
            length = value(totals, c, m, 'accepted_length_ratio')
            ordered = np.sort(value(sampled, c, m, 'accepted_length_ratio'))
            np.testing.assert_allclose(length, stats['metrics'][c][m]['mean_accepted_length'], rtol=1e-11)
            accepted_lengths.append(dict(method=m, condition=c, mean_length=length,
                                         ci95=[float(ordered[250]), float(ordered[9749])],
                                         unit='accepted draft tokens per verification; root excluded'))
    point_values = [p[c] for p in points for c in ('with_image', 'text_only')]
    plot_lo = max(0., np.floor((min(point_values)-.1)*2)/2)
    plot_hi = np.ceil((max(point_values)+.1)*2)/2
    bin_width = .25 if plot_hi-plot_lo <= 3.5 else .5
    bins = np.arange(plot_lo, plot_hi+bin_width/2, bin_width)
    hist = {}
    for m in METHODS:
        hist[m] = {}
        for c in ('with_image', 'text_only'):
            v = [p[c] for p in points if p['method'] == m]
            counts, _ = np.histogram(v, bins=bins)
            assert sum(counts) == 100
            hist[m][c] = counts.tolist()
    return dict(tasks=100, turns=1048, responses=6288, cohort='all_complete', excluded_turns=sorted(excluded),
                effects=effects, condition_bars=condition_bars, accepted_lengths=accepted_lengths,
                points=points, point_metric='mean_accepted_draft_length', task_summary=descriptions,
                scatter_limits=[float(plot_lo), float(plot_hi)],
                ar_baseline={'decode_speedup_vs_ar': 1.0, 'accepted_draft_length': None,
                             'with_image_throughput': image, 'text_only_throughput': text},
                bootstrap={'replicates': 10000, 'seed': 20261030, 'strata': {g: len(v) for g, v in strata.items()},
                           'original_intervals_reproduced': True},
                histograms={'bin_edges': bins.tolist(), 'counts': hist},
                stop_counts={c: stats['metrics'][c]['ar']['stop_counts'] for c in ('with_image', 'text_only')})


def render(data, stem, layout='wide'):
    """Draw figure 1 in the shared style; write <stem>.pdf/.png and return the paths.

    layout='wide' puts the two panels side by side at full text width (the archived 1x2 version);
    layout='stacked' puts (a) above (b) at single-column width for the paper.
    """
    if layout not in ('wide', 'stacked'):
        raise ValueError(f'unknown layout: {layout}')
    stacked = layout == 'stacked'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.ticker import MultipleLocator
    import matplotlib.patheffects as path_effects
    import numpy as np
    from scripts.common.figures import (DOUBLE_COLUMN, SINGLE_COLUMN, INK, apply_style, check_axis_titles, check_no_text_overlap, check_text_style,
                                        panel_titles_below, save_figure)
    muted, rule = '#6B7788', '#DCE3EB'
    apply_style()
    if stacked:
        fig = plt.figure(figsize=(SINGLE_COLUMN, 4.75))
        grid = fig.add_gridspec(2, 1, height_ratios=[1, 1.12])
    else:
        fig = plt.figure(figsize=(DOUBLE_COLUMN, 2.45))
        grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
    bars = fig.add_subplot(grid[0])
    lines = bars.twinx()
    positions = np.array([0., 1.3, 2.6])
    bars.set_xlim(-.6, 3.2)
    bars.set_ylim(0, 350)
    # In the narrow stacked panel a taller throughput axis keeps the lines clear of the bar labels.
    throughput_top = 40 if stacked else 35
    lines.set_ylim(0, throughput_top)
    bars.axvspan(-.6, .6, color='#F4F6F8', zorder=0)
    bars.axhline(100, color='#8F9BA9', lw=.8, ls=(0, (4, 3)), zorder=2)
    for i, m in enumerate(THROUGHPUT_METHODS):
        for condition, offset in [('with_image', -.20), ('text_only', .20)]:
            color = CONDITION_COLORS[condition]
            r = next(r for r in data['condition_bars'] if r['method'] == m and r['condition'] == condition)
            index = r['ar100_index']
            low, high = r['ci95']
            x = positions[i] + offset
            bars.bar(x, index, width=.36, color=color, alpha=.9, edgecolor='white', linewidth=.5, zorder=3)
            if m != 'ar':
                bars.errorbar(x, index, yerr=[[index-low], [high-index]], fmt='none',
                              ecolor=INK, elinewidth=.8, capsize=2, capthick=.8, zorder=4)
            if m == 'ar' and stacked:
                continue  # the dashed AR = 100 line labels these bars; two labels do not fit side by side
            label = '100' if m == 'ar' else f'{index:.1f}'
            nudge = 0 if m == 'ar' else (-3 if condition == 'with_image' else 3)
            bars.annotate(label, (x, 78 if m == 'ar' else high + 4), xytext=(nudge, 0), textcoords='offset points',
                          ha='center', va='bottom', color=INK if m == 'ar' else color, zorder=5)
    line_styles = [('with_image', '#5B758A', 'o', (0, (4, 3)), 'white'),
                   ('text_only', '#1D514B', 'D', '-', '#1D514B')]
    for condition, color, marker, ls, face in line_styles:
        vals = [next(r for r in data['effects'] if r['method'] == m and r['metric'] == 'decode_throughput_ratio')[condition]
                for m in THROUGHPUT_METHODS]
        line, = lines.plot(positions, vals, color=color, ls=ls, marker=marker, ms=4,
                           markerfacecolor=face, markeredgewidth=1, lw=1.2, zorder=6)
        line.set_path_effects([path_effects.Stroke(linewidth=2.4, foreground='white'), path_effects.Normal()])
        for i, value in enumerate(vals):
            offset = {'with_image': [(0, -9), (0, -9), (8, -9)],
                      'text_only': [(0, 9), (-16, 0) if stacked else (-3, -9), (6, -9)]}[condition][i]
            lines.annotate(f'{value:.2f}', (positions[i], value), xytext=offset,
                           textcoords='offset points', ha='center', va='center', color=color,
                           bbox=dict(facecolor='white', edgecolor='none', alpha=.88, pad=.8), zorder=7)
    bars.set_xticks(positions, [LABELS[m] for m in THROUGHPUT_METHODS])
    bars.set_xlabel('Decoding method')
    bars.tick_params(axis='x', length=0)
    bars.set_yticks(np.arange(0, 351, 50))
    bars.set_ylabel('Decode speedup (AR = 100)')
    lines.set_yticks(np.arange(0, throughput_top + 1, 5))
    lines.set_ylabel('Throughput (tokens/s)')
    bars.set_axisbelow(True)
    bars.grid(axis='y', color=rule, lw=.5, alpha=.85)
    lines.spines[['top', 'left', 'bottom']].set_visible(False)
    lines.spines['right'].set_visible(True)
    handles = [(Patch(facecolor=CONDITION_COLORS['with_image']),
                Line2D([], [], color='#5B758A', marker='o', ms=4, mfc='white', ls=(0, (4, 3)))),
               (Patch(facecolor=CONDITION_COLORS['text_only']),
                Line2D([], [], color='#1D514B', marker='D', ms=4, mfc='#1D514B'))]
    bars.legend(handles=handles, labels=['With image', 'Text only'], handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)},
                loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, handlelength=2.6, borderaxespad=.2)

    # Empirical marginals share the joint plot's bins and bounds. The wide layout keeps equal data-unit scaling;
    # the stacked layout stretches (b) so its frame spans the same width as (a); the diagonal is still y = x.
    ax = fig.add_subplot(grid[1])
    top = ax.inset_axes([0, 1.03, 1, .13], sharex=ax)
    right = ax.inset_axes([1.03, 0, .13, 1], sharey=ax)
    lo, hi = data['scatter_limits']
    ax.fill_between([lo, hi], [lo, hi], [hi, hi], color='#F3F7FA', zorder=0)
    ax.plot([lo, hi], [lo, hi], color='#7D8998', lw=.8, ls=(0, (4, 3)), zorder=1)
    bins = data['histograms']['bin_edges']
    for m in METHODS:
        group = [p for p in data['points'] if p['method'] == m]
        ax.scatter([p['with_image'] for p in group], [p['text_only'] for p in group], s=9, marker=MARKERS[m],
                   c=COLORS[m], alpha=.69, edgecolors='white', linewidth=.3, label=LABELS[m], zorder=3)
        counts = data['histograms']['counts'][m]
        for axis, key, orientation in [(top, 'with_image', 'vertical'), (right, 'text_only', 'horizontal')]:
            axis.stairs(counts[key], bins, fill=True, color=COLORS[m], alpha=.13, orientation=orientation)
            axis.stairs(counts[key], bins, color=COLORS[m], lw=.7, orientation=orientation)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if not stacked:
        ax.set_aspect('equal', adjustable='box')
    tick_step = .5 if hi-lo <= 3.5 else 1
    ax.xaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.set_xlabel('With image (tokens)')
    ax.set_ylabel('Text only (tokens)')
    ax.grid(color=rule, lw=.45, alpha=.65)
    ax.legend(loc='upper left', handletextpad=.2, borderaxespad=.2)
    for marg in (top, right):
        marg.spines[:].set_visible(False)
        marg.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    max_count = max(max(v) for counts in data['histograms']['counts'].values() for v in counts.values())
    top.set_ylim(0, max_count*1.06)
    right.set_xlim(0, max_count*1.06)
    count_ticks = [0, max(10, int(max_count//10*10))]
    top.set_yticks(count_ticks)
    top.tick_params(axis='y', left=True, labelleft=True, length=1.5)
    top.text(.98, .9, 'Task counts', ha='right', va='top', transform=top.transAxes, color=muted)
    right.set_xticks(count_ticks)
    right.tick_params(axis='x', bottom=True, labelbottom=True, length=1.5)
    right.text(1.08, .5, 'Task counts', ha='left', va='center', rotation=270, transform=right.transAxes, color=muted)
    if stacked:
        fig.align_ylabels([bars, ax])
    else:
        fig.align_xlabels([bars, ax])
    panel_titles_below(fig, [bars, ax], ['(a) Aggregate performance', '(b) Accepted draft length'])
    check_text_style(fig)
    check_no_text_overlap(fig)
    check_axis_titles(fig)
    paths = [str(p) for p in save_figure(fig, stem)]
    plt.close(fig)
    return paths


def execute(out):
    run = json.loads((out / 'run.json').read_text())
    code, error, result = 1, None, {}
    try:
        for p, expected in {**run['source_hashes'], **run['code_hashes']}.items():
            assert digest(p) == expected, p
        data = collect_data()
        res = directory(out / 'results', '# Figure data\n\n[plot-data.json](plot-data.json) records all plotted values and histogram bins; [condition-bars.csv](condition-bars.csv) records the six AR=100 bars and intervals; [accepted-lengths.csv](accepted-lengths.csv) records the four draft-length estimates and intervals; [aggregate-metrics.csv](aggregate-metrics.csv) and [task-points.csv](task-points.csv) provide flat exports; [caption.txt](caption.txt) describes the definitions and limits. No subdirectories.\n')
        figdir = directory(out / 'figures', '# Detailed 1×2 figure\n\n[PNG](pilot1-image-ablation-1x2-rich.png) is the preview; [PDF](pilot1-image-ablation-1x2-rich.pdf) is the vector export. All use identical data, layout and labels. No subdirectories.\n')
        write(res / 'plot-data.json', data, exclusive=True)
        for name, rows in [('aggregate-metrics', data['effects']), ('condition-bars', data['condition_bars']),
                           ('accepted-lengths', data['accepted_lengths']), ('task-points', data['points'])]:
            with (res / (name + '.csv')).open('x') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        (res / 'caption.txt').write_text(
            'Speculative decoding in frozen BALROG histories, with and without images. '
            '(a) Each method has two bars: with-image and text-only decode throughput normalized to '
            '100 × method throughput / AR throughput within the SAME input condition. Thus AR is 100 '
            'in both conditions by definition, and 200 means twice the corresponding AR throughput, '
            'not a 200% improvement. Equal output token counts across methods make this index exactly '
            '100 times decode speedup. Whiskers are condition-wise 95% paired task-bootstrap intervals; '
            'AR has no interval because its normalized ratio is fixed. The dashed horizontal line is '
            'AR=100. Dashed/open-circle and solid/filled-diamond lines show with-image and text-only '
            'absolute throughput on the right tokens/s axis. Both axes start at zero and have distinct '
            'units. AR does not generate drafts and therefore has no accepted-length observation in '
            'panel (b); its draft length is neither zero nor normalized to 100. Lines connect method categories '
            'as visual guides, not as a continuous or temporal trend, and show aggregate point estimates. '
            'Model speedup is omitted. Accepted draft length excludes '
            'the root token. Speedup uses the corresponding AR baseline; throughput is total output tokens '
            'divided by total decode time. Intervals use 10,000 paired task bootstrap resamples within '
            'fixed game strata (seed 20261030); original intervals reproduce the audited source. '
            '(b) Per-task mean accepted draft length: total accepted draft tokens divided by total '
            'verification cycles within each task and condition, excluding the root token. All 100 '
            'tasks per SD method are shown, with empirical marginal histograms (equal bins, no smoothing). '
            'Both marginal count axes are labeled Task counts and use the same count scale. '
            'The diagonal indicates equal mean accepted length. Task-level shares above the diagonal '
            'and median relative accepted-length gains remain in the accompanying data, rather than '
            'an in-figure callout. The median is unweighted across tasks and differs from the ratio '
            'of aggregate mean lengths. Panel titles are below the axes; explanatory subtitles, '
            'footer and auxiliary 20%-gain guide have been removed. No outliers are removed. All 1048 '
            'comparable turns, including repetition '
            'stops and length limits, are retained; three method-mismatch turns are excluded symmetrically. '
            'Removing images changes input length and output distribution. This frozen replay does not '
            'measure text-only closed-loop task success. Task bootstrap does not capture systematic '
            'hardware/timing effects; the source documents the GPU reassignment and sensitivity analyses.\n')
        paths = render(data, figdir / 'pilot1-image-ablation-1x2-rich')
        result = dict(source_tasks=100, source_turns=1048, source_responses=6288,
                      original_intervals_reproduced=True, task_summary=data['task_summary'], ar_baseline=data['ar_baseline'],
                      condition_bars=data['condition_bars'], accepted_lengths=data['accepted_lengths'],
                      figure_paths=paths, plot_data=str(res / 'plot-data.json'), new_model_calls=0)
        append_once(out / 'README.md', '[Figures](figures/README.md) contain the detailed 1×2 exports. [Data and caption](results/README.md) trace all values. [Frozen plotting source](plot-source.py) preserves this version. This is analysis only; no inference.')
        code = 0
    except BaseException as exc:
        traceback.print_exc()
        error = dict(type=type(exc).__name__, message=str(exc))
    write(out / 'summary.json', dict(run_tag=out.name, run_type=run['run_type'], analysis_only=True,
          state='completed' if code == 0 else 'failed', check_passed=code == 0, exit_code=code,
          error=error, finished_at=now(), logs=run['logs'], **result))
    print(json.dumps(dict(run_dir=str(out), exit_code=code, figures=result.get('figure_paths', []))), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'execute'])
    parser.add_argument('--run-type', choices=['debug', 'formal'], default='formal')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.run_type)
    else:
        raise SystemExit(execute(args.run_dir))
