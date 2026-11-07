"""Shared figure conventions; the rules live in docs/writing/figure-guidelines.md.

- One typeface (FONT_FAMILY, normal weight) for every piece of text, and one size per text role across all
  figures (FONT_SIZES: panel titles, axis titles, tick labels, legends, in-plot annotations).
  Figures are drawn at their printed width (SINGLE_COLUMN or DOUBLE_COLUMN) so these are the sizes on the page;
  LaTeX then includes them with width=\\columnwidth or \\textwidth without rescaling text.
- Export formats are PDF (vector, for typesetting) and PNG (preview) only; SVG is not exported.
- Layout is compact: constrained layout with small pads, and exports are cropped to the drawn content
  with EXPORT_PAD_INCHES of padding, leaving no extra white margin on any side.
- In multi-panel figures every panel title sits below its panel (panel_titles_below()).
"""
from pathlib import Path

FIGURE_FORMATS = ('pdf', 'png')
# Typeface follows Figure 3 of the user's writing reference (refs/papers/writing-reference/, arXiv 2608.03571v2),
# whose plot text is matplotlib's DejaVu Serif; math text uses the matching serif set.
FONT_FAMILY = 'DejaVu Serif'
# One size per text role (pt at printed size), shared by every figure. The hierarchy follows the reference
# figure (axis titles > tick labels > legend); panel titles sit one step above axis titles.
FONT_SIZES = {'panel_title': 8, 'axis_title': 7.5, 'tick': 7, 'legend': 7, 'annotation': 6.5}
INK = '#26364A'
MM_PER_INCH = 25.4
# ACL two-column A4 layout (paper/template/acl.sty): 2.5 cm margins, 0.6 cm column separation.
DOUBLE_COLUMN = 160 / MM_PER_INCH   # \textwidth = 16.0 cm
SINGLE_COLUMN = 77 / MM_PER_INCH    # \columnwidth = 7.7 cm
EXPORT_PAD_INCHES = 0.01
PNG_DPI = 300


def apply_style(**overrides):
    """Set the shared rcParams. Plot code must not pass fontsize/fontweight/fontfamily to text calls;
    sizes come from the text role (ax.text/annotate default to the annotation size)."""
    size = FONT_SIZES
    import matplotlib.pyplot as plt
    params = {
        'font.family': FONT_FAMILY, 'font.size': size['annotation'], 'font.weight': 'normal',
        'mathtext.fontset': 'dejavuserif',
        'axes.titlesize': size['panel_title'], 'axes.titleweight': 'normal', 'axes.labelsize': size['axis_title'],
        'axes.labelweight': 'normal', 'xtick.labelsize': size['tick'], 'ytick.labelsize': size['tick'],
        'legend.fontsize': size['legend'], 'legend.title_fontsize': size['legend'], 'figure.titlesize': size['panel_title'],
        'figure.titleweight': 'normal', 'figure.labelsize': size['axis_title'], 'figure.labelweight': 'normal',
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': '#ABB6C4', 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'axes.labelpad': 2, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.borderaxespad': .3, 'legend.handlelength': 1.6,
        'legend.handletextpad': .4, 'legend.columnspacing': 1.0, 'legend.labelspacing': .3,
        'figure.constrained_layout.use': True,
        'figure.constrained_layout.h_pad': .01, 'figure.constrained_layout.w_pad': .01,
        'figure.constrained_layout.hspace': .02, 'figure.constrained_layout.wspace': .02,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }
    params.update(overrides)
    plt.rcParams.update(params)
    return params


def panel_titles_below(fig, axes, titles, *, gap_points=3, **text_kwargs):
    """Place each title centred below its axes; panels in the same grid row share one title baseline.

    Each title is an annotation anchored below the lowest x-axis decoration (tick labels and axis
    label) of its row, so it moves with the layout and constrained layout reserves room for it.
    """
    from matplotlib.transforms import Bbox
    axes, titles = list(axes), list(titles)
    if len(axes) != len(titles):
        raise ValueError(f'{len(axes)} axes but {len(titles)} titles')
    rows = {}
    for ax in axes:
        spec = ax.get_subplotspec()
        key = spec.rowspan.stop if spec is not None else round(ax.get_position().y0, 3)
        rows.setdefault(key, []).append(ax)

    def row_bottom(row):
        def bbox(renderer):
            boxes = [b for ax in row for b in (ax.xaxis.get_tightbbox(renderer), ax.bbox) if b is not None]
            return Bbox.union(boxes)
        return bbox

    text_kwargs = {'ha': 'center', 'va': 'top', 'fontsize': FONT_SIZES['panel_title'], **text_kwargs}
    placed = []
    for ax, title in zip(axes, titles):
        row = next(r for r in rows.values() if ax in r)
        placed.append(ax.annotate(title, xy=(.5, 0), xycoords=('axes fraction', row_bottom(row)),
                                  xytext=(0, -gap_points), textcoords='offset points',
                                  annotation_clip=False, gid='panel-title', **text_kwargs))
    return placed


def save_figure(fig, stem, *, dpi=PNG_DPI, **savefig_kwargs):
    """Write <stem>.pdf and <stem>.png cropped to the content; return the written paths."""
    savefig_kwargs = {'bbox_inches': 'tight', 'pad_inches': EXPORT_PAD_INCHES, **savefig_kwargs}
    paths = []
    for ext in FIGURE_FORMATS:
        path = Path(f'{stem}.{ext}')
        fig.savefig(path, dpi=dpi, **savefig_kwargs)
        paths.append(path)
    return paths


def text_roles(fig):
    """Map id(Text) -> role for every text artist in the figure (see FONT_SIZES)."""
    roles = {}
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            roles[id(axis.label)] = 'axis_title'
            roles[id(axis.get_offset_text())] = 'tick'
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                roles[id(tick.label1)] = roles[id(tick.label2)] = 'tick'
        for title in (ax.title, ax._left_title, ax._right_title):
            roles[id(title)] = 'panel_title'
    for legend in [ax.get_legend() for ax in fig.get_axes()] + list(fig.legends):
        if legend is not None:
            for text in [*legend.get_texts(), legend.get_title()]:
                roles[id(text)] = 'legend'
    return roles


def check_text_style(fig):
    """Raise unless every visible text uses FONT_FAMILY, normal weight and the size of its role."""
    from matplotlib.font_manager import findfont, FontProperties
    from matplotlib.text import Text
    expected_font = findfont(FontProperties(family=FONT_FAMILY))
    roles = text_roles(fig)
    bad = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        role = 'panel_title' if text.get_gid() == 'panel-title' else roles.get(id(text), 'annotation')
        props = text.get_fontproperties()
        if (abs(props.get_size_in_points() - FONT_SIZES[role]) > 1e-6 or props.get_weight() not in ('normal', 400)
                or findfont(props) != expected_font):
            bad.append((text.get_text(), role, props.get_size_in_points(), props.get_weight(), props.get_family()))
    if bad:
        raise ValueError(f'Text outside the shared style: {bad[:5]}')
    return True


def check_no_text_overlap(fig, *, tolerance_px=0.5):
    """Raise if any two visible text items (ticks, labels, legends, annotations, titles) overlap."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    undrawn = set()  # tick objects outside the view interval exist but are not drawn
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            eps = (high - low) * 1e-9
            for ticks, locs in ((axis.get_major_ticks(), axis.get_majorticklocs()),
                                (axis.get_minor_ticks(), axis.get_minorticklocs())):
                for tick, loc in zip(ticks, locs):
                    if not low - eps <= loc <= high + eps:
                        undrawn.update((id(tick.label1), id(tick.label2)))
                for tick in ticks[len(locs):]:
                    undrawn.update((id(tick.label1), id(tick.label2)))
    items = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and id(t) not in undrawn]
    clashes = []
    for i, (a, box_a) in enumerate(items):
        for b, box_b in items[i + 1:]:
            if (min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0) > tolerance_px
                    and min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0) > tolerance_px):
                clashes.append((a, b))
    if clashes:
        raise ValueError(f'Overlapping text: {clashes[:5]}')
    return True


def check_axis_titles(fig, *, tolerance_px=1.0):
    """Raise if a y axis showing tick labels has no title, or if any axis title is longer than its axis.

    Inset axes (e.g. marginal histograms placed with ax.inset_axes) are exempt from the title requirement;
    their scales are explained by a text label next to them.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems = []
    for ax in fig.get_axes():
        if not ax.get_visible():
            continue
        box = ax.get_window_extent(renderer)
        inset = ax.get_axes_locator() is not None
        for axis, name in ((ax.yaxis, 'y'), (ax.xaxis, 'x')):
            label = axis.get_label()
            shows_ticks = any(t.get_visible() and t.get_text().strip() for t in axis.get_ticklabels())
            if name == 'y' and shows_ticks and not inset and not label.get_text().strip():
                problems.append(f'y axis without title (ticks {[t.get_text() for t in axis.get_ticklabels()][:3]})')
            if label.get_visible() and label.get_text().strip():
                extent = label.get_window_extent(renderer)
                span, room = (extent.height, box.height) if name == 'y' else (extent.width, box.width)
                if span > room + tolerance_px:
                    problems.append(f'{name} title longer than its axis: {label.get_text()!r}')
    if problems:
        raise ValueError('; '.join(problems))
    return True
