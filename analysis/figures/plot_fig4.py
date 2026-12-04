#!/usr/bin/env python3
"""Render the paper's Figure 4 from the existing numeric CSV, without inference."""
from pathlib import Path
import math
import sys
import textwrap
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.figures import plot as original
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

CSV = ROOT / 'results/figures_data/k_curves.csv'
KS = (0, 1, 2, 4, 8)
SERIES = (('E0', 'Earlier refiner', original.COLORS[0]),
          ('TVS s1', 'Final refiner', original.COLORS[2]))
NOTE = ('K = 0 is the augmented draft. Earlier refiner: trained on Train only. '
        'Final refiner: trained on Train + Val-sel; its seed was chosen on Val-rep, '
        'so its curve is optimistic.')


def read_curves():
    """Use CSV values directly; reject missing/duplicate points or different drafts."""
    rows = original.rows(CSV.stem)
    curves = {}
    for config, label, _ in SERIES:
        curves[label] = {}
        for domain in original.DOMAINS:
            selected = [row for row in rows if row['config'] == config
                        and row['domain'] == domain and row['metric'] == 'quality']
            values = {int(row['K']): float(row['value']) for row in selected}
            if (len(selected) != len(KS) or set(values) != set(KS)
                    or not all(math.isfinite(value) for value in values.values())):
                raise ValueError(f'Expected exactly five finite CSV values for {label}/{domain}')
            curves[label][domain] = [values[k] for k in KS]
    for domain in original.DOMAINS:
        if curves['Earlier refiner'][domain][0] != curves['Final refiner'][domain][0]:
            raise ValueError(f'The two CSV curves must share the same draft in {domain}')
    return curves


def print_table(curves):
    print('| Refiner | Domain | 0 (draft) | 1 | 2 | 4 | 8 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for _, label, _ in SERIES:
        for domain in original.DOMAINS:
            values = ' | '.join(f'{value:.4f}' for value in curves[label][domain])
            print(f'| {label} | {domain} | {values} |')


def make_figure(curves):
    plt = original.plt
    with plt.rc_context({'font.size': 8, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'legend.fontsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'figure.titlesize': 10}):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), dpi=300)
        for ax, domain in zip(axes, original.DOMAINS):
            for _, label, color in SERIES:
                ax.plot(KS, curves[label][domain], 'o-', label=label, color=color,
                        linewidth=1.3, markersize=3)
            ax.set(title=domain, xlabel='Refinement steps K', ylabel='A',
                   xlim=(-.35, 8.35), xticks=KS,
                   xticklabels=['0 (draft)', '1', '2', '4', '8'])
            # Keep the long draft tick clear of K=1 at this small publication size.
            ax.get_xticklabels()[0].set_horizontalalignment('right')
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.tick_params(length=3, width=.6, pad=2)
            ax.grid(alpha=.2, linewidth=.6)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
                   bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False)
        # Wrapping the exact requested note is authorized; all type remains >=8pt.
        fig.text(.02, .025, textwrap.fill(NOTE, width=112), fontsize=8,
                 color='#444444', va='bottom', linespacing=1.2)
        fig.subplots_adjust(left=.10, right=.99, bottom=.31, top=.79, wspace=.38)
        fig.canvas.draw()
        visible = [text for text in fig.findobj(Text) if text.get_visible() and text.get_text()]
        if min(text.get_fontsize() for text in visible) < 8:
            raise AssertionError('Figure 4 requires all visible text to be at least 8pt')
        renderer = fig.canvas.get_renderer()
        for text in visible:
            bounds = text.get_window_extent(renderer)
            if (bounds.x0 < 0 or bounds.y0 < 0
                    or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height):
                raise AssertionError('Figure 4 text must stay within the canvas')
    return fig


def main():
    started = perf_counter()
    curves = read_curves()
    print_table(curves)
    fig = make_figure(curves)
    original.OUT.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(original.OUT / f'fig4.{extension}', dpi=300, facecolor='white')
    minimum = min(text.get_fontsize() for text in fig.findobj(Text)
                  if text.get_visible() and text.get_text())
    original.plt.close(fig)
    print(f'FIGURE fig4 size=7.0x2.4in dpi=300 minimum_font={minimum:g}pt '
          f'seconds={perf_counter() - started:.3f}')


if __name__ == '__main__':
    main()
