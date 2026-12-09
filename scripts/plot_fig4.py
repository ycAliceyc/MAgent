#!/usr/bin/env python3
"""Render individual-feature Figure 4 exclusively from upstream CSV outputs."""
# from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import to_rgb
import numpy as np

# Color palette
VIOLET = '#7655EE'
BLUE = '#2879E8'
TEAL = '#16B7AE'
CORAL = '#FF6A7F'
AMBER = '#E9A53A'
INK = '#1F2B45'
GRID = '#ECF0F7'
PALETTE = [VIOLET, TEAL, BLUE, CORAL, AMBER, '#D75ECC']

# Panel A (evidence-feature link diagram)
MAX_EVIDENCE_DEFAULT = 40
MAX_FEATURE_DEFAULT = 40
EVIDENCE_TRUNC = 40
FEATURE_TRUNC_A = 40
A_Y_TOP = 0.9
A_Y_BOT = 0.14
A_XLIM_LEFT = -0.08
A_XLIM_RIGHT = 1.10
A_YLIM_TOP = 1.05
A_YLIM_BOT = 0.0
EVIDENCE_X = 0.12
EVIDENCE_TEXT_X = 0.10
FEATURE_X = 0.70
FEATURE_TEXT_X = 0.735
ARROW_START_X = 0.145
ARROW_END_X = 0.677
ARROW_RAD = 0.12
ARROW_LW = 1.8 #
ARROW_COLOR_WEIGHT = 0.43
MARKER_S_EVID = 40
MARKER_S_FEAT = 100
TITLE_X_EVID = 0.07
TITLE_X_FEAT = 0.76
TITLE_Y_A = 0.99

PROP_LABEL_Y = 1.03

# Panel B (rank heatmap)
FEATURE_TRUNC_B = 54
FEATURE_HEIGHT_SCALE = 0.5
MIN_B_HEIGHT = 7
BAD_COLOR = '#F2F4F9'

# Global layout & export
GS_LEFT = 0.08
GS_RIGHT = 0.95
GS_TOP = 0.94
GS_BOTTOM = 0.09
GS_WSPACE = 0.99
GS_HSPACE = 0.3
TIGHT_PAD = 2
PNG_DPI = 600
EVIDENCE_SEP = ';'  # split separator for evidence_ids


GLOBAL_FONT = 'Arial'
GLOBAL_FONTSIZE = 14
TARGET_FORM = "formation_energy"


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def setup():
    from matplotlib import font_manager
    for name in ('arial.ttf', 'arialbd.ttf'):
        font = Path('/mnt/c/Windows/Fonts') / name
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
    font_manager.findfont('Arial', fallback_to_default=False)
    plt.rcParams.update({
        'font.family': GLOBAL_FONT,
        'svg.fonttype': 'none',
        'font.size': GLOBAL_FONTSIZE
    })

def axes(ax):
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

def short(x, limit=32):
    return x if len(x) <= limit else x[:limit-1] + '…'

def draw_a(ax, recs, max_evidence: int, max_feature: int):
    axes(ax)
    ax.axis('off')
    
    recs = [r for r in recs if r.get("target") == TARGET_FORM]

    # Sort by rank first (critical: show top-N ranked features)
    try:
        recs_sorted = sorted(recs, key=lambda r: int(r['rank']))
    except (ValueError, KeyError):
        recs_sorted = recs

    selected = recs_sorted[:min(max_feature, len(recs_sorted))]
    all_evid_ids = set()
    for r in selected:
        raw = r.get('evidence_ids', '')
        all_evid_ids.update([e.strip() for e in raw.split(EVIDENCE_SEP) if e.strip()])
    ids = sorted(all_evid_ids)[:max_evidence]

    if not selected:
        ax.text(.5, .5, 'No recommendations for formation energy', ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return

    ly = np.linspace(A_Y_TOP, A_Y_BOT, max(1, len(ids)))
    ry = np.linspace(A_Y_TOP, A_Y_BOT, len(selected))
    sources = {id_: y for id_, y in zip(ids, ly)}


    ax.text(0.5, PROP_LABEL_Y, 'Target property: Formation energy',
            fontsize=16, weight='bold', color=INK, ha='center', transform=ax.transAxes)

    ax.text(TITLE_X_EVID, TITLE_Y_A, 'Evidence chunks', fontsize=16, weight='bold', color=INK, ha='center')
    ax.text(TITLE_X_FEAT, TITLE_Y_A, 'Individual features', fontsize=16, weight='bold', color=INK, ha='center')

    for id_, y in sources.items():
        ax.scatter(EVIDENCE_X, y, s=MARKER_S_EVID, color='#A5B4CF', zorder=3)
        ax.text(EVIDENCE_TEXT_X, y, short(id_, EVIDENCE_TRUNC), fontsize=16, ha='right', va='center')

    for j, (r, y) in enumerate(zip(selected, ry)):
        c = PALETTE[j % len(PALETTE)]
        ax.scatter(FEATURE_X, y, s=MARKER_S_FEAT, color=c, edgecolors='white', linewidths=.8, zorder=3)
        ax.text(FEATURE_TEXT_X, y, short(r['feature_label'], FEATURE_TRUNC_A), ha='left', va='center', fontsize=16)
        for evid in r['evidence_ids'].split(EVIDENCE_SEP):
            evid = evid.strip()
            if evid in sources:
                ax.add_patch(FancyArrowPatch(
                    (ARROW_START_X, sources[evid]),
                    (ARROW_END_X, y),
                    connectionstyle=f'arc3,rad={ARROW_RAD}',
                    arrowstyle='-',
                    lw=ARROW_LW,
                    color=tuple(1 - ARROW_COLOR_WEIGHT * (1 - v) for v in to_rgb(c)),
                    zorder=1
                ))
    ax.set_xlim(A_XLIM_LEFT, A_XLIM_RIGHT)
    ax.set_ylim(A_YLIM_BOT, A_YLIM_TOP)

def draw_b(ax, recs):
    axes(ax)
    targets = list(dict.fromkeys(r['target'] for r in recs))
    features = list(dict.fromkeys(r['feature_id'] for r in recs))
    if not targets or not features:
        ax.text(.5, .5, 'No recommendations', ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return

    matrix = np.full((len(features), len(targets)), np.nan)
    ranks = []
    for r in recs:
        try:
            ranks.append(int(r['rank']))
        except (ValueError, KeyError):
            continue
    if not ranks:
        n = 1
    else:
        n = max(ranks)

    for r in recs:
        if r['feature_id'] in features:
            try:
                ri = int(r['rank'])
            except (ValueError, KeyError):
                continue
            fi = features.index(r['feature_id'])
            ti = targets.index(r['target'])
            matrix[fi, ti] = ri

    cmap = plt.get_cmap('Purples').copy()
    cmap.set_bad(BAD_COLOR)
    ax.pcolormesh(np.arange(len(targets)+1)-.5, np.arange(len(features)+1)-.5,
                  np.ma.masked_invalid(n + 1 - matrix), cmap=cmap, vmin=0, vmax=n)
    ax.set_xlim(-.5, len(targets)-.5)
    ax.set_ylim(len(features)-.5, -.5)

    ax.set_yticks(
        range(len(features)),
        [short(f.split('::', 1)[-1], FEATURE_TRUNC_B) for f in features],
        fontsize=16
    )
    ax.set_xticks(
        range(len(targets)),
        [t.replace('_', ' ').title() for t in targets],
        fontsize=16
    )
    ax.xaxis.tick_top()

    for i in range(len(features)):
        for j in range(len(targets)):
            rank = matrix[i, j]
            txt = '–' if not np.isfinite(rank) else "●"
            ax.text(j, i, txt, ha='center', va='center', fontsize=16,
                    #color=INK if not np.isfinite(rank) or rank > n / 2 else 'white'
                   color=INK if not np.isfinite(rank) else 'white')
    for y in np.arange(-.5, len(features), 1):
        ax.axhline(y, color='white', lw=1.5)
    for x in np.arange(-.5, len(targets), 1):
        ax.axvline(x, color='white', lw=1.5)

def plot(folder: Path, out: Path, max_evidence_a: int, max_feature_a: int):
    recs = read(folder / 'individual_recommendations.csv')
    out.mkdir(parents=True, exist_ok=True)
    setup()

    b_height = max(MIN_B_HEIGHT, len(set(r['feature_id'] for r in recs)) * FEATURE_HEIGHT_SCALE)
    panels = [
        ('Figure_4a_Individual_Evidence.svg',
         lambda ax, d: draw_a(ax, d, max_evidence_a, max_feature_a), recs, (8, 6)),
        ('Figure_4b_Individual_Ranks.svg', draw_b, recs, (8, b_height)),
    ]
    for name, fn, items, shape in panels:
        fig, ax = plt.subplots(figsize=shape)
        fn(ax, items)
        fig.tight_layout(pad=TIGHT_PAD)
        svg_path = out / name
        fig.savefig(svg_path, bbox_inches='tight')
        fig.savefig(svg_path.with_suffix('.png'), dpi=PNG_DPI, bbox_inches='tight')
        fig.savefig(svg_path.with_suffix('.eps'), bbox_inches='tight', facecolor='white')
        plt.close(fig)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(19, max(7, b_height)),
        gridspec_kw={'width_ratios': [1.0, 1.2]}
    )
    draw_a(ax_a, recs, max_evidence_a, max_feature_a)
    draw_b(ax_b, recs)
    fig.subplots_adjust(left=GS_LEFT, right=GS_RIGHT, top=GS_TOP,
                        bottom=GS_BOTTOM, wspace=GS_WSPACE)
    box = ax_b.get_position()
    ax_b.set_position([box.x0 + .04, box.y0, box.width * .73, box.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    baseline = max(ax_a.get_position().y1, ax_b.get_position().y1) + .04
    for ax, letter in ((ax_a, 'a'), (ax_b, 'b')):
        bounds = ax.get_tightbbox(renderer).transformed(to_figure)
        fig.text(bounds.x0, baseline, letter, fontsize=26, weight='bold',
                 color=INK, ha='left', va='baseline')
    fig.savefig(out / 'Figure_4_Individual_Combined.svg', bbox_inches='tight')
    fig.savefig(out / 'Figure_4_Individual_Combined.eps', bbox_inches='tight', facecolor='white')
    fig.savefig(out / 'Figure_4_Individual_Combined.png', dpi=PNG_DPI, bbox_inches='tight')
    plt.close(fig)
    print('Generated 2 feature-level SVG panels + combined SVG/PNG:', out)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='results/fig4_feature_level', type=Path)
    p.add_argument('--output', default='figures/fig4_feature_level', type=Path)
    p.add_argument('--max-feature-a', default=MAX_FEATURE_DEFAULT, type=int, help='Max features to show in panel a')
    p.add_argument('--max-evidence-a', default=MAX_EVIDENCE_DEFAULT, type=int, help='Max evidence chunks to show in panel a')
    a = p.parse_args()
    plot(a.input, a.output, a.max_evidence_a, a.max_feature_a)

if __name__ == '__main__':
    main()




