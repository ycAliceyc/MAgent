#!/usr/bin/env python3
"""Compare formula-only and formula+CIF recommendations from frozen outputs."""
from __future__ import annotations
import argparse
import csv
import json
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import to_rgb
import numpy as np

def adjust_color(color_hex: str, sat_boost: float = 1.07, light_factor: float = 1.0) -> str:
    import colorsys
    r, g, b = to_rgb(color_hex)
    h, s, l = colorsys.rgb_to_hls(r, g, b)

    s = min(1.0, s * sat_boost)
    l = max(0.0, l * light_factor)

    r, g, b = colorsys.hls_to_rgb(h, s, l)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"

def adjust_color2(color_hex: str, sat_boost: float = 1.05, light_factor: float = 0.6) -> str:
    import colorsys
    r, g, b = to_rgb(color_hex)
    h, s, l = colorsys.rgb_to_hls(r, g, b)

    s = min(1.0, s * sat_boost)
    l = max(0.0, l * light_factor)

    r, g, b = colorsys.hls_to_rgb(h, s, l)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
    
VIOLET = adjust_color('#7655EE')
BLUE = adjust_color('#2879E8')
TEAL = adjust_color('#16B7AE')
CORAL = adjust_color('#FF6A7F')
AMBER = adjust_color('#E9A53A')
INK = '#1F2B45'
GRID = adjust_color('#ECF0F7')

COLOR_NEW_CIF  = adjust_color('#74BFA1')
FIG6_TEAL = adjust_color2('#2E8B57')
FIG6_BLUE = '#807dba'
FIG6_CORAL = adjust_color2('#FF6A7F')
FIG6_AMBER = adjust_color2('#E9A53A')
FIG6_PREV_EVID_COLOR = adjust_color2('#A5B4CF')
FIG6_PALETTE = tuple(adjust_color2(c) for c in (
    '#2E8B57', '#58A278', '#246F46', '#82B99A', '#1C5334', '#ACD1BC'
))
BAD_COLOR = '#F2F4F9'
# Panel A 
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
ARROW_LW = 2.1 #
ARROW_COLOR_WEIGHT = 0.43
MARKER_S_EVID = 80
MARKER_S_FEAT = 100
TITLE_X_EVID = 0.07
TITLE_X_FEAT = 0.76
TITLE_Y_A = 0.99
PROP_LABEL_Y = 1.03

# Panel B 
FEATURE_TRUNC_B = 48
FEATURE_HEIGHT_SCALE = 0.5
MIN_B_HEIGHT = 7

# Global layout & export
GS_LEFT = 0.08
GS_RIGHT = 0.95
GS_TOP = 0.94
GS_BOTTOM = 0.09
GS_WSPACE = 0.99
GS_HSPACE = 0.3
TIGHT_PAD = 2
PNG_DPI = 600
EVIDENCE_SEP = ';'
GLOBAL_FONT = 'Arial'
GLOBAL_FONTSIZE = 15
TARGET_FORM = "formation_energy"
PANEL_LETTER_FONTSIZE = 26

@dataclass
class PlotParams:
    target_form: str = TARGET_FORM

def read(path: Path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def setup():
    from matplotlib import font_manager
    for name in ('arial.ttf', 'arialbd.ttf'):
        font = Path('/mnt/c/Windows/Fonts') / name
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
    try:
        font_manager.findfont(GLOBAL_FONT, fallback_to_default=False)
        font_family = GLOBAL_FONT
    except ValueError:
        warnings.warn('Arial unavailable; using DejaVu Sans')
        font_family = 'DejaVu Sans'
    plt.rcParams.update({
        'font.family': font_family,
        'svg.fonttype': 'none',
        'font.size': GLOBAL_FONTSIZE
    })

def axes(ax):
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

def short(x: str, limit: int = 32):
    return x if len(x) <= limit else x[:limit - 1] + '…'

def key(r: dict):
    return r['target'], r['feature_id']

def evidence_ids(r: dict, sep: str):
    return {v.strip() for v in r.get('evidence_ids', '').split(sep) if v.strip()}

def rank(r: dict):
    return int(r['rank'])

def index_rows(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        for field in ('target', 'feature_id', 'feature_label', 'required_input', 'rank', 'evidence_ids'):
            if field not in r:
                raise ValueError(f'Missing CSV field: {field}')
        if key(r) in out:
            raise ValueError(f'Duplicate recommendation: {key(r)}')
        if rank(r) < 1:
            raise ValueError(f'Invalid rank: {key(r)}')
        out[key(r)] = r
    return out

def category(k, old: dict, new: dict):
    if k not in new:
        return 'lost'
    if k in old:
        return 'retained'
    return 'new_cif' if new[k]['required_input'] == 'structure_path' else 'new_other'

def draw_a(ax, summary: list[dict]):
    from matplotlib.ticker import MaxNLocator
    axes(ax)
    x = np.arange(len(summary)) * 2
    width = 0.7
    for i, r in enumerate(summary):
        groups = [
            (x[i] - 0.40,
             [(r['retained'], FIG6_BLUE), (r['lost'], FIG6_CORAL)]),
            (x[i] + 0.40,
             [(r['retained'], FIG6_BLUE), (r['new_cif'], COLOR_NEW_CIF), (r['new_other'], FIG6_AMBER)]),
        ]
        for xx, segments in groups:
            bottom = 0
            for n, c in segments:
                if n:
                    ax.bar(xx, n, width, bottom=bottom, color=c, zorder=3)
                    label = f'{n}' if c == COLOR_NEW_CIF else str(n)
                    ax.text(
                        xx, bottom + n / 2, label,
                        ha='center', va='center',
                        color='white', fontsize=16
                    )
                bottom += n
            '''ax.text(
                xx, bottom + 0.25, str(bottom),
                ha='center', va='bottom',
                color=INK, fontsize=14
            )'''
        ax.text(
            x[i], -0.10,
            r['target'].replace('_', ' ').capitalize(),
            ha='center', va='top', transform=ax.get_xaxis_transform(),
            fontsize=16, weight='bold'
        )
    tick_positions = [v + d for v in x for d in (-0.40, +0.40)]
    tick_labels = ['Formula', 'Formula + CIF'] * len(x)
    ax.set_xticks(tick_positions, tick_labels, fontsize=16)
    ax.set_ylabel('Number of recommended features', fontsize=18) ##
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    #ax.set_axisbelow(True)
    #ax.grid(axis='y', color=GRID)
    max_total = max(max(r['fig4'], r['fig6']) for r in summary)
    ax.set_ylim(0, max(1, max_total) * 1.20 + 1)
    handles = [
        Rectangle((0, 0), 1, 1, color=FIG6_BLUE, label='Retained formula features'),
        Rectangle((0, 0), 1, 1, color=COLOR_NEW_CIF, label='New CIF features'),
    ]
    if any(r['lost'] for r in summary):
        handles.append(Rectangle((0, 0), 1, 1, color=FIG6_CORAL, label='Lost features'))
    if any(r['new_other'] for r in summary):
        handles.append(Rectangle((0, 0), 1, 1, color=FIG6_AMBER, label='Other new features'))
    ax.legend(
        handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.1),
        frameon=False, fontsize=16
    )

def new_rows(old: dict, new: dict) -> dict:
    return {k: r for k, r in new.items() if category(k, old, new) == 'new_cif'}

def draw_b(ax, old: dict, new: dict, targets: list[str]):
    axes(ax)
    added = new_rows(old, new)

    all_keys = set(old.keys()) | set(new.keys())
    from collections import defaultdict
    has_feature = defaultdict(set)
    for t, f in all_keys:
        has_feature[t].add(f)

    all_feature_ids = list(dict.fromkeys(k[1] for k in all_keys))

    rows = {}
    for k in all_keys:
        feat_id = k[1]
        if feat_id not in rows:
            rows[feat_id] = new[k] if k in new else old[k]

    features = all_feature_ids
    features.sort(key=lambda f: (rows[f].get('group', ''), f))

    if not features:
        ax.text(0.5, 0.5, 'No features available',
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        ax.axis('off')
        return

    labels = [short(rows[f]['feature_label'], FEATURE_TRUNC_B) for f in features]
    counts = Counter(labels)
    labels = [
        v if counts[v] == 1 else f'{v} ({f.split("::")[0]})'
        for v, f in zip(labels, features)
    ]

    COLOR_GRAY = BAD_COLOR
    INK = "#222222"

    for i, f in enumerate(features):
        for j, t in enumerate(targets):
            key_tf = (t, f)
            present_cif = key_tf in added
            present_in_target = f in has_feature.get(t, set())

            if present_cif:
                face = COLOR_NEW_CIF
                mark = "●"
                marker_color = "white"
            else:
                #face = COLOR_GRAY
                face = FIG6_BLUE  if present_in_target else COLOR_GRAY
                mark = "●" if present_in_target else "–"
                marker_color = INK

            ax.add_patch(Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor=face, edgecolor='white',
                linewidth=1.5
            ))
            ax.text(
                j, i, mark,
                ha='center', va='center',
                color=marker_color, fontsize=15
            )

    ax.set_xlim(-0.5, len(targets) - 0.5)
    ax.set_ylim(len(features) - 0.5, -0.5)
    ax.set_yticks(range(len(features)), labels, fontsize=15)
    ax.set_xticks(
        range(len(targets)),
        [t.replace('_', ' ').capitalize() for t in targets],
        fontsize=16
    )
    ax.xaxis.tick_top()

    handles = [
        Rectangle((0, 0), 1, 1, color=COLOR_NEW_CIF, label="Newly recommended from CIF"),
        #Rectangle((0, 0), 1, 1, color=COLOR_GRAY, label="Not newly recommended"),
    ]
    ax.legend(
        handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.06),
        frameon=False, fontsize=16
    )
def draw_c(ax, old: dict, new: dict, target: str, max_evidence: int, max_feature: int):
    axes(ax)
    ax.axis('off')
    ax.set_xlim(A_XLIM_LEFT, A_XLIM_RIGHT)
    ax.set_ylim(A_YLIM_BOT, A_YLIM_TOP)

    added = sorted(
        [r for k, r in new_rows(old, new).items() if k[0] == target],
        key=rank
    )
    selected = added[:max_feature]

    previous = {
        e for k, r in old.items()
        if k[0] == target
        for e in evidence_ids(r, EVIDENCE_SEP)
    }
    counts = Counter(
        e for r in selected
        for e in evidence_ids(r, EVIDENCE_SEP)
    )
    ids = []
    for r in selected:
        options = sorted(
            evidence_ids(r, EVIDENCE_SEP),
            key=lambda e: (-counts[e], e)
        )
        if options and not any(e in ids for e in options) and len(ids) < max_evidence:
            ids.append(options[0])
    remaining = sorted(set(counts) - set(ids), key=lambda e: (-counts[e], e))
    ids += remaining[:max(0, max_evidence - len(ids))]

    ax.text(0.4, PROP_LABEL_Y, 'Target property: ' + target.replace('_', ' ').capitalize(),
            fontsize=16, weight='bold', color=INK, ha='center', transform=ax.transAxes)
    ax.text(TITLE_X_EVID, TITLE_Y_A, 'Evidence chunks', fontsize=16, weight='bold', color=INK, ha='center')
    ax.text(TITLE_X_FEAT, TITLE_Y_A, 'New CIF features', fontsize=16, weight='bold', color=INK, ha='center')

    ly = np.linspace(A_Y_TOP, A_Y_BOT, max(1, len(ids)))
    ry = np.linspace(A_Y_TOP, A_Y_BOT, len(selected))
    sources = dict(zip(ids, ly))

    for e, y in sources.items():
        color = FIG6_PREV_EVID_COLOR if e in previous else FIG6_TEAL
        ax.scatter(EVIDENCE_X, y, s=MARKER_S_EVID, color=color, zorder=3)
        ax.text(EVIDENCE_TEXT_X, y, short(e, EVIDENCE_TRUNC), fontsize=16, ha='right', va='center')

    for j, (r, y) in enumerate(zip(selected, ry)):
        c = FIG6_PALETTE[j % len(FIG6_PALETTE)]
        ax.scatter(FEATURE_X, y, s=MARKER_S_FEAT, color=c, edgecolors='white', linewidths=.8, zorder=3)
        ax.text(FEATURE_TEXT_X, y, short(r['feature_label'], FEATURE_TRUNC_A), ha='left', va='center', fontsize=16)
        for e in sorted(evidence_ids(r, EVIDENCE_SEP)):
            if e in sources:
                rgb = to_rgb(c)
                arrow_color = tuple(
                    1 - ARROW_COLOR_WEIGHT * (1 - v)
                    for v in rgb
                )
                ax.add_patch(FancyArrowPatch(
                    (ARROW_START_X, sources[e]),
                    (ARROW_END_X, y),
                    connectionstyle=f'arc3,rad={ARROW_RAD}',
                    arrowstyle='-',
                    lw=ARROW_LW,
                    color=arrow_color,
                    zorder=1
                ))
    if not selected:
        ax.text(.5, .5, 'No new CIF features for this target', ha='center', va='center', transform=ax.transAxes, fontsize=16)

    '''ax.scatter(0, 0.05, s=MARKER_S_EVID, color=FIG6_PREV_EVID_COLOR)
    ax.text(0.14, 0.05, 'Previously cited', va='center', fontsize=14)
    ax.scatter(0.3, 0.05, s=MARKER_S_EVID, color=FIG6_TEAL)
    ax.text(0.35, 0.05, 'Newly cited', va='center', fontsize=14)'''

def check_manifests(folder4: Path, folder6: Path):
    paths = [p / 'experiment_manifest.json' for p in (folder4, folder6)]
    if not all(p.exists() for p in paths):
        warnings.warn('Manifest missing: cannot verify identical experimental settings')
        return
    a, b = [json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    for field in ('fig3_pool_sha256', 'material_context', 'top_k', 'llm_model', 'index_hashes'):
        if field not in a or field not in b:
            warnings.warn(f'Cannot verify {field}')
        elif a[field] != b[field]:
            raise ValueError(f'Fig. 4/6 manifest mismatch: {field}')
    for m, expected in ((a, {'formula'}), (b, {'formula', 'structure_path'})):
        if 'available_inputs' in m and set(m['available_inputs']) != expected:
            raise ValueError(f'Unexpected available_inputs: {m["available_inputs"]}; expected {sorted(expected)}')

def plot(
    folder4: Path,
    folder6: Path,
    out: Path,
    max_evidence_a: int,
    max_feature_a: int,
    target_a: str,
    dpi: int,
    params: PlotParams
):
    check_manifests(folder4, folder6)
    old = index_rows(read(folder4 / 'individual_recommendations.csv'))
    new = index_rows(read(folder6 / 'individual_recommendations.csv'))
    targets = list(dict.fromkeys(k[0] for k in list(old) + list(new)))
    if target_a not in targets:
        raise ValueError(f'Unknown panel c target: {target_a}')
    if any(r['required_input'] != 'formula' for r in old.values()):
        raise ValueError('Fig. 4 contains non‑formula recommendations')
    if any(r['required_input'] not in ('formula', 'structure_path') for r in new.values()):
        raise ValueError('Fig. 6 contains unsupported modalities for this comparison')
    out.mkdir(parents=True, exist_ok=True)
    setup()

    summary = []
    for t in targets:
        keys = {k for k in old.keys() | new.keys() if k[0] == t}
        c = Counter(category(k, old, new) for k in keys)
        row = dict(
            target=t,
            fig4=c['retained'] + c['lost'],
            fig6=c['retained'] + c['new_cif'] + c['new_other'],
            retained=c['retained'],
            new_cif=c['new_cif'],
            new_other=c['new_other'],
            lost=c['lost']
        )
        summary.append(row)
        print(row)
        if c['lost'] or c['new_other']:
            warnings.warn(f'{t}: comparison includes unexpected changes; see panel a and summary CSV')
    with (out / 'feature_expansion_summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with (out / 'new_cif_evidence_links.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['target', 'feature_id', 'feature_label', 'chunk_id', 'reason']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k, r in new.items():
            if category(k, old, new) == 'new_cif':
                for e in sorted(evidence_ids(r, EVIDENCE_SEP)):
                    w.writerow(dict(
                        target=k[0],
                        feature_id=k[1],
                        feature_label=r['feature_label'],
                        chunk_id=e,
                        reason=r.get('reason', '')
                    ))

    a_fn = lambda ax: draw_a(ax, summary)
    b_fn = lambda ax: draw_b(ax, old, new, targets)
    c_fn = lambda ax: draw_c(ax, old, new, target_a, max_evidence_a, max_feature_a)

    n_cif_features = len({k[1] for k in new_rows(old, new)})
    selected = sorted(
        [r for k, r in new_rows(old, new).items() if k[0] == target_a],
        key=rank
    )[:max_feature_a]
    n_e = min(max_evidence_a, len({e for r in selected for e in evidence_ids(r, EVIDENCE_SEP)}))

    height_b = max(MIN_B_HEIGHT, n_cif_features * FEATURE_HEIGHT_SCALE)
    height_c = max(MIN_B_HEIGHT, max(n_e, len(selected)) * 0.5)

    def save(fig, name: str):
        for ext in ('svg', 'png', 'eps'):
            fig.savefig(
                out / f'{name}.{ext}',
                bbox_inches='tight',
                dpi=dpi,
                facecolor='white'
            )
        plt.close(fig)

    single_plots = [
        ('Figure_6a_Feature_Expansion', a_fn, (8, 5)),
        ('Figure_6b_New_CIF_Features', b_fn, (8, height_b)),
        ('Figure_6c_Evidence_Links', c_fn, (10, height_c)),
    ]
    for name, fn, shape in single_plots:
        fig, ax = plt.subplots(figsize=shape)
        fn(ax)
        fig.tight_layout(pad=TIGHT_PAD)
        save(fig, name)

    combined_height = max(7, height_b + height_c + 1.2)
    fig = plt.figure(figsize=(19, combined_height))
    gs = fig.add_gridspec(2, 2, height_ratios=[height_b, height_c], width_ratios=[1,1])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    a_fn(ax_a)
    b_fn(ax_b)
    c_fn(ax_c)


    fig.subplots_adjust(left=GS_LEFT, right=GS_RIGHT, top=GS_TOP,
                        bottom=GS_BOTTOM, wspace=GS_WSPACE, hspace=GS_HSPACE)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()

    bounds_a = ax_a.get_tightbbox(renderer).transformed(to_figure)
    x_a = bounds_a.x0

    baseline = max(ax_a.get_position().y1, ax_b.get_position().y1, ax_c.get_position().y1) + 0.04
    for ax, letter in ((ax_a, 'a'), (ax_b, 'b'), (ax_c, 'c')):
        bounds = ax.get_tightbbox(renderer).transformed(to_figure)
        if letter == 'c':
            x_pos = x_a
            y_pos = baseline - 0.5
        else:
            x_pos = bounds.x0
            y_pos = baseline
        fig.text(x_pos, y_pos, letter, fontsize=PANEL_LETTER_FONTSIZE, weight='bold',
                 color=INK, ha='left', va='baseline')

    save(fig, 'Figure_6_Combined')

def main():
    params = PlotParams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fig4-input', default='results/fig4', type=Path)
    p.add_argument('--fig6-input', default='results/fig6', type=Path)
    p.add_argument('--output', default='figures/fig6', type=Path)
    p.add_argument('--target-c', '--target-a', dest='target_a', default=params.target_form)
    p.add_argument('--max-feature-c', '--max-feature-a', dest='max_feature_a',
                   default=MAX_FEATURE_DEFAULT, type=int)
    p.add_argument('--max-evidence-c', '--max-evidence-a', dest='max_evidence_a',
                   default=MAX_EVIDENCE_DEFAULT, type=int)
    p.add_argument('--dpi', default=PNG_DPI, type=int)
    args = p.parse_args()
    if min(args.max_feature_a, args.max_evidence_a, args.dpi) < 1:
        p.error('Limits and dpi must be positive')
    plot(
        folder4=args.fig4_input,
        folder6=args.fig6_input,
        out=args.output,
        max_evidence_a=args.max_evidence_a,
        max_feature_a=args.max_feature_a,
        target_a=args.target_a,
        dpi=args.dpi,
        params=params
    )

if __name__ == '__main__':
    main()
