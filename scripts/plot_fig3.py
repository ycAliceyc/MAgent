from pathlib import Path
import csv
from collections import Counter, defaultdict
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib_venn import venn2
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from PIL import Image
INPUT = Path('results/fig3')
OUT = Path('figures/fig3')
DPI = 350
for name in ('arial.ttf', 'arialbd.ttf'):
    path = Path('/mnt/c/Windows/Fonts') / name
    if path.is_file():
        font_manager.fontManager.addfont(str(path))
try:
    font_manager.findfont('Arial', fallback_to_default=False)
    FONT = 'Arial'
except ValueError:
    FONT = 'DejaVu Sans'
INK, MUTED, GRID = '#182635', '#46596B', '#DFE7EE'
BLUE, OCHRE, SHARED = '#287BDE', '#DF577A', '#7456E8'
LIGHT = '#F4F7FA'
BLUE_DARK = '#2465AA'
OCHRE_DARK = '#A83E5E'
plt.rcParams.update({'font.family':FONT, 'font.size':14, 'text.color':INK,
                     'axes.labelcolor':INK, 'xtick.color':MUTED, 'ytick.color':MUTED,
                     'svg.fonttype':'none'})
TARGETS = ('band_gap','formation_energy')
LABELS = ('Band gap','Formation energy')
COLORS = (BLUE,OCHRE)
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
def title(fig, x, center, y, letter, label):
    fig.text(x, y, letter, fontsize=18, weight='bold', ha='left', va='baseline')
    fig.text(center, y-.054, label, fontsize=16, weight='bold', ha='center', va='baseline')
def export(fig, name):
    fig.savefig(OUT / f'{name}.svg', facecolor='white')
    fig.savefig(OUT / f'{name}.eps', facecolor='white')
    fig.savefig(OUT / f'{name}.png', dpi=DPI, facecolor='white')
    plt.close(fig)
    with Image.open(OUT / f'{name}.png') as im:
        im.thumbnail((1550,1250))
        im.save(OUT / f'{name}-preview.png')
def fig3():
    rows=read(INPUT / 'retrieved_evidence.csv')
    groups=[[r for r in rows if r['target']==t] for t in TARGETS]
    groups=[sorted(g,key=lambda r:int(r['rank'])) for g in groups]
    counts=Counter((r['paper_id'],r['target']) for r in rows)
    papers=sorted({r['paper_id'] for r in rows},key=lambda p:(-sum(counts[p,t] for t in TARGETS),p))
    ids=[{r['chunk_id'] for r in g} for g in groups]
    n=[len(ids[0]-ids[1]),len(ids[0]&ids[1]),len(ids[1]-ids[0])]
    fig=plt.figure(figsize=(12,9.875),facecolor='white')
    title(fig,.035,.283,.965,'a','Source coverage')
    title(fig,.535,.770,.965,'b','Evidence overlap')
    #title(fig,.535,.785,.9565,'b','Evidence overlap')
    title(fig,.035,.535,.442,'c','Retrieval scores')
    half=(len(papers)+1)//2
    for j, subset in enumerate((papers[:half],papers[half:])):
        ax=fig.add_axes([.055+j*.232,.567,.224,.327])
        ax.set(xlim=(0,3.4),ylim=(half-.5,-1.12))
        ax.axis('off')
        for x,l,c in zip((1.94,2.92),('$E_g$','$E_f$'),COLORS):
            ax.text(x,-.78,l,ha='center',va='center',weight='bold',color=c)
        for i,p in enumerate(subset):
            if i%2==0:
                ax.add_patch(Rectangle((0,i-.46),3.4,.92,color=LIGHT,lw=0))
            ax.text(.10,i,p,va='center')
            for x,t,c in zip((1.94,2.92),TARGETS,COLORS):
                k=counts[p,t]
                ax.text(x,i,str(k),ha='center',va='center',color={'BG':BLUE_DARK,'FE':OCHRE_DARK}.get('BG' if t == TARGETS[0] else 'FE') if k else MUTED)
    fig.text(.055,.511,'Top-30 text segments per source',fontsize=15,color=INK)
    fig.text(.055,.540, r'$E_g$ = Band gap   ·   $E_f$ = Formation energy', fontsize=15, color=INK)
    def axis_frame(ax):
        clean(ax)
        for side in ('left','bottom'):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(INK)
            ax.spines[side].set_linewidth(1.15)
        ax.tick_params(length=4, color=INK, labelcolor=INK, pad=5, labelsize=16)
    # Panel b: smaller, centered Venn diagram.
    ax = fig.add_axes([.595, .570, .340, .300])
    v = venn2(subsets=(n[0], n[2], n[1]), set_labels=LABELS, ax=ax)
    for region, color in (('10', '#80B5F0'), ('11', '#B09DF7'), ('01', '#EE96AF')):
        patch = v.get_patch_by_id(region)
        if patch is not None:
            patch.set_facecolor(color)
            patch.set_alpha(1)
            patch.set_edgecolor('white')
            patch.set_linewidth(1.5)
        label = v.get_label_by_id(region)
        if label is not None:
            label.set_fontsize(16)  # Same as panel c tick labels
            label.set_fontweight('normal')
            label.set_color(INK)
    for label in v.set_labels:
        if label is not None:
            label.set_fontsize(14)  # Same as panel c legend
            label.set_color(INK)
    ax.set_axis_off()
    ax=fig.add_axes([.12,.131,.83,.274])
    axis_frame(ax)
    for g,c,m,label in zip(groups,COLORS,('o','D'),LABELS):
        ax.plot([int(r['rank']) for r in g],[float(r['combined_score']) for r in g],
                color=c,marker=m,markersize=4.5,lw=2.3,label=label)
    ax.legend(loc='upper right',frameon=False,fontsize=14)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel('Rank within query',labelpad=8,fontsize=16)
    ax.set_ylabel('Query-relative score',labelpad=9,fontsize=16)
    export(fig,'Figure_3_Combined')

def panel_s2_chunk_tracing(ax, rows):
    """S2-style trace matrix; reusable with either plotted subset or full pool."""
    clean(ax)
    paper_to_chunks = defaultdict(lambda: defaultdict(set))
    chunk_min_rank = {}
    for r in rows:
        pid, cid, tgt = r['paper_id'], r['chunk_id'], r['target']
        paper_to_chunks[pid][cid].add(tgt)
        key = (pid, cid)
        chunk_min_rank[key] = min(chunk_min_rank.get(key, r['rank']), r['rank'])
    count_pairs = Counter((r['paper_id'], r['target']) for r in rows)
    paper_list = sorted(paper_to_chunks.keys(), key=lambda p:
                    (-(count_pairs.get((p, TARGETS[0]), 0)+count_pairs.get((p, TARGETS[1]), 0)), p))
    y = 0
    paper_centers = []
    paper_boundaries = []
    for pid in paper_list:
        start_y = y
        chunk_ids = sorted(paper_to_chunks[pid], key=lambda cid:
                           (chunk_min_rank[(pid, cid)], cid))
        for cid in chunk_ids:
            tgts = paper_to_chunks[pid][cid]
            if len(tgts) > 1:
                x, color, marker = 1, SHARED, 's'
            elif 'band_gap' in tgts:
                x, color, marker = 0, BLUE, 'o'
            else:
                x, color, marker = 2, OCHRE, 'D'
            if y % 2 == 1:
                ax.axhspan(y-.5, y+.5, color='#F7F8FA', zorder=0)
            ax.scatter(x, y, color=color, marker=marker, s=55, zorder=5)
            ax.text(3.15, y, cid, fontsize=10, color=INK,
                    ha='left', va='center', zorder=6)
            y += 1
        paper_centers.append((start_y+y-1)/2)
        paper_boundaries.append(y-.5)
    ax.set_yticks(paper_centers, paper_list, fontsize=11)
    ax.invert_yaxis()
    ax.set_ylabel('Source publication', fontsize=13, color=INK, labelpad=12)
    ax.set_xlim(-.6, 6.5)
    ax.set_xticks([0, 1, 2, 3.15])
    ax.set_xticklabels(['Band gap', 'Shared', 'Formation energy', 'Chunk ID'], fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', pad=12, length=0)
    for boundary in paper_boundaries[:-1]:
        ax.axhline(boundary, color=GRID, linewidth=1.0, zorder=2)
    for x in [0, 1, 2]:
        ax.axvline(x, color=GRID, linewidth=.8, linestyle=':', zorder=1)
    ax.grid(False)
    ax.set_ylim(y-.5, -.5)
    ax.set_facecolor('white')

def main():
    global INPUT, OUT, DPI
    parser = argparse.ArgumentParser(description='Figure 3 with S2 and S3 evidence tracing')
    parser.add_argument('--input', type=Path, default=Path('results/fig3'))
    parser.add_argument('--output', type=Path, default=Path('figures/fig3'))
    parser.add_argument('--dpi', type=int, default=350)
    args = parser.parse_args()
    INPUT, OUT, DPI = args.input, args.output, args.dpi
    # Validate both datasets before writing any plots.
    datasets = []
    for filename, name in (
        ('retrieved_evidence.csv', 'Figure_S2_Chunk_Tracing'),
        ('retrieved_evidence_full.csv', 'Figure_S3_Full_Evidence_Chunk_Tracing'),
    ):
        rows = read(INPUT / filename)
        if not rows:
            raise ValueError(f'Empty evidence table: {filename}')
        for row in rows:
            row['rank'] = int(row['rank'])
        datasets.append((rows, name))
    OUT.mkdir(parents=True, exist_ok=True)
    fig3()
    for rows, name in datasets:
        count = len({(r['paper_id'], r['chunk_id']) for r in rows})
        fig, ax = plt.subplots(figsize=(14, max(7.5, count*.34+1.5)))
        panel_s2_chunk_tracing(ax, rows)
        fig.tight_layout(pad=2)
        export(fig, name)
        print(f'{name}: {len(rows)} records, {count} distinct chunks')
    print(f'Saved PNG, SVG and EPS to {OUT.resolve()}')

if __name__ == '__main__':
    main()
