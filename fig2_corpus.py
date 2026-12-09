#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import matplotlib.ticker as mticker
# vivid palette aligned with previous RAG figure style
BG = '#FFFFFF'
INK = '#18233A'
MUTED = '#60718D'
GRID = '#DFE6F1'
COLORS = [
    '#6947E8', '#14B8A6', '#FF6B6B', '#FFB43B', '#3678F5', '#DA4CE8',
    '#38A0CF', '#9FC53A', '#FF7E36', '#ED4B90', '#00A7C4', '#8C6FF0'
]
NETWORK_LEGEND_FONTSIZE = 10  # Keep panel c and panel d legends identical.

ROLE_COLORS = {
    'primary': '#6947E8',
    'review': '#14B8A6',
    'contrast_only': '#FF6B6B',
    'unreviewed': '#98A6BA',
}
LABELS = {
    'band_gap': 'Band gap',
    'formation_energy': 'Formation energy',
    'energy_above_hull': 'Energy above hull',
    'stability': 'Stability',
    'effective_mass': 'Effective mass',
    'transport': 'Transport',
    'structural_dimensionality': 'Dimensionality',
    'device_performance': 'Device performance',
    'bulk_modulus': 'Bulk modulus',
    'shear_modulus': 'Shear modulus',
    'crystal_structure': 'Crystal structure',
    'dielectric_constant': 'Dielectric constant',
    "unlabeled": "Other",
    'double_perovskite': 'Double perovskite',
    'lead_free_double_perovskite': 'Lead-free double',
    'lead_free_perovskite': 'Lead-free perovskite',
    'single_and_double_halide_perovskite': 'Single + double halide',
    'lead_free_perovskite_and_derivatives': 'Lead-free / derivatives',
    'lead_free_vacancy_ordered_double_perovskite': 'Vacancy-ordered double',
    'halide_double_perovskite': 'Halide double',
    'halide_and_oxide_perovskite': 'Halide + oxide',
    'perovskite_general': 'General perovskite',
}


def pretty(key: str) -> str:
    return LABELS.get(key, key.replace('_', ' ').strip().title())


def split_tags(s: str) -> list[str]:
    return [x.strip() for x in re.split(r'[;,|]', (s or '')) if x.strip()]


def load(index_dir: Path) -> tuple[list[dict], list[dict], dict]:
    manifest = index_dir / 'literature_metadata.csv'
    chunks_file = index_dir / 'chunks.jsonl'
    if not manifest.exists() or not chunks_file.exists():
        raise FileNotFoundError(f'Expected BOTH literature_metadata.csv and chunks.jsonl under {index_dir}')

    with manifest.open(encoding='utf-8-sig', newline='') as f:
        metadata = list(csv.DictReader(f))
    if not metadata:
        raise ValueError('Empty metadata CSV')
    if 'paper_id' not in metadata[0]:
        raise ValueError('Metadata CSV must contain paper_id column')

    seen = set()
    for row in metadata:
        pid = (row.get('paper_id') or '').strip()
        if not pid or pid in seen:
            raise ValueError(f'Empty or duplicate paper_id: {pid}')
        seen.add(pid)

    counts = Counter()
    chunk_rows = []
    seen_chunk_ids = set()
    paper_chunks = defaultdict(list)
    with chunks_file.open(encoding='utf-8') as f:
        for line_i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = str(obj.get('paper_id', ''))
            cid = str(obj.get('chunk_id', ''))
            if pid not in seen:
                raise ValueError(f'Chunk {cid} refers to unknown paper_id {pid}')
            if not cid or cid in seen_chunk_ids:
                raise ValueError(f'Missing/duplicate chunk_id at line {line_i}: {cid}')
            seen_chunk_ids.add(cid)
            counts[pid] += 1
            chunk_rows.append(obj)
            paper_chunks[pid].append(obj)

    discrepancies = []
    for row in metadata:
        pid = row['paper_id']
        row['count_from_index'] = counts[pid]
        row['_paper_chunks'] = paper_chunks[pid]
        supplied = row.get('chunks', '').strip()
        if supplied:
            try:
                if int(supplied) != counts[pid]:
                    discrepancies.append(f'{pid}: metadata chunks={supplied}; actual JSONL={counts[pid]}')
            except ValueError:
                discrepancies.append(f'{pid}: invalid chunk count "{supplied}"')

    missing_topics = [r['paper_id'] for r in metadata if not split_tags(r.get('property_tags', ''))]
    missing_family = [r['paper_id'] for r in metadata if not split_tags(r.get('material_family', ''))]
    unreviewed = [r['paper_id'] for r in metadata if (r.get('corpus_role') or 'unreviewed').strip() == 'unreviewed']

    return metadata, chunk_rows, {
        'mismatched_chunk_counts': discrepancies,
        'missing_topic_labels': missing_topics,
        'missing_family_labels': missing_family,
        'unreviewed_documents': unreviewed,
    }


def summarize(meta: list[dict], chunks: list[dict]) -> dict:
    topics = Counter()
    families = Counter()
    roles = Counter()
    years = Counter()
    per_doc = []
    for row in meta:
        pid = row['paper_id']
        n = row['count_from_index']
        role = (row.get('corpus_role') or 'unreviewed').strip()
        year = (row.get('year') or 'Unknown').strip() or 'Unknown'
        tags = sorted(set(split_tags(row.get('property_tags', ''))))
        family_tags = sorted(set(split_tags(row.get('material_family', ''))))

        roles[role] += 1
        years[year] += 1
        for t in tags:
            topics[t] += 1
        families_for_count = set(family_tags)
        if families_for_count.intersection({
            'lead_free_double_perovskite',
            'lead_free_perovskite_and_derivatives',
        }):
            families_for_count.add('lead_free_perovskite')
        for f in sorted(families_for_count):
            families[f] += 1

        per_doc.append({
            'paper_id': pid,
            'year': year,
            'role': role,
            'chunks': n,
            'topic_tags': ';'.join(tags),
            'material_family': ';'.join(family_tags),
            'title': row.get('title', ''),
        })
    return {
        'n_papers': len(meta),
        'n_chunks': len(chunks),
        'topics': dict(topics),
        'families': dict(families),
        'roles': dict(roles),
        'years': dict(years),
        'per_document': per_doc,
        'topic_assignments_are_multilabel': True,
        'classification': 'curated metadata; no automatic inferred topics',
    }


SHOW_AXES = False


def set_rcparams():
    from matplotlib import font_manager
    for name in ('arial.ttf', 'arialbd.ttf'):
        path = Path('/mnt/c/Windows/Fonts') / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    font_manager.findfont('Arial', fallback_to_default=False)
    plt.rcParams.update({
        'font.family': 'Arial',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
    })


def style_axes(ax, grid_axis='x', labelsize=11):
    ax.set_facecolor('white')
    for side in ['top', 'right', 'left', 'bottom']:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='both', length=0, labelsize=16, pad=5)
    ax.grid(False)
    if SHOW_AXES:
        for side in ('left', 'bottom'):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(INK)
            ax.spines[side].set_linewidth(1.15)
        ax.tick_params(length=4, color=INK)
    ax.set_axisbelow(True)


def save_svg(fig: plt.Figure, path: Path):
    fig.savefig(path, format='svg', facecolor=BG, bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), dpi=350, facecolor=BG, bbox_inches='tight')
    pdf_dir = path.parent / '_eps_source'
    pdf_dir.mkdir(exist_ok=True)
    fig.savefig(pdf_dir / path.with_suffix('.pdf').name, facecolor=BG, bbox_inches='tight')
    plt.close(fig)


def panel_letter(ax, letter: str, fontsize: int = 22):
    ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=fontsize, fontweight='bold', color=INK, va='bottom', ha='left')


LABEL_ORDER = {key: i for i, key in enumerate(LABELS)}


def label_order_pairs(counts: dict) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda kv: LABEL_ORDER.get(kv[0], len(LABEL_ORDER)))


def draw_panel_a(ax, summary: dict, show_letter: bool = False):
    if show_letter:
        panel_letter(ax, 'a', fontsize=16)
    pairs = label_order_pairs(summary['topics'])
    if not pairs:
        ax.text(0.5, 0.5, 'No curated topic tags', transform=ax.transAxes, ha='center', va='center', color=MUTED, fontsize=16)
        return
    labs = [pretty(k) for k, _ in pairs]
    nums = [v for _, v in pairs]
    y = np.arange(len(nums))
    colors = [COLORS[i % len(COLORS)] for i in range(len(nums))]

    ax.hlines(y=y, xmin=0, xmax=nums, color=colors, lw=3.0, alpha=0.7)
    ax.scatter(nums, y, c=colors, s=95, zorder=6)

    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.invert_yaxis()
    ##ax.set_xlim(0, max(nums) * 1.28)
    for yy, v in enumerate(nums):
        ax.text(v + 1.2, yy, str(v), va='center', ha='left', color=INK, fontsize=16, weight='bold')
    ax.set_xlabel('Number of publications', fontsize=16)
    style_axes(ax, grid_axis='x', labelsize=12)
    ##
    ax.spines['bottom'].set_visible(True)
    ax.spines['bottom'].set_color(INK)
    ax.spines['bottom'].set_linewidth(1.15)
    ax.set_xlim(left=0, right=60)
    
def draw_panel_b(ax, summary: dict, show_letter: bool = False):
    if show_letter:
        panel_letter(ax, 'b', fontsize=16)
    pairs = label_order_pairs(summary['families'])
    if not pairs:
        ax.text(0.5, 0.5, 'No material-family labels', transform=ax.transAxes, ha='center', va='center', color=MUTED, fontsize=16)
        return
    labs = [pretty(k) for k, _ in pairs]
    nums = [v for _, v in pairs]
    y = np.arange(len(nums))
    colors = [COLORS[(i + 3) % len(COLORS)] for i in range(len(nums))]

    ax.hlines(y=y, xmin=0, xmax=nums, color=colors, lw=3.0, alpha=0.7)
    ax.scatter(nums, y, c=colors, s=95, zorder=6)

    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.invert_yaxis()
    ##ax.set_xlim(0, max(nums) * 1.28)
    for yy, v in enumerate(nums):
        ax.text(v + 1.2, yy, str(v), va='center', ha='left', color=INK, fontsize=16, weight='bold')
    ax.set_xlabel('Number of publications', fontsize=16)
    style_axes(ax, grid_axis='x', labelsize=13)
    ##
    ax.spines['bottom'].set_visible(True)
    ax.spines['bottom'].set_color(INK)
    ax.spines['bottom'].set_linewidth(1.15)
    ax.set_xlim(left=0, right=60)
   
    
def draw_panel_c(ax, summary: dict, show_letter: bool = False):
    if show_letter:
        panel_letter(ax, 'c', fontsize=16)
    vals = np.array([d['chunks'] for d in summary['per_document']], dtype=int)
    if len(vals) == 0:
        ax.text(0.5, 0.5, 'No indexed documents', transform=ax.transAxes, ha='center', va='center', color=MUTED, fontsize=16)
        return
    if len(vals) <= 15:
        ordered = sorted(summary['per_document'], key=lambda d: d['paper_id'])
        xs = np.arange(len(ordered))
        colors = [ROLE_COLORS.get(d['role'], ROLE_COLORS['unreviewed']) for d in ordered]
        ax.bar(xs, [d['chunks'] for d in ordered], color=colors, width=0.74)
        ax.set_xticks(xs)
        ax.set_xticklabels([d['paper_id'] for d in ordered], rotation=45, ha='right', fontsize=12)
        ax.set_ylabel('Indexed text segments', fontsize=16)
    else:
        bins = np.histogram_bin_edges(vals, bins='auto')
        if len(bins) > 14:
            bins = np.linspace(vals.min(), vals.max() + 1, 14)
        if len(bins) < 2:
            bins = np.array([vals.min() - 0.5, vals.max() + 0.5])
        ax.hist(vals, bins=bins, color=COLORS[6], edgecolor='white', linewidth=1.4)
        ax.set_xlabel('Text segments per publication', fontsize=16)
        ax.set_ylabel('Number of publications', fontsize=16)
    style_axes(ax, grid_axis='y', labelsize=14)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.spines['left'].set_visible(True)
    ax.spines['left'].set_color(INK)
    ax.spines['left'].set_linewidth(1.15)
    #ax.spines['bottom'].set_visible(True)
    #ax.spines['bottom'].set_color(INK)
    #ax.spines['bottom'].set_linewidth(1.15)
    ax.set_ylim(bottom=0)


def document_embedding_inputs(meta: list[dict], max_chunks_per_paper: int):
    inputs: list[str] = []
    spans: list[tuple[int, int]] = []
    for row in meta:
        start = len(inputs)
        title = (row.get('title') or '').strip()
        if title:
            inputs.append(title)
        chunks = row.get('_paper_chunks', [])
        if max_chunks_per_paper > 0 and len(chunks) > max_chunks_per_paper:
            indices = np.linspace(0, len(chunks) - 1, max_chunks_per_paper, dtype=int)
            chunks = [chunks[i] for i in indices]
        for c in chunks:
            txt = (c.get('text') or '').strip()
            if txt:
                inputs.append(txt)
        if len(inputs) == start:
            raise ValueError(f'No title or text chunks for paper {row["paper_id"]}')
        spans.append((start, len(inputs)))
    return inputs, spans


def build_document_embeddings(meta: list[dict], embedding_model: str, batch_size: int = 32,
                              max_chunks_per_paper: int = 20, cache_path: Path | None = None, rebuild_cache: bool = False) -> np.ndarray:
    inputs, spans = document_embedding_inputs(meta, max_chunks_per_paper)
    paper_ids = [r['paper_id'] for r in meta]
    fingerprint_payload = {
        'version': 1,
        'model': embedding_model,
        'max_chunks_per_paper': max_chunks_per_paper,
        'paper_ids': paper_ids,
        'inputs': inputs,
        'spans': spans,
    }
    fp = hashlib.sha256(json.dumps(fingerprint_payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()

    if cache_path is not None and cache_path.exists() and not rebuild_cache:
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                if saved.get('fingerprint', '') == fp:
                    vecs = saved['embeddings']
                    print(f'[Embedding cache] HIT: {cache_path} ({vecs.shape[0]} documents, {vecs.shape[1]} dim)')
                    return vecs
            print('[Embedding cache] fingerprint mismatch, recomputing')
        except Exception as e:
            print(f'[Embedding cache] read failed: {e}, recomputing')

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError('Install sentence-transformers: pip install sentence-transformers') from exc
    print(f'[Embedding] encoding {len(inputs)} text pieces')
    model = SentenceTransformer(embedding_model)
    piece_emb = model.encode(inputs, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)

    doc_emb = []
    for s, e in spans:
        avg = piece_emb[s:e, :].mean(axis=0, keepdims=True)
        avg = normalize(avg, norm='l2')
        doc_emb.append(avg)
    doc_emb = np.vstack(doc_emb).astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + '.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f, embeddings=doc_emb, fingerprint=fp,
                                model=embedding_model, paper_ids=np.array(paper_ids, dtype=str))
        tmp.replace(cache_path)
        print(f'[Embedding cache] saved to {cache_path}')
    return doc_emb


def build_topic_network(meta: list[dict], embedding_model: str, batch_size: int = 32,
                        max_chunks_per_paper: int = 20, neighbors: int = 3,
                        cache_path: Path | None = None, rebuild_cache: bool = False) -> dict:

    n = len(meta)
    if n == 0:
        return {'coords': np.zeros((0, 2)), 'labels': np.array([], dtype=int),
                'paper_ids': [], 'cluster_terms': [], 'edges': [], 'similarity': np.zeros((0, 0))}
    paper_ids = [r['paper_id'] for r in meta]
    X = build_document_embeddings(meta, embedding_model, batch_size, max_chunks_per_paper, cache_path, rebuild_cache)
    if n == 1:
        return {'coords': np.zeros((1, 2)), 'labels': np.array([0]), 'paper_ids': paper_ids,
                'cluster_terms': ['Cluster 1'], 'edges': [], 'similarity': np.zeros((1, 1))}

    k = min(n, 4)
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X)


    term_names = []
    for j in range(k):
        tag_counter = Counter()
        for i, row in enumerate(meta):
            if labels[i] == j:
                tags = set(split_tags(row.get('property_tags', '')))
                tag_counter.update(tags)
        top4 = tag_counter.most_common(4)
        if top4:
            name_parts = [pretty(t) for t, _ in top4]
            cluster_name = ' / '.join(name_parts)
        else:
            cluster_name = f'Cluster {j+1}'
        term_names.append(cluster_name)


    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0.0)
    edges = {}
    for i in range(n):
        order = np.argsort(-sim[i, :])
        for j in order[:min(neighbors, n - 1)]:
            w = float(sim[i, j])
            if w <= 0:
                continue
            a, b = sorted((i, j))
            edges[(a, b)] = max(edges.get((a, b), 0.0), w)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for (i, j), w in edges.items():
        G.add_edge(i, j, weight=max(w, 0.01))
    if G.number_of_edges() == 0:
        for i in range(n - 1):
            G.add_edge(i, i + 1, weight=0.01)

    pos = nx.spring_layout(G, seed=42, iterations=250, k=1.8 / np.sqrt(max(n, 2)), weight='weight', scale=1.0)
    coords = np.array([pos[i] for i in range(n)])
    coords -= coords.mean(axis=0)
    if n > 2:
        coords[:, 0] *= 1.10
        coords[:, 1] *= 0.94

    return {
        'coords': coords,
        'labels': labels,
        'paper_ids': paper_ids,
        'cluster_terms': term_names,
        'edges': [(i, j, w) for (i, j), w in edges.items()],
        'similarity': sim,
    }


def draw_panel_d(ax, graph: dict, meta: list[dict], show_letter: bool = False):
    if show_letter:
        panel_letter(ax, 'd')
    ax.set_facecolor('white')
    ax.axis('off')
    coords, labels = graph['coords'], graph['labels']
    n = len(coords)
    if n == 0:
        return
    if n == 1:
        ax.scatter(coords[:, 0], coords[:, 1], s=120, c=COLORS[0])
        return
    xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
    ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
    xr = max(xmax - xmin, 0.1)
    yr = max(ymax - ymin, 0.1)
    ax.set_xlim(xmin - 0.15 * xr, xmax + 0.15 * xr)
    ax.set_ylim(ymin - 0.17 * yr, ymax + 0.18 * yr)

    for c in sorted(set(labels)):
        pts = coords[labels == c]
        col = COLORS[c % len(COLORS)]
        if len(pts) >= 2:
            center = pts.mean(axis=0)
            std = np.maximum(pts.std(axis=0), np.array([0.07 * xr, 0.07 * yr]))
            from matplotlib.patches import Ellipse
            halo = Ellipse(center,
                           width=np.clip(3 * std[0], 0.16 * xr, 0.48 * xr),
                           height=np.clip(3 * std[1], 0.14 * yr, 0.46 * yr),
                           facecolor=col, edgecolor='none', alpha=0.043, zorder=0)
            ax.add_patch(halo)

    edge_weights = [w for _, _, w in graph['edges']]
    vmax = max(edge_weights) if edge_weights else 1.0
    for idx, (i, j, w) in enumerate(sorted(graph['edges'], key=lambda r: r[2])):
        p1 = coords[i]
        p2 = coords[j]
        same = labels[i] == labels[j]
        col = COLORS[labels[i] % len(COLORS)] if same else '#A3B1C4'
        rad = (0.14 + 0.11 * (idx % 4)) * (1 if (i + j) % 2 else -1)
        from matplotlib.patches import FancyArrowPatch
        edge = FancyArrowPatch(p1, p2, arrowstyle='-',
                               connectionstyle=f'arc3,rad={rad}',
                               linewidth=0.34 + 1.05 * (w / vmax),
                               color=col, alpha=0.24 if same else 0.13, zorder=1)
        ax.add_patch(edge)

    counts = np.array([int(r.get('count_from_index', 0)) for r in meta])
    size = 33 + 90 * np.sqrt((counts + 1) / (counts.max() + 1))
    for c in sorted(set(labels)):
        mask = labels == c
        col = COLORS[c % len(COLORS)]
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size[mask] * 5.0, color=col, alpha=0.045, zorder=2)
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size[mask] * 1.8, color=col, alpha=0.14, zorder=3)
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size[mask], color=col, alpha=0.95, edgecolor='white', linewidth=1.0, zorder=4)

    from matplotlib.lines import Line2D
    handles = []
    for c in sorted(set(labels)):
        lab = graph['cluster_terms'][c]
        col = COLORS[c % len(COLORS)]
        handles.append(Line2D([0], [0], marker='o', linestyle='', markersize=8, markerfacecolor=col, markeredgecolor='white', label=' / '.join(lab.split(' / ')[:2]) + '\n' + ' / '.join(lab.split(' / ')[2:]) if len(lab.split(' / ')) > 2 else lab))
    ncol = 2 if len(handles) <= 8 else 3
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.075), borderaxespad=0,
              ncol=ncol, fontsize=15, frameon=False, labelcolor=INK, columnspacing=1.1, handletextpad=0.25)


def make_panel_a(summary: dict, output: Path):
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    draw_panel_a(ax, summary, show_letter=False)
    fig.tight_layout()
    save_svg(fig, output / 'Figure_2a_Property_Coverage.svg')


def make_panel_b(summary: dict, output: Path):
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    draw_panel_b(ax, summary, show_letter=False)
    fig.tight_layout()
    save_svg(fig, output / 'Figure_2b_Material_System_Coverage.svg')


def make_panel_c(summary: dict, output: Path):
    #fig, ax = plt.subplots(figsize=(7.2, 5.4))
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    draw_panel_c(ax, summary, show_letter=False)
    fig.tight_layout()
    save_svg(fig, output / 'Figure_2c_Text_Segment_Distribution.svg')


def make_panel_d(meta: list[dict], graph: dict, output: Path):
    fig, ax = plt.subplots(figsize=(9.4, 6.8))
    draw_panel_d(ax, graph, meta, show_letter=False)
    fig.tight_layout()
    save_svg(fig, output / 'Figure_2d_Topic_Clustering.svg')


def make_combined(summary: dict, meta: list[dict], topic_graph: dict, output: Path):
    fig = plt.figure(figsize=(19.2, 12), facecolor='white')
    ax_a = fig.add_axes([.143, .585, .324, .337])
    #ax_b = fig.add_axes([.647, .585, .324, .337])
    ax_b = fig.add_axes([.667, .585, .324, .337])
    #ax_c = fig.add_axes([.143, .143, .324, .335])
    ax_c = fig.add_axes([.103, .103, .324, .335])
    #ax_d = fig.add_axes([.627, .164, .360, .314])
    ax_d = fig.add_axes([.587, .164, .360, .314])
    draw_panel_a(ax_a, summary)
    draw_panel_b(ax_b, summary)
    draw_panel_c(ax_c, summary)
    draw_panel_d(ax_d, topic_graph, meta)
    for x, y, letter in ((.028, .952, 'a'), (.514, .952, 'b'),
                         (.028, .505, 'c'), (.514, .505, 'd')):
        fig.text(x, y, letter, fontsize=26, weight='bold', color=INK, va='baseline')
    save_svg(fig, output / 'Figure_2_Combined.svg')


def export_tables(summary: dict, topic_graph: dict, output: Path):
    def write_csv(name, rows, fields):
        with (output / name).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write_csv('fig2_per_paper.csv', summary['per_document'],
              ['paper_id', 'year', 'role', 'chunks', 'topic_tags', 'material_family', 'title'])
    write_csv('fig2_topic_counts.csv',
              [{'topic': k, 'display': pretty(k), 'n_papers': v} for k, v in summary['topics'].items()],
              ['topic', 'display', 'n_papers'])
    write_csv('fig2_family_counts.csv',
              [{'material_family': k, 'display': pretty(k), 'n_papers': v} for k, v in summary['families'].items()],
              ['material_family', 'display', 'n_papers'])

    topic_rows = []
    for pid, x, y, cid, lab in zip(topic_graph['paper_ids'], topic_graph['coords'][:, 0], topic_graph['coords'][:, 1], topic_graph['labels'], topic_graph['cluster_terms']):
        topic_rows.append({'paper_id': pid, 'cluster_id': int(cid), 'cluster_label': lab, 'x': float(x), 'y': float(y)})
    write_csv('fig2_topic_network_nodes.csv', topic_rows, ['paper_id', 'cluster_id', 'cluster_label', 'x', 'y'])
    write_csv('fig2_topic_network_edges.csv',
              [{'paper_id_1': topic_graph['paper_ids'][i], 'paper_id_2': topic_graph['paper_ids'][j], 'similarity': w} for i, j, w in topic_graph['edges']],
              ['paper_id_1', 'paper_id_2', 'similarity'])


def run(index: Path, output: Path, embedding_model: str, batch_size: int, max_chunks_per_paper: int,
        cache_path: Path | None = None, rebuild_cache: bool = False):
    set_rcparams()
    metadata, chunks, issues = load(index)
    summary = summarize(metadata, chunks)
    summary['quality_issues'] = issues
    output.mkdir(parents=True, exist_ok=True)
    for obsolete in (
        'Figure_2c_Material_System_Network.svg',
        'Figure_2e_Text_Segment_Distribution.svg',
        'fig2_material_network_nodes.csv',
        'fig2_material_network_edges.csv',
    ):
        (output / obsolete).unlink(missing_ok=True)

    make_panel_a(summary, output)
    make_panel_b(summary, output)
    make_panel_c(summary, output)

    if cache_path is None:
        cache_path = output / 'fig2_document_embeddings.npz'
    topic_graph = build_topic_network(metadata, embedding_model, batch_size, max_chunks_per_paper, neighbors=3,
                                      cache_path=cache_path, rebuild_cache=rebuild_cache)
    make_panel_d(metadata, topic_graph, output)

    make_combined(summary, metadata, topic_graph, output)
    export_tables(summary, topic_graph, output)

    summary['topic_network_method'] = 'SentenceTransformer document embeddings; KMeans clustering; cosine nearest neighbors'
    summary['embedding_model'] = embedding_model
    summary['embedding_cache'] = str(cache_path)
    (output / 'fig2_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'Saved all figures and tables to {output.resolve()}')
    print(f'Corpus: {summary["n_papers"]} papers, {summary["n_chunks"]} chunks')


def resolve_embedding_model(model_arg: str | None, index: Path) -> str:
    if model_arg:
        return model_arg
    candidates = [
        Path('models/all-MiniLM-L6-v2'),
        Path('models/sentence-transformers/all-MiniLM-L6-v2'),
        index / 'models/all-MiniLM-L6-v2',
    ]
    for p in candidates:
        if p.exists() and (p / 'modules.json').exists():
            return str(p)
    return 'sentence-transformers/all-MiniLM-L6-v2'


def main():
    ap = argparse.ArgumentParser(description='Generate Figure 2 panels a–d (text-segment distribution is panel c)')
    ap.add_argument('--index', required=True, type=Path, help='Folder containing literature_metadata.csv and chunks.jsonl')
    ap.add_argument('--output', default=Path('figures/fig2'), type=Path)
    ap.add_argument('--embedding-model', default=None, help='SentenceTransformer model name or local path')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--embedding-cache', type=Path, default=None)
    ap.add_argument('--rebuild-embeddings', action='store_true')
    ap.add_argument('--max-chunks-per-paper', type=int, default=20, help='Evenly sampled chunks per paper, 0 = use all')
    ap.add_argument('--axes', action='store_true', help='Show left and bottom axes')
    args = ap.parse_args()
    global SHOW_AXES
    SHOW_AXES = args.axes
    model = resolve_embedding_model(args.embedding_model, args.index)
    print(f'Embedding model: {model}')
    run(args.index, args.output, model, args.batch_size, args.max_chunks_per_paper,
        args.embedding_cache, args.rebuild_embeddings)


if __name__ == '__main__':
    main()





