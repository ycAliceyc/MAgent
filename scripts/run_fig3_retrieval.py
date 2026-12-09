#!/usr/bin/env python3

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sys
import numpy as np
from pathlib import Path

# Support placing this script either at the project root or in scripts/.
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE if (HERE / 'rag').is_dir() else HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.retrieval import LiteratureRetriever
from rag.shared_retrieval import build_query, search_property

DEFAULT_EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
# Retrieval depth per target: retained for downstream Fig. 4 evidence mapping.
DEFAULT_TOP_K = 60
# Plotting depth per target: only these ranks appear in Fig. 3 panels.
DEFAULT_PLOT_TOP_K = 30
TARGETS = ('band_gap', 'formation_energy')
PATTERNS = [
    re.compile(r'(?im)^\s*(references|bibliography|literature cited)\s*$'),
    re.compile(r'(?im)^\s*\[\s*\d+\s*\]\s+[A-Z]'),
    re.compile(r'(?i)doi\s*:\s*10\.\d{4,9}/'),
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def bibliographic_flag(text: str) -> bool:
    """Conservative warning, not automatic evidence exclusion."""
    return any(p.search(text) for p in PATTERNS)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_embedding_model(model_arg: str | None, index: Path) -> str:
    """Follow Fig 2's default resolution without enabling lexical-only retrieval."""
    if model_arg:
        return model_arg
    candidates = [
        PROJECT_ROOT / 'models' / 'all-MiniLM-L6-v2',
        PROJECT_ROOT / 'models' / 'sentence-transformers' / 'all-MiniLM-L6-v2',
        index / 'models' / 'all-MiniLM-L6-v2',
    ]
    for candidate in candidates:
        if candidate.is_dir() and (candidate / 'modules.json').exists():
            return str(candidate.resolve())
    return DEFAULT_EMBEDDING_MODEL


class QueryEmbeddingCache:
    """Cache query vectors; the retriever independently caches corpus chunk vectors."""
    def __init__(self, encoder, model_name: str, directory: Path):
        self.encoder = encoder
        self.model_name = model_name
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def encode(self, sentences, *args, **kwargs):
        if not isinstance(sentences, (list, tuple)) or len(sentences) != 1 or args:
            return self.encoder.encode(sentences, *args, **kwargs)
        query = sentences[0]
        if not isinstance(query, str):
            return self.encoder.encode(sentences, *args, **kwargs)
        # The project retriever uses normalize_embeddings=True and no other options.
        if set(kwargs) - {'normalize_embeddings'}:
            return self.encoder.encode(sentences, *args, **kwargs)
        normalize_query = bool(kwargs.get('normalize_embeddings', False))
        key = hashlib.sha256(json.dumps({
            'model': self.model_name,
            'query': query,
            'normalize_embeddings': normalize_query,
            'cache_version': 1,
        }, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
        path = self.directory / f'{key}.npy'
        if path.is_file():
            try:
                vec = np.load(path, allow_pickle=False)
                dim = self.encoder.get_sentence_embedding_dimension()
                if vec.ndim == 2 and vec.shape[0] == 1 and vec.shape[1] == dim and np.isfinite(vec).all():
                    self.hits += 1
                    print('[Query embedding] HIT:', path.name)
                    return vec
            except (OSError, ValueError):
                pass
        vec = np.asarray(self.encoder.encode(sentences, *args, **kwargs))
        if vec.ndim != 2 or vec.shape[0] != 1:
            raise ValueError('Unexpected query embedding shape')
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.save(f, vec)
        temp.replace(path)
        self.misses += 1
        print('[Query embedding] SAVED:', path.name)
        return vec


def run(index: Path, output: Path, *, k: int = DEFAULT_TOP_K,
        plot_k: int = DEFAULT_PLOT_TOP_K,
        material_context: str = 'lead-free halide single and double perovskites',
        embedding_model: str | None = None,
        property_filter: bool = False,
        query_cache: Path | None = None) -> dict:
    if k < 1 or plot_k < 1:
        raise ValueError('--top-k and --plot-top-k must both be >= 1')
    if plot_k > k:
        raise ValueError('--plot-top-k must not exceed --top-k')
    index = index.resolve()
    required = [index / 'chunks.jsonl', index / 'literature_metadata.csv']
    if any(not p.is_file() for p in required):
        raise FileNotFoundError(f'Missing RAG index file(s): {required}')
    output.mkdir(parents=True, exist_ok=True)
    embedding_model = resolve_embedding_model(embedding_model, index)
    print(f'[Embedding model] {embedding_model}')

    # Pure TF-IDF-only retrieval is deliberately disabled for Fig 3.
    # The existing LiteratureRetriever loads corpus-level segment embeddings
    # through rag.embeddings.load_embeddings(), verifying the corpus signature.
    # If absent/invalid it builds and persists the vectors automatically.
    retrieval = LiteratureRetriever(index, semantic_model=embedding_model)
    if retrieval.semantic_matrix is None or retrieval.encoder is None:
        raise RuntimeError('Fig 3 requires semantic embeddings; pure TF-IDF is disabled')
    if query_cache is None:
        query_cache = output / 'query_embedding_cache'
    query_encoder = QueryEmbeddingCache(retrieval.encoder, embedding_model, query_cache)
    retrieval.encoder = query_encoder
    print('[Corpus embedding] Loaded/created verified chunk embedding index')
    
    evidence_rows = []
    query_rows = []
    summary = {}
    for target in TARGETS:
        query = build_query(target, material_context)
        _, results = search_property(retrieval,target=target,material_context=material_context,top_k=k,property_filter=property_filter)
        query_rows.append({'target': target, 'query': query, 'top_k': k,
                           'property_filter_enabled': property_filter,
                           'retrieval_mode': 'hybrid_embedding_tfidf'})
        '''for rank, rec in enumerate(results, start=1):
            evidence_rows.append({
                'target': target, 'rank': rank, 'paper_id': rec['paper_id'],
                'chunk_id': rec['chunk_id'], 'page': rec.get('page'),
                'title': rec.get('title') or '', 'doi': rec.get('doi') or '',
                'corpus_role': rec.get('corpus_role') or '',
                'lexical_score': rec['lexical_score'],
                'semantic_score': rec['semantic_score'] if rec['semantic_score'] is not None else '',
                'combined_score': rec['combined_score'],
                'possible_bibliography': bibliographic_flag(rec['text']),
                'excerpt': re.sub(r'\s+', ' ', rec['text'])[:600],
            })'''
        out_rank = 0
        for _, rec in enumerate(results, start=1):
            if rec.get("corpus_role") == "contrast_candidate":
                continue
            out_rank += 1
            evidence_rows.append({
                'target': target, 'rank': out_rank,  
                'paper_id': rec['paper_id'],
                'chunk_id': rec['chunk_id'], 'page': rec.get('page'),
                'title': rec.get('title') or '', 'doi': rec.get('doi') or '',
                'corpus_role': rec.get('corpus_role') or '',
                'lexical_score': rec['lexical_score'],
                'semantic_score': rec['semantic_score'] if rec['semantic_score'] is not None else '',
                'combined_score': rec['combined_score'],
                'possible_bibliography': bibliographic_flag(rec['text']),
                'excerpt': re.sub(r'\s+', ' ', rec['text'])[:600],
            })
        summary[target] = {
            'retrieved_chunks': len(results),
            'unique_source_papers': len({r['paper_id'] for r in results}),
            'possible_bibliography_flags': sum(bibliographic_flag(r['text']) for r in results),
        }
    # Full pool is retained for Fig. 4; plotting sees only rank <= plot_k.
    plot_rows = [r for r in evidence_rows if r['rank'] <= plot_k]

    def calculate_overlap(rows):
        ids = {t: {r['chunk_id'] for r in rows if r['target'] == t} for t in TARGETS}
        papers = {t: {r['paper_id'] for r in rows if r['target'] == t} for t in TARGETS}
        return {
            'shared_chunks': len(ids[TARGETS[0]] & ids[TARGETS[1]]),
            'band_gap_only_chunks': len(ids[TARGETS[0]] - ids[TARGETS[1]]),
            'formation_energy_only_chunks': len(ids[TARGETS[1]] - ids[TARGETS[0]]),
            'shared_papers': len(papers[TARGETS[0]] & papers[TARGETS[1]]),
            'band_gap_only_papers': len(papers[TARGETS[0]] - papers[TARGETS[1]]),
            'formation_energy_only_papers': len(papers[TARGETS[1]] - papers[TARGETS[0]]),
        }

    overlap = calculate_overlap(plot_rows)
    full_overlap = calculate_overlap(evidence_rows)

    manifest = {
        'method': 'Existing LiteratureRetriever.search and feature_agent.build_query',
        'retrieval_mode': 'hybrid_embedding_tfidf',
        'embedding_model': embedding_model,
        'corpus_embedding_cache': 'rag.embeddings persistent verified chunk index',
        'query_embedding_cache': str(query_cache),
        'query_cache_hits': query_encoder.hits,
        'query_cache_misses': query_encoder.misses,
        'k': k,
        'retrieval_top_k': k,
        'plot_top_k': plot_k,
        'full_evidence_file': 'retrieved_evidence.jsonl',
        'plot_evidence_file': 'retrieved_evidence.csv',
        'full_evidence_csv': 'retrieved_evidence_full.csv',
        'fig4_evidence_reference': 'Join full evidence chunk_id to literature/chunks.jsonl for complete text',
        'property_filter_enabled': property_filter,
        'material_context': material_context,
        'candidate_chunks': len(retrieval.chunks),
        'candidate_papers': len({c['paper_id'] for c in retrieval.chunks}),
        'index_hashes': {p.name: file_sha256(p) for p in required},
        'queries': query_rows,
        'per_target': summary,
        'overlap_at_k': overlap,  # Fig. 3 plotting subset only
        'overlap_at_retrieval_k': full_overlap,
        'bibliography_note': 'Bibliography flag is a review cue, not a verified section label; results are not removed.',
        'interpretation': 'Retrieval relevance only; not LLM accuracy, predictive performance or descriptor importance.',
    }
    fields = ['target', 'rank', 'paper_id', 'chunk_id', 'page', 'title', 'doi', 'corpus_role',
              'lexical_score', 'semantic_score', 'combined_score', 'possible_bibliography', 'excerpt']
    write_csv(output / 'retrieved_evidence.csv', plot_rows, fields)
    write_csv(output / 'retrieved_evidence_full.csv', evidence_rows, fields)
    write_csv(output / 'queries.csv', query_rows,
              ['target', 'query', 'top_k', 'property_filter_enabled', 'retrieval_mode'])
    with (output / 'retrieved_evidence.jsonl').open('w', encoding='utf-8') as f:
        for r in evidence_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    manifest['full_evidence_sha256'] = file_sha256(output / 'retrieved_evidence.jsonl')
    manifest['plot_evidence_sha256'] = file_sha256(output / 'retrieved_evidence.csv')
    (output / 'retrieval_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(f'[Evidence] Full per-target top-{k}: retrieved_evidence.jsonl (Fig. 4 input)')
    print(f'[Evidence] Plot per-target top-{plot_k}: retrieved_evidence.csv (Fig. 3 input)')
    print(json.dumps({'output': str(output.resolve()), 'candidate_papers': manifest['candidate_papers'],
                      'candidate_chunks': manifest['candidate_chunks'],
                      'per_target': summary, 'overlap_at_k': overlap}, indent=2, ensure_ascii=False))
    return manifest


def main():
    p = argparse.ArgumentParser(description='Run Figure 3 retrieval experiment only (no plotting)')
    p.add_argument('--index', type=Path, default=Path('literature'))
    p.add_argument('--output', type=Path, default=Path('results/fig3'))
    p.add_argument('--top-k', type=int, default=DEFAULT_TOP_K,
                   help='Retrieval depth per target; full evidence for Fig. 4')
    p.add_argument('--plot-top-k', type=int, default=DEFAULT_PLOT_TOP_K,
                   help='Number of ranked chunks per target displayed in Fig. 3')
    p.add_argument('--material-context', default='lead-free halide single and double perovskites')
    p.add_argument('--embedding-model', default=None, help='Model or local path; defaults to Fig 2 model')
    p.add_argument('--query-cache', type=Path, default=None, help='Optional directory for reusable query embeddings')
    p.add_argument('--property-filter', action='store_true',
                   help='Optional metadata-assisted filtering; NOT recommended for the primary comparison')
    a = p.parse_args()
    run(a.index, a.output, k=a.top_k, plot_k=a.plot_top_k,
        material_context=a.material_context,
        embedding_model=a.embedding_model, property_filter=a.property_filter,
        query_cache=a.query_cache)


if __name__ == '__main__':
    main()
