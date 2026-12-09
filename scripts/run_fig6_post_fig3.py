#!/usr/bin/env python3

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / 'rag').is_dir() else HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.feature_workflow import run_pipeline
from rag.recommendation import TARGETS
from rag.shared_retrieval import build_query

DEFAULT_TOP_K = 60
DEFAULT_FIG3_RESULTS = 'results/fig3'

DEFAULT_FEATURE_NUMBER = 10
DEFAULT_CANDIDATES = 150

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


class FrozenFig3Retriever:
    def __init__(self, index: Path, fig3_results: Path, targets: list[str],
                 material_context: str, top_k: int):
        index, fig3_results = Path(index), Path(fig3_results)
        manifest_path = fig3_results / 'retrieval_manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        fig3_k = manifest.get('retrieval_top_k', manifest.get('k'))
        if fig3_k is None or int(fig3_k) != top_k:
            raise ValueError(f'Fig. 3 retrieval Top-k={fig3_k}, Fig. 6 --top-k={top_k}; values must match')
        if manifest.get('material_context') != material_context:
            raise ValueError('Fig. 3 and Fig. 6 material_context differ')

        for name in ('chunks.jsonl', 'literature_metadata.csv'):
            source = index / name
            if not source.is_file():
                raise FileNotFoundError(source)
            expected = manifest.get('index_hashes', {}).get(name)
            if not expected:
                raise ValueError(f'Fig. 3 manifest lacks required index hash: {name}')
            if sha256(source) != expected:
                raise ValueError(f'Fig. 3 frozen corpus hash mismatch: {name}')
        
        originals = {}
        for raw in load_jsonl(index / 'chunks.jsonl'):
            chid = str(raw['chunk_id'])
            if chid in originals:
                raise ValueError(f'Duplicate corpus chunk_id: {chid}')
            originals[chid] = raw     

        pool_path = fig3_results / 'retrieved_evidence.jsonl'
        pool = load_jsonl(pool_path)
        self.pool_path = pool_path
        self.pool_hash = sha256(pool_path)
        self.manifest = manifest
        self.model_name = manifest.get('embedding_model')
        self.queries = {build_query(t, material_context): t for t in targets}
        if len(self.queries) != len(targets):
            raise ValueError('Two target queries are identical; cannot freeze by query')
        self.by_target = defaultdict(list)
        seen = set()
        for rec in pool:
            target = rec.get('target')
            if target not in targets:
                continue
            chid = str(rec.get('chunk_id', ''))
            key = (target, chid)
            if key in seen:
                raise ValueError(f'Duplicate Fig. 3 evidence: {key}')
            seen.add(key)
            if chid not in originals:
                raise ValueError(f'Unknown Fig. 3 chunk_id: {chid}')
            original = originals[chid]
            if str(original.get('paper_id')) != str(rec.get('paper_id')):
                raise ValueError(f'Paper ID mismatch for {chid}')
            page = rec.get('page')
            if page is not None and str(page) != str(original.get('page')):
                raise ValueError(f'Page mismatch for {chid}')
            text = original.get('text')
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'Empty original text for {chid}')
            if rec.get('text') is not None and rec['text'] != text:
                raise ValueError(f'Frozen evidence text differs from corpus for {chid}')
            if rec.get('rank') is None:
                raise ValueError(f'Missing Fig. 3 rank for {chid}')
            rank = int(rec['rank'])
            if rank < 1 or rank > top_k:
                raise ValueError(f'Invalid Fig. 3 rank for {target}/{chid}: {rank}')
            self.by_target[target].append({
                'chunk_id': chid, 'paper_id': original['paper_id'],
                'page': original.get('page'), 'text': text,
                'title': rec.get('title') or '',
                'doi': rec.get('doi') or '',
                'corpus_role': rec.get('corpus_role') or '',
                'lexical_score': float(rec.get('lexical_score') or 0),
                'semantic_score': (float(rec['semantic_score'])
                                   if rec.get('semantic_score') not in (None, '') else None),
                'combined_score': float(rec.get('combined_score') or 0),
                '_frozen_rank': rank,
            })
        for target in targets:
            self.by_target[target].sort(key=lambda r: r['_frozen_rank'])
            ranks = [r['_frozen_rank'] for r in self.by_target[target]]
            if not ranks or ranks != list(range(1, len(ranks) + 1)):
                raise ValueError(f'Fig. 3 target {target}: missing or discontinuous evidence ranks')
            print(f'{target}: {len(ranks)} complete chunks loaded')
        self.encoder = object()

    def search(self, query: str, *, k: int = 8, property_filter=None, **kwargs):
        
        if property_filter is not None:
            raise ValueError('Fig. 6 property filtering is forbidden for Fig. 3 evidence')
        target = self.queries.get(query)
        if target is None:
            raise ValueError('Unrecognized query: differs from the Fig. 3 query')
        if k < 1:
            raise ValueError('k must be >= 1')
        return [{key: value for key, value in r.items() if key != '_frozen_rank'}
                for r in self.by_target[target][:k]]     

        
def main():
    script_start_time = time.time()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', default='literature')
    p.add_argument('--fig3-results', default=DEFAULT_FIG3_RESULTS)
    p.add_argument('--output', default='results/fig6')
    p.add_argument('--targets', nargs='+', choices=TARGETS,
                   default=['band_gap', 'formation_energy'])
    p.add_argument('--material-context', default='lead-free halide single and double perovskites') ##
    p.add_argument('--embedding-model', default=None,
                   help='Recorded Fig. 3 model only; no embeddings computed here')
    p.add_argument('--llm-model', default=None)
    p.add_argument('--base-url', default=None)
    p.add_argument('--require-llm', action='store_true')
    p.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    p.add_argument('--max-features', type=int, default=DEFAULT_FEATURE_NUMBER) ##
    p.add_argument('--candidates', type=int, default=DEFAULT_CANDIDATES)
    p.add_argument('--input-csv', default=None)
    p.add_argument('--available-inputs', nargs='+', default=['formula','structure_path'], 
                   choices=['formula', 'structure_path', 'organic_smiles'])  ##
    p.add_argument('--property-filter', action='store_true',
                   help='Disabled: must use exactly the frozen Fig. 3 pool')
    a = p.parse_args()
    if min(a.top_k, a.candidates, a.max_features) < 1:
        p.error('top-k, candidates and max-features must be positive')
    if a.require_llm and not a.llm_model:
        p.error('--require-llm needs --llm-model')
    if a.property_filter:
        p.error('--property-filter is not supported with frozen Fig. 3 evidence')
    if len(set(a.targets)) != len(a.targets):
        p.error('Duplicate target')
    retriever = FrozenFig3Retriever(Path(a.index), Path(a.fig3_results),
                                    a.targets, a.material_context, a.top_k)
    saved_model = retriever.manifest.get('embedding_model')
    if a.embedding_model is not None and a.embedding_model != saved_model:
        p.error('--embedding-model differs from Fig. 3 model')
    pipeline_start = time.time()
    report = run_pipeline(
        index=Path(a.index), output=Path(a.output), targets=a.targets,
        material_context=a.material_context, embedding_model=saved_model,
        llm_model=a.llm_model, base_url=a.base_url, require_llm=a.require_llm,
        available_inputs=a.available_inputs, input_csv=a.input_csv,
        top_k=a.top_k, max_features=a.max_features, candidates=a.candidates,
        property_filter=False, retriever=retriever
    )
    pipeline_elapsed = time.time() - pipeline_start
    
    report['evidence_source'] = str(retriever.pool_path.resolve())
    report['fig3_pool_sha256'] = retriever.pool_hash
    report['retrieval_mode'] = 'frozen_fig3'
    (Path(a.output) / 'experiment_manifest.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    total_elapsed = time.time() - script_start_time
    print("\n========== Execution Time Stats ==========")
    print(f"run_pipeline core time: {pipeline_elapsed:.2f} sec  ({pipeline_elapsed/60:.2f} min)")
    print(f"Total script time:      {total_elapsed:.2f} sec  ({total_elapsed/60:.2f} min)")
    print("==========================================\n")
    
if __name__ == '__main__':
    main()
