from __future__ import annotations
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)
TOK = re.compile(r"[A-Za-z]+\d*[A-Za-z\d'′−-]*|\d+(?:\.\d+)?")

def tokenize(s: str):
    return [m.lower() for m in TOK.findall(s)]

def normalize(v):
    arr = np.asarray(v, dtype=float)
    if arr.size == 0: return arr
    lo, hi = arr.min(), arr.max()
    return (arr-lo)/(hi-lo) if hi > lo else np.zeros_like(arr)

class LiteratureRetriever:
    def __init__(
        self,
        folder: str | Path,
        *,
        semantic_model: str | None = None
    ):
        
        #semantic_model = DEFAULT_EMBEDDING_MODEL
        if semantic_model is None:
            semantic_model = DEFAULT_EMBEDDING_MODEL

        self.folder = Path(folder)
        self.chunks_path = self.folder / 'chunks.jsonl'
        if not self.chunks_path.exists():
            raise FileNotFoundError(f'Missing literature index: {self.chunks_path}')
        self.chunks = [json.loads(x) for x in self.chunks_path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        ids = [x['chunk_id'] for x in self.chunks]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate chunk ids')
        self.metadata = {}
        mp = self.folder / 'literature_metadata.csv'
        if mp.exists():
            with mp.open(encoding='utf-8-sig', newline='') as f:
                self.metadata = {r['paper_id']: r for r in csv.DictReader(f)}
        self.docs = [c['text'] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                                          lowercase=False, sublinear_tf=True, ngram_range=(1,2),
                                          max_features=100000)
        self.matrix = self.vectorizer.fit_transform(self.docs)
        self.model_name = semantic_model
        self.semantic_matrix = None
        self.encoder = None
        if semantic_model:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError('Install optional embedding extras: pip install -r requirements-embeddings.txt') from exc
            from .embeddings import load_embeddings, build_embeddings

            cached=load_embeddings(self.folder,self.chunks,semantic_model)
            if cached is None:
                build_embeddings(self.folder,semantic_model)
                cached=load_embeddings(self.folder,self.chunks,semantic_model)
            if cached is None:
                raise RuntimeError('Embedding index build failed to create valid cache')
            self.semantic_matrix=cached
            self.encoder=SentenceTransformer(semantic_model)
            self.embedding_source='persistent_verified'

    def search(self, query: str, *, k: int = 20, exclude_roles=('comparison_only','contrast_only',),
               property_filter: str | None = None):
        if not query.strip(): raise ValueError('Empty search query')
        lex = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        combined = normalize(lex)
        sem = None
        if self.encoder is not None:
            q_emb = self.encoder.encode([query], normalize_embeddings=True)[0]
            sem = (self.semantic_matrix @ q_emb).ravel()
            combined = 0.55*normalize(lex) + 0.45*normalize(sem)
        results = []
        for i,c in enumerate(self.chunks):
            meta = self.metadata.get(c['paper_id'], {})
            if meta.get('corpus_role') in exclude_roles: continue
            results.append({
                'chunk_id': c['chunk_id'], 'paper_id': c['paper_id'],
                'page': c.get('page'), 'text': c['text'],
                'title': meta.get('title'), 'doi': meta.get('doi'),
                'corpus_role': meta.get('corpus_role', 'unspecified'),
                'lexical_score': round(float(lex[i]), 5),
                'semantic_score': None if sem is None else round(float(sem[i]), 5),
                'combined_score': round(float(combined[i]), 5),
            })
        results.sort(key=lambda x:x['combined_score'], reverse=True)
        out, paper_counts = [], {}
        for r in results:
            if paper_counts.get(r['paper_id'],0) >= 2: continue
            out.append(r); paper_counts[r['paper_id']] = paper_counts.get(r['paper_id'],0)+1
            if len(out)>=k: break
        return out
