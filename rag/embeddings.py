
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def corpus_signature(chunks: list[dict], model_name: str) -> str:
    h=hashlib.sha256()
    h.update(model_name.encode('utf-8'))
    for row in chunks:
        h.update(json.dumps([row['chunk_id'],row['text']],ensure_ascii=False).encode('utf-8'))
    return h.hexdigest()


def embedding_paths(index_dir: Path, signature: str):
    stem=f'embeddings_{signature[:16]}'
    return index_dir/f'{stem}.npy', index_dir/f'{stem}.json'


def build_embeddings(index_dir: Path, model_name: str, *, batch_size=32, encoder=None, force=False) -> dict:
    index_dir=Path(index_dir)
    chunks=[json.loads(x) for x in (index_dir/'chunks.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    if not chunks:raise ValueError('No indexed chunks to embed')
    signature=corpus_signature(chunks,model_name)
    npy,manifest=embedding_paths(index_dir,signature)
    if npy.exists() and manifest.exists() and not force:
        info=json.loads(manifest.read_text(encoding='utf-8'))
        if info.get('signature')==signature and info.get('count')==len(chunks):
            arr=np.load(npy,mmap_mode='r')
            if arr.ndim==2 and arr.shape[0]==len(chunks) and arr.shape[1]==info.get('dimension'):
                return {**info,'status':'reused','npy_path':str(npy),'manifest_path':str(manifest)}
    if encoder is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError('SentenceTransformers required: pip install -r requirementswhole.txt') from exc
        encoder=SentenceTransformer(model_name)
    docs=[c['text'] for c in chunks]
    emb=np.asarray(encoder.encode(docs,batch_size=batch_size,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
    if emb.ndim!=2 or emb.shape[0]!=len(chunks) or not np.isfinite(emb).all():
        raise ValueError('Embedding model produced invalid dimensions or nonfinite values')
    
    norms=np.linalg.norm(emb,axis=1,keepdims=True)
    if (norms<=0).any():raise ValueError('Zero-length embedding vector')
    emb=emb/norms
    tmp=npy.with_suffix('.tmp.npy')
    np.save(tmp,emb)
    os.replace(tmp,npy)
    info={'signature':signature,'model':model_name,'count':len(chunks),'dimension':int(emb.shape[1]),
          'chunk_ids':[c['chunk_id'] for c in chunks], 'format':'numpy.float32.normalized',
          'sha256':hashlib.sha256(npy.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    return {**info,'status':'built','npy_path':str(npy),'manifest_path':str(manifest)}


def load_embeddings(index_dir: Path, chunks: list[dict], model_name: str):
    signature=corpus_signature(chunks,model_name)
    npy,manifest=embedding_paths(Path(index_dir),signature)
    if not npy.exists() or not manifest.exists():return None
    info=json.loads(manifest.read_text(encoding='utf-8'))
    if info.get('signature')!=signature or info.get('model')!=model_name:return None
    if info.get('chunk_ids')!=[c['chunk_id'] for c in chunks]:return None
    if hashlib.sha256(npy.read_bytes()).hexdigest()!=info.get('sha256'):
        raise ValueError('Embedding checksum mismatch')
    mat=np.load(npy)
    if mat.ndim!=2 or mat.shape!=(len(chunks),info.get('dimension')):
        raise ValueError('Embedding matrix has inconsistent shape')
    return mat
