from __future__ import annotations
import argparse
import json
from pathlib import Path
from .ingest import ingest
from .embeddings import build_embeddings
import csv
DEFAULT_MODEL='sentence-transformers/all-MiniLM-L6-v2'

def build(pdf_dir, index_dir, *, embedding_model=DEFAULT_MODEL, no_embeddings=False, batch_size=32):
    result=ingest(pdf_dir,index_dir,auto_metadata=True,auto_classify=True)
    index_dir=Path(index_dir)
    if no_embeddings:
        result['embedding_status']='skipped_by_user'
        result['csv_ingestion_status_note'] = "no_embeddings mode"
    else:
        try:
            embedding_info=build_embeddings(index_dir,embedding_model,batch_size=batch_size)
        except Exception as exc:
            # Persist failure status: prevent incomplete vector index from being considered complete
            report={**result,'embedding_status':'failed','embedding_error':str(exc),
                    'status':'incomplete'}
            (index_dir/'build_status.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
            raise RuntimeError(f'PDF indexing/classification succeeded, but embedding build failed: {exc}') from exc
        result['embedding_status']=embedding_info['status']
        result['embedding_model']=embedding_model
        result['embedding_dimension']=embedding_info['dimension']
        result['embedding_manifest']=embedding_info['manifest_path']
    if not no_embeddings:
        path=index_dir/'literature_metadata.csv'
        with path.open(encoding='utf-8-sig',newline='') as handle:
            rows=list(csv.DictReader(handle));fieldnames=list(rows[0]) if rows else []
        for row in rows:
            row['ingestion_status']=row.get('ingestion_status','').replace('embedding_pending','embedding_built')
        with path.open('w',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fieldnames)
            writer.writeheader();writer.writerows(rows)
    result['status']='completed' if not no_embeddings else 'completed_without_embeddings' 
    (index_dir/'build_status.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf-dir',required=True)
    p.add_argument('--index',required=True)
    p.add_argument('--embedding-model',default=DEFAULT_MODEL)
    p.add_argument('--no-embeddings',action='store_true',help='Explicitly skip embedding creation')
    p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args()
    print(json.dumps(build(a.pdf_dir,a.index,embedding_model=a.embedding_model,
                           no_embeddings=a.no_embeddings,batch_size=a.batch_size),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
