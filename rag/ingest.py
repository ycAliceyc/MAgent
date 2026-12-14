
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from .metadata import (CROSSREF_CONTACT, CROSSREF_PAUSE, CROSSREF_TIMEOUT, CrossrefCache,
                       classify, enrich_bibliographic, extract_bibliographic)

ID_PATTERN = re.compile(r'^(P\d{4,6})_')
FIELDS=['paper_id','filename','title','journal','first_author','year','doi','property_tags',
        'material_family','study_tags','corpus_role','pages','sha256','text_chars','chunks',
        'ingestion_status','metadata_source','crossref_status','classification_review_status']


def ingest(pdf_dir, index_dir, *, chunk_chars=2400, overlap=300,
           auto_metadata=True, auto_classify=True,
           crossref=True, crossref_contact=CROSSREF_CONTACT,
           crossref_timeout=CROSSREF_TIMEOUT, crossref_pause=CROSSREF_PAUSE):
    if overlap>=chunk_chars or overlap<0 or chunk_chars<100:raise ValueError('Invalid chunk settings')
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError('Install PyMuPDF to ingest PDFs') from exc
    pdf_dir,index_dir=Path(pdf_dir),Path(index_dir)
    index_dir.mkdir(parents=True,exist_ok=True)
    manifest=index_dir/'literature_metadata.csv'
    files=sorted(pdf_dir.glob('*.pdf'))
    if not files:raise ValueError(f'No PDFs in {pdf_dir}')
    cache=CrossrefCache(index_dir/'crossref_cache.json') if crossref else None
    all_chunks=[];rows=[];annotations=[];seen_ids=set();seen_sha=set()
    try:
        for path in files:
            match=ID_PATTERN.match(path.name)
            if not match:raise ValueError(f'Expected P00001_Year.pdf or P00001_Author_Year.pdf: {path.name}')
            pid=match.group(1)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if pid in seen_ids or digest in seen_sha:raise ValueError(f'Duplicated paper ID or PDF content: {path.name}')
            seen_ids.add(pid);seen_sha.add(digest)
            with pymupdf.open(path) as doc:
                n_pages=len(doc)
                pages=[page.get_text('text').strip() for page in doc]
                pdfinfo=dict(doc.metadata or {})
            local=[]
            for page_num,text in enumerate(pages,1):
                if not text:continue
                step=chunk_chars-overlap
                for i,start in enumerate(range(0,len(text),step),1):
                    txt=text[start:start+chunk_chars]
                    if len(txt.strip())<80:continue
                    local.append({'chunk_id':f'{pid}_PG{page_num:03d}_C{i:04d}',
                        'paper_id':pid,'page':page_num,'start_char':start,
                        'end_char':start+len(txt),'text':txt})
                    if start+chunk_chars>=len(text):break
            if not local:raise ValueError(f'PDF has no extractable text: {path.name}')
            prev = {}
            bibliographic=extract_bibliographic(pages,path.name,pdfinfo) if auto_metadata else {}
            if auto_metadata and crossref and not prev.get('title'):
                bibliographic=enrich_bibliographic(bibliographic,cache=cache,
                    timeout=crossref_timeout,contact=crossref_contact,pause=crossref_pause)
            title = bibliographic.get('title','')
            first_author = bibliographic.get('first_author','')
            year = bibliographic.get('year','')
            doi = bibliographic.get('doi','')
            classified=classify(pid,title,local) if auto_classify else {
                'property_tags':[],'material_family':[],'study_tags':[],
                'corpus_role':'unreviewed','confidence':{},'evidence':{},'review_required':True}
            row={'paper_id':pid,'filename':path.name,
                'title':title,
                'first_author':first_author,'year':year,'doi':doi,
                'journal':bibliographic.get('journal',''),
                'pages':n_pages,'sha256':digest,'chunks':len(local),
                'text_chars':sum(len(x) for x in pages),
                'ingestion_status':'parsed;classified;embedding_pending' if auto_classify else 'parsed;embedding_pending',
                'metadata_source':('existing_curated' if prev.get('title')
                    else 'crossref' if bibliographic.get('crossref_status')=='verified'
                    else 'pdf_heuristic'),
                'crossref_status':bibliographic.get('crossref_status',''),
                'classification_review_status':'auto'}
            for field in ('property_tags','material_family','study_tags'):
                if prev.get('classification_review_status')=='human_verified' and prev.get(field):
                    row[field]=prev[field]
                else:
                    row[field]=';'.join(classified[field])
            if prev.get('classification_review_status')=='human_verified' and prev.get('corpus_role'):
                row['corpus_role']=prev['corpus_role']
                row['classification_review_status']='human_verified'
            else:
                row['corpus_role']=classified['corpus_role']
            if prev and not prev.get('classification_review_status'):
                for field in ('property_tags','material_family','study_tags','corpus_role'):
                    if prev.get(field) and prev[field]!='unreviewed':row[field]=prev[field]
                if any(prev.get(f) for f in ('property_tags','material_family')):
                    row['classification_review_status']='legacy_unverified'
            all_chunks.extend(local);rows.append(row)
            annotations.append({'paper_id':pid,'title':title,
                'metadata_candidates':bibliographic,'predicted_labels':{k:classified[k] for k in ('property_tags','material_family','study_tags','corpus_role')},
                'confidence':classified['confidence'],'evidence':classified['evidence'],
                'review_status':row['classification_review_status']})
    finally:
        if cache is not None:
            cache.save()
    with (index_dir/'chunks.jsonl').open('w',encoding='utf-8') as f:
        for c in all_chunks:f.write(json.dumps(c,ensure_ascii=False)+'\n')
    with manifest.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    with (index_dir/'classification_evidence.jsonl').open('w',encoding='utf-8') as f:
        for a in annotations:f.write(json.dumps(a,ensure_ascii=False)+'\n')
    statuses={}
    for r in rows: statuses[r['crossref_status']]=statuses.get(r['crossref_status'],0)+1
    return {'papers':len(rows),'chunks':len(all_chunks),'output':str(index_dir),
        'automatic_labels':auto_classify,'embedding_status':'not_built_by_ingest',
        'crossref_backfill':'enabled' if crossref else 'disabled',
        'crossref_status_counts':statuses,
        'review_required':sum(r['classification_review_status']!='human_verified' for r in rows),
        'warning':'Crossref and PDF-derived metadata are candidates, not human-verified scientific facts.'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf-dir',required=True)
    p.add_argument('--index',required=True)
    p.add_argument('--no-auto-metadata',action='store_true')
    p.add_argument('--no-auto-classify',action='store_true')
    p.add_argument('--no-crossref',action='store_true',help='Skip DOI backfill; PDF heuristics only')
    p.add_argument('--crossref-contact',default=CROSSREF_CONTACT,
                   help='E-mail for Crossref polite pool (recommended)')
    p.add_argument('--crossref-timeout',type=float,default=CROSSREF_TIMEOUT)
    p.add_argument('--crossref-pause',type=float,default=CROSSREF_PAUSE,
                   help='Seconds between live Crossref requests')
    a=p.parse_args()
    print(json.dumps(ingest(a.pdf_dir,a.index,auto_metadata=not a.no_auto_metadata,
                            auto_classify=not a.no_auto_classify,crossref=not a.no_crossref,
                            crossref_contact=a.crossref_contact,crossref_timeout=a.crossref_timeout,
                            crossref_pause=a.crossref_pause),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
