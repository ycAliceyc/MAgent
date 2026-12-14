from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
from .retrieval import LiteratureRetriever
from .shared_retrieval import search_property
from .feature_catalog import FeatureCatalog
from .specific_feature_agent import SpecificFeatureAgent, MAX_FINAL_RECOMMENDED_FEATURES

SCENARIOS={
 'formula_only': {'formula'},
 'formula_cif': {'formula','structure_path'},
 'formula_smiles': {'formula','organic_smiles'},
 'formula_cif_smiles': {'formula','structure_path','organic_smiles'},
}

DEFAULT_TOP_K = 30 
DEFAULT_CANDIDATES = 200

DEFAULT_MAX_FEATURES = MAX_FINAL_RECOMMENDED_FEATURES

def write_csv(file,rows,fields):
    with Path(file).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def load_samples(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        samples=list(csv.DictReader(f))
    if not samples:raise ValueError('Input CSV has no samples')
    if 'formula' not in samples[0]:raise ValueError('Input CSV must have formula')
    # A modality is globally available only if all rows carry a nonempty value.
    inputs={'formula'}
    for col in ('structure_path','organic_smiles'):
        if col in samples[0] and all(str(r.get(col) or '').strip() and str(r[col]).strip().lower()!='nan' for r in samples):
            inputs.add(col)
    # Resolve existing relative CIF paths against the input CSV directory, rather than the current working directory.
    for r in samples:
        p=str(r.get('structure_path') or '').strip()
        if p and not Path(p).is_absolute():
            candidate=Path(path).resolve().parent/p
            if candidate.exists():r['structure_path']=str(candidate)
    return samples,inputs


def run_pipeline(*,index:Path,output:Path,targets:list[str],material_context:str,
                 embedding_model:str|None=None,llm_model:str|None=None,
                 base_url:str|None=None,require_llm=False,available_inputs=None,
                 input_csv:str|None=None,top_k=DEFAULT_TOP_K,max_features=DEFAULT_MAX_FEATURES,
                 candidates=DEFAULT_CANDIDATES,property_filter=False,catalog=None,retriever=None,agent=None):
    index=Path(index);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    catalog=catalog or FeatureCatalog.discover()
    if not catalog.specs:
        raise RuntimeError('No installed executable descriptors found. Install the scientific dependencies first.')
    samples=None
    available=set(available_inputs or ['formula'])
    if input_csv:samples,available=load_samples(input_csv)
    if not available <= {'formula','structure_path','organic_smiles'}:
        raise ValueError('Unknown input modality')
    retriever=retriever or LiteratureRetriever(index,semantic_model=embedding_model)
    agent=agent or SpecificFeatureAgent(catalog,model=llm_model,base_url=base_url,
                        max_candidates=candidates,max_features=max_features)
    records=[];scenarios=[];evidence_rows=[];reports=[];execution_rows=[]
    for target in targets:
        query,evidence=search_property(retriever,target=target,material_context=material_context,
                                       top_k=top_k,property_filter=property_filter)
        plan=agent.recommend(target=target,material_context=material_context,
              evidence=evidence,available_inputs=sorted(available),require_llm=require_llm)
        if require_llm and plan['mode']!='llm_rag_feature_level':
            raise RuntimeError('LLM was required but did not produce the final recommendation')
        reports.append({'target':target,'query':query,'retrieval_mode':'hybrid' if retriever.encoder is not None else 'lexical_tfidf',
                        'evidence':evidence,'plan':plan})
        for rank,e in enumerate(evidence,1):
            evidence_rows.append({'target':target,'rank':rank,'paper_id':e['paper_id'],
                    'chunk_id':e['chunk_id'],'page':e.get('page'),'score':e.get('combined_score'),
                    'text':e.get('text','')})
        for d in plan['decisions']:
            records.append({**d,'target':target,'mode':plan['mode'],
                            'evidence_ids':';'.join(d['evidence_ids'])})
            for scenario,cols in SCENARIOS.items():
                scenarios.append({'target':target,'feature_id':d['feature_id'],'feature_label':d['feature_label'],
                      'group':d['group'],'rank':d['rank'],'scenario':scenario,
                      'required_input':d['required_input'],
                      'status':'eligible_by_input' if d['required_input'] in cols else 'missing_required_input',
                      'execution_verified':False,'n_numeric_values':0})
        if samples is not None:
            ids=[d['feature_id'] for d in plan['decisions']]
            features,failures=catalog.featurize(samples,ids)
            write_csv(output/f'{target}_feature_matrix.csv',features,['sample_id']+ids)
            write_csv(output/f'{target}_calculation_failures.csv',failures,['sample_id','feature_id','error'])
            sc=next((k for k,v in SCENARIOS.items() if v==available),None)
            for fid in ids:
                number=sum(row.get(fid) is not None for row in features)
                entry={'target':target,'feature_id':fid,'n_numeric_values':number,
                       'n_samples':len(samples),'status':'generated' if number else 'calculation_failed'}
                execution_rows.append(entry)
                if sc:
                    for s in scenarios:
                        if s['target']==target and s['feature_id']==fid and s['scenario']==sc:
                            s['status']=entry['status'];s['execution_verified']=True;s['n_numeric_values']=number
    write_csv(output/'individual_recommendations.csv',records,
          ['target','mode','rank','feature_id','feature_label','group','required_input','status','reason','evidence_ids','scientific_support_reviewed'])
    write_csv(output/'scenario_validation.csv',scenarios,
          ['target','feature_id','feature_label','group','scenario','rank','required_input','status','execution_verified','n_numeric_values'])
    write_csv(output/'evidence.csv',evidence_rows,['target','rank','paper_id','chunk_id','page','score','text'])
    write_csv(output/'execution_summary.csv',execution_rows,
          ['target','feature_id','n_numeric_values','n_samples','status'])
    (output/'complete_results.json').write_text(json.dumps(reports,indent=2,ensure_ascii=False),encoding='utf-8')
    (output/'feature_catalog.json').write_text(json.dumps(catalog.snapshot(),indent=2,ensure_ascii=False),encoding='utf-8')
    manifest={'project_version':'1.0','targets':targets,'material_context':material_context,
      'recommendation_modes':{r['target']:r['plan']['mode'] for r in reports},
      'retrieval_mode':'hybrid' if retriever.encoder is not None else 'lexical_tfidf',
      'embedding_model': retriever.model_name,'llm_model':llm_model,'top_k':top_k,
      'property_filter':property_filter,'available_inputs':sorted(available),
      'catalog_size':len(catalog.specs),'n_recommendations':len(records),
      'index_hashes':{name:file_hash(index/name) for name in ('chunks.jsonl','literature_metadata.csv') if (index/name).exists()},
      'note':'Recommendations are concrete feature IDs.'}
    (output/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'output':str(output),'n_recommendations':len(records),
                      'modes':manifest['recommendation_modes']},indent=2,ensure_ascii=False))
    return manifest
