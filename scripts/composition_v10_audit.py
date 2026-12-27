#!/usr/bin/env python3
"""Rebuild sampling and mechanically verify the v10 manual source audit.

This validates reproducibility and provenance, NOT semantic sufficiency.
"""
import json,sys,zlib
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.data import sha256
from scripts.composition_v10_sample import order,REGISTERS
OUT=ROOT/'outputs/composition-prevalence-v10';ASSETS=ROOT/'outputs/composition-prevalence-v10-assets'
def main():
 sample=json.loads((OUT/'sampling.json').read_text());cases=json.loads((OUT/'cases.json').read_text());ann=json.loads((OUT/'annotations.json').read_text());reviews=ann['cases']
 for name,h in json.loads((OUT/'preparation-lock.json').read_text()).items():assert sha256(OUT/name)==h,name
 data=ROOT/'data/mmdocrag/dev_20.jsonl';assert sha256(data)==sample['dataset_sha256']
 assert sha256(ROOT/'scripts/composition_v10_sample.py')==sample['source_sha256']
 assert sha256(ROOT/'docs/composition-prevalence-v10-protocol.md')==sample['protocol_sha256']
 ex=set(sample['cached_documents'])
 for p in REGISTERS:
  assert sha256(ROOT/p)==sample['register_sha256'][p],p
  d=json.loads((ROOT/p).read_text())
  for k in ('exposed_document_names','excluded_documents','documents'):ex.update(d.get(k,[]))
  ex.update(x['doc_name'] for x in d.get('selected',[]))
 assert ex==set(sample['excluded_documents'])
 eligible=defaultdict(list)
 for line in data.read_text().splitlines():
  raw=json.loads(line)
  if raw['doc_name'] not in ex:eligible[raw['doc_name']].append(raw)
 docs=sorted(eligible,key=lambda d:order('doc',d))[:24]
 chosen=[min(eligible[d],key=lambda x:order('question',x['q_id'])) for d in docs]
 assert [r['doc_name'] for r in sample['selected']]==docs
 assert [r['q_id'] for r in sample['selected']]==[r['q_id'] for r in chosen]
 assert len(eligible)==sample['eligible_documents']==82
 assert sum(map(len,eligible.values()))==sample['eligible_questions']==782
 assert len(cases)==len(reviews)==24
 assert len({r['case_id'] for r in cases})==24
 assert [r['case_id'] for r in cases]==[r['case_id'] for r in reviews]
 for c,raw in zip(cases,chosen):
  assert set(c)=={'case_id','question','sources'}
  assert c['question']==raw['question']
  expected=[]
  for t in raw['text_quotes']:expected.append({k:t[k] for k in ('quote_id','type','text','page_id','layout_id') if k in t})
  for i in raw['img_quotes']:expected.append({k:i[k] for k in ('quote_id','type','img_path','page_id','layout_id') if k in i})
  assert c['sources']==expected,c['case_id']
 manifest=json.loads((ASSETS/'images.manifest.json').read_text());assert manifest['cases_sha256']==sha256(OUT/'cases.json')
 hashes={f['path']:f for f in manifest['files']};required={s['img_path'] for c in cases for s in c['sources'] if 'img_path' in s}
 assert set(hashes)==required and len(required)==177
 for name,r in hashes.items():
  p=ASSETS/name;blob=p.read_bytes();assert len(blob)==r['bytes'] and zlib.crc32(blob)==r['crc32'] and sha256(p)==r['sha256'],name
 cats={'single_text','single_image','single_alternatives','multi_same_modality','crossmodal_required','pool_insufficient','unresolved'}
 for c,r in zip(cases,reviews):
  ids={s['quote_id']:s for s in c['sources']};assert r['classification'] in cats
  assert set(r['inspection']['text_ids_read'])=={i for i,s in ids.items() if 'text' in s}
  assert set(r['inspection']['image_ids_browsed'])=={i for i,s in ids.items() if 'img_path' in s}
  assert r['minimum_requirement'] and r['alternative_support_check'] and r['ordinary_structure_clues']
  assert all(e['quote_id'] in ids and e['locator'] and e['claim'] for e in r['evidence'])
  grounded={e['quote_id'] for e in r['evidence']}
  for w in r['sufficient_sets']:assert w and len(set(w))==len(w) and set(w)<=grounded
  cat=r['classification'];ws=r['sufficient_sets']
  if cat.startswith('single_'):
   assert ws and all(len(w)==1 for w in ws)
   mods={'image' if 'img_path' in ids[w[0]] else 'text' for w in ws}
   assert mods==({'image','text'} if cat=='single_alternatives' else {cat.removeprefix('single_')})
  elif cat=='multi_same_modality':
   assert ws and all(len(w)>1 for w in ws)
   assert any(len({'image' if 'img_path' in ids[i] else 'text' for i in w})==1 for w in ws)
  elif cat=='crossmodal_required':
   assert ws and all(len({'image' if 'img_path' in ids[i] else 'text' for i in w})==2 for w in ws)
   assert r['single_modality_exclusion']['text_only_missing'] and r['single_modality_exclusion']['image_only_missing']
   assert set(r['single_modality_exclusion']['remove_each'])==set(ws[0])
  else:assert not ws
 historical={}
 for name in ['outputs/paper-hard-case-review-v1/seal.json','outputs/composition-structure-v9/seal.json','outputs/evidence-sets-pilot-v8/seal.json']:
  d=json.loads((ROOT/name).read_text());files=d.get('files',d.get('artifact_files',{}))
  for p,h in files.items():assert sha256(ROOT/p)==h,p
  historical[name]=len(files)
 counts=Counter(r['classification'] for r in reviews);positive=counts['crossmodal_required'];unknown=counts['unresolved'];n=24
 result={'status':'passed','semantic_truth_certified':False,'independent_second_review_completed':False,'fixed_n':n,'class_counts':dict(counts),'single_source_total':sum(v for k,v in counts.items() if k.startswith('single_')),'crossmodal_observed':positive,'unresolved':unknown,'within_sample_identification_bounds_given_labels':[positive/n,(positive+unknown)/n],'bounds_are_not_confidence_intervals':True,'population_inference':'document-uniform development sample only; unresolved and annotation error prevent a precise prevalence estimate','sample_domains':dict(Counter(r['domain'] for r in sample['selected'])),'eligible_documents':len(eligible),'eligible_questions':sum(map(len,eligible.values())),'all_text_entries':sum('text' in s for c in cases for s in c['sources']),'original_images_verified':len(required),'contact_sheets':len(list((ASSETS/'contacts').glob('*.jpg'))),'prior_sealed_artifacts_unchanged':historical,'checks':['frozen protocol/script/dataset/exclusion hashes','document-disjoint deterministic sampling reproduced','masked cases match original question and complete pools with no answer/gold/image-description fields','177 original image byte/CRC/SHA checks','all24 reviewed with valid source locators and class/witness shape checks','historical v8/v9/hard-case artifact hashes unchanged'],'new_answer_or_prediction_api_calls':0,'new_cursor_reviews':0,'annotation_sha256':sha256(OUT/'annotations.json'),'cases_sha256':sha256(OUT/'cases.json')}
 (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 exposure={'registered_stage':'v10 first-pass source prevalence audit','split':'dev_20','q_ids':[r['q_id'] for r in sample['selected']],'exposed_document_names':docs,'scope':'questions and complete candidate text/image pools inspected; gold/references and historical model scores not inspected','future_pristine_confirmation_eligible':False}
 (OUT/'exposure-register.json').write_text(json.dumps(exposure,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
