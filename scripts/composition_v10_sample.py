#!/usr/bin/env python3
"""Freeze document-uniform prevalence sample, never using answer/score labels."""
import hashlib,json,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.data import sha256
from activeprobe.utility_measurement import write_new
OUT=ROOT/'outputs/composition-prevalence-v10'
SEED='composition-prevalence-v10-20261112-01'
REGISTERS=['outputs/utility-p0-calibration-v1/manifest.json','outputs/evidence-sets-pilot-v8/sampling.json','outputs/composition-structure-v9/sampling.json','outputs/composition-structure-v9/exposure-register.json','outputs/paper-hard-case-audit-2026-11-12/exposure-register.json','outputs/paper-hard-case-review-v1/exposure-register.json']
def order(kind,value):return hashlib.sha256(f'{SEED}:{kind}:{value}'.encode()).hexdigest()
def main():
 data=ROOT/'data/mmdocrag/dev_20.jsonl';rows=[json.loads(x) for x in data.read_text().splitlines()];ex=set();registers={}
 for name in REGISTERS:
  d=json.loads((ROOT/name).read_text());registers[name]=sha256(ROOT/name)
  for key in ('exposed_document_names','excluded_documents','documents'):ex.update(d.get(key,[]))
  ex.update(x['doc_name'] for x in d.get('selected',[]))
 cached={x['doc_name'] for x in rows if any((ROOT/'data/mmdocrag'/i['img_path']).is_file() for i in x.get('img_quotes',[]))};ex|=cached
 eligible=defaultdict(list)
 for x in rows:
  if x['doc_name'] not in ex:eligible[x['doc_name']].append(x)
 docs=sorted(eligible,key=lambda d:order('doc',d))[:24];assert len(docs)==24
 selected=[min(eligible[d],key=lambda x:order('question',x['q_id'])) for d in docs]
 OUT.mkdir(exist_ok=False)
 sampling={'seed':SEED,'n':24,'selected':[{'case_id':f'c{n:02d}','q_id':x['q_id'],'doc_name':x['doc_name'],'domain':x['domain']} for n,x in enumerate(selected,1)],'eligible_documents':len(eligible),'eligible_questions':sum(map(len,eligible.values())),'excluded_documents':sorted(ex),'cached_documents':sorted(cached),'register_sha256':registers,'dataset_sha256':sha256(data),'source_sha256':sha256(Path(__file__)),'protocol_sha256':sha256(ROOT/'docs/composition-prevalence-v10-protocol.md'),'selection_uses_labels':False,'replacement_allowed':False,'estimand':'uniform eligible document, uniform question within document; development only'}
 write_new(OUT/'sampling.json',sampling)
 cases=[]
 for n,x in enumerate(selected,1):
  sources=[]
  for t in x.get('text_quotes',[]):sources.append({k:t[k] for k in ('quote_id','type','text','page_id','layout_id') if k in t})
  for i in x.get('img_quotes',[]):sources.append({k:i[k] for k in ('quote_id','type','img_path','page_id','layout_id') if k in i})
  cases.append({'case_id':f'c{n:02d}','question':x['question'],'sources':sources})
 write_new(OUT/'cases.json',cases)
 (OUT/'PROTOCOL.md').write_bytes((ROOT/'docs/composition-prevalence-v10-protocol.md').read_bytes())
 (OUT/'sampling-script.py').write_bytes(Path(__file__).read_bytes())
 write_new(OUT/'preparation-lock.json',{p.name:sha256(p) for p in sorted(OUT.iterdir()) if p.is_file()})
 print(json.dumps({'documents':len(eligible),'questions':sum(map(len,eligible.values())),'sample_n':len(cases),'image_count':sum('img_path' in s for c in cases for s in c['sources'])}))
if __name__=='__main__':main()
