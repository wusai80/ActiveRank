#!/usr/bin/env python3
"""Freeze v9 document sampling without source/answer inspection."""
from collections import defaultdict
from dataclasses import asdict
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.data import parse_record,sha256
from activeprobe.utility_measurement import write_new
OUT=ROOT/'outputs/composition-structure-v9'
SEED='composition-v9-20261112-01'
def order(x):return hashlib.sha256((SEED+':'+str(x)).encode()).hexdigest()
def main():
 old=json.loads((ROOT/'outputs/utility-p0-calibration-v1/manifest.json').read_text())
 v8=json.loads((ROOT/'outputs/evidence-sets-pilot-v8/sampling.json').read_text())
 excluded=set(old['exposed_document_names'])|{r['doc_name'] for r in v8['selected']};cached=set();eligible=defaultdict(list);valid={};docs={};invalid=[]
 data=ROOT/'data/mmdocrag/dev_20.jsonl'
 for line in data.read_text().splitlines():
  raw=json.loads(line)
  try:e,_=parse_record(raw)
  except ValueError:invalid.append(raw['q_id']);continue
  valid[e.q_id]=e;docs[e.q_id]=raw['doc_name']
  if any((ROOT/'data/mmdocrag'/c.img_path).is_file() for c in e.candidates if c.modality=='image'):cached.add(raw['doc_name'])
 excluded|=cached
 for q,e in valid.items():
  if docs[q] not in excluded and sum(c.modality=='text' for c in e.candidates)>=4 and sum(c.modality=='image' for c in e.candidates)>=3:eligible[docs[q]].append(q)
 selected_docs=sorted(eligible,key=order)[:8];assert len(selected_docs)==8
 selected=[min(eligible[d],key=order) for d in selected_docs];OUT.mkdir(exist_ok=False)
 write_new(OUT/'sampling.json',{'seed':SEED,'selected':[{'q_id':q,'doc_name':docs[q]} for q in selected],'excluded_documents':sorted(excluded),'cached_documents':sorted(cached),'eligible_documents':len(eligible),'eligible_questions':sum(map(len,eligible.values())),'invalid_q_ids':invalid,'dataset_sha256':sha256(data),'source_script_sha256':sha256(Path(__file__)),'protocol_sha256':sha256(ROOT/'docs/composition-v9-structure-protocol.md'),'selection_uses_labels':False,'replacement_allowed':False,'scope':'document-disjoint development structure audit; whole-dev metadata previously exposed'})
 write_new(OUT/'online-examples.json',[asdict(valid[q]) for q in selected])
 (OUT/'PROTOCOL.md').write_bytes((ROOT/'docs/composition-v9-structure-protocol.md').read_bytes())
 write_new(OUT/'preparation-lock.json',{p.name:sha256(p) for p in OUT.iterdir() if p.is_file()})
 for q in selected:print(q,docs[q],len(valid[q].candidates))
if __name__=='__main__':main()
