#!/usr/bin/env python3
"""Create two isolated original-source structure-review packets."""
import json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.data import sha256
from activeprobe.set_pilot_v8 import bm25
from activeprobe.utility_measurement import write_new
from scripts.utility_p0_run_readouts import verify_lock
OUT=ROOT/'outputs/composition-structure-v9'
def main():
 verify_lock(OUT,'preparation-lock.json');cases=[];mapping=[]
 examples=json.loads((OUT/'online-examples.json').read_text());manifest=json.loads((ROOT/'outputs/composition-structure-v9-assets/images.manifest.json').read_text());hashes={f['path']:f['sha256'] for f in manifest['files']}
 for n,e in enumerate(examples,1):
  sources=[]
  for c in e['candidates']:
   r={k:c[k] for k in ('quote_id','modality','page_id','layout_id')}
   if c['modality']=='text':r['content']=c['text']
   else:
    r['path']=c['img_path'];r['sha256']=hashes[r['path']];assert sha256(ROOT/'data/mmdocrag'/r['path'])==r['sha256']
   sources.append(r)
  scores=bm25(e['question'],[c for c in sources if c['modality']=='text']);initial=min(scores,key=lambda i:(-scores[i],i))
  cid=f'c{n:02d}';cases.append({'case_id':cid,'question':e['question'],'initial_ids':[initial],'sources':sources})
  mapping.append({'case_id':cid,'q_id':e['q_id'],'initial_bm25_scores':scores})
 write_new(OUT/'cases.json',cases);write_new(OUT/'case-map.json',mapping)
 for tag,label in [('a','Grok 4.7 Medium Fast'),('b','Claude Opus 5.5 Medium')]:
  dest=OUT/'reviews'/tag;dest.mkdir(parents=True,exist_ok=False)
  for name in ('cases.json','PROTOCOL.md'):shutil.copyfile(OUT/name,dest/name)
  for c in cases:
   for s in c['sources']:
    if s['modality']=='image':
     target=dest/s['path'];target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(ROOT/'data/mmdocrag'/s['path'],target)
  write_new(dest/'input-lock.json',{str(p.relative_to(dest)):sha256(p) for p in sorted(dest.rglob('*')) if p.is_file()})
  template={'schema':'composition-v9-structure','completed':False,'reviewer_model_label':label,'input_lock_sha256':sha256(dest/'input-lock.json'),
   'cases':[{'case_id':c['case_id'],'reference_status':'pending','coverage_exhaustive':False,'reason':'','images_inspected':[],
    'units':[],'blocked_sets':[],'higher_budget_witness':None,
    'axes':{name:{'status':'uncertain','reason':'','witnesses':[]} for name in ('redundancy','scope_distractor','actual_conflict')},'notes':[]} for c in cases]}
  write_new(dest/'annotation-template.json',template)
  (dest/'SCHEMA.md').write_text('''# Annotation schema
Write only annotations.json, preserving template top-level fields and case IDs. units must be independently derived minimal necessary facts, not optional details. Each unit: {"unit_id":"u1","requirement":"required fact/relationship","support_options":[{"ids":["text1"],"evidence":[{"quote_id":"text1","locator":"exact passage or image row/column/region","claim":"what it establishes"}],"why_sufficient":"reason","why_each_needed":null}],"missing_reason":null}. For joint support, ids may contain 2 or 3 sources and why_each_needed must explain all sources' roles; evidence must locate every ID. Enumerate all alternative supports in the full pool. Empty options requires missing_reason. Remove support supersets when a smaller option supports the same fact.
blocked_sets: [{"ids":["image1","text2"],"reason":"specific scope incompatibility"}], only 0-2 NEW IDs, never initial_ids. Do not reject a valid cross-year comparison. higher_budget_witness: null or {"ids":[at least 3 NEW IDs],"scope_compatible":true,"reason":"why this whole set suffices"}.
Each axis is independent: status present/absent/uncertain, reason and witnesses. Witness format {"ids":[two distinct source IDs],"reason":"why this is redundancy/scope distractor/actual conflict","evidence":[{"quote_id":"...","locator":"...","claim":"..."} for each ID]}. Present requires a grounded witness. Redundancy means alternatives for a necessary fact, not mere similar topics. Actual conflict means contradictory values for the same scope; scope_distractor means different scope and is not a true contradiction.
reference_status: scorable/ambiguous/unreadable. coverage_exhaustive:true only after checking all sources, alternate supports and context. images_inspected must contain all original image paths actually viewed. No history/gold/API outputs may be inspected. Use unique private temporary directories if needed, never shared /tmp/gr. Do not access parent/sibling/other reviews. You may use code to serialize manual semantic annotations or enumerate their implications; no keyword-rule replacement for reading sources. A different program derives classes from this map; do not force a pair-necessary classification.
''')
  write_new(dest/'packet-lock.json',{str(p.relative_to(dest)):sha256(p) for p in sorted(dest.rglob('*')) if p.is_file()})
 files=['activeprobe/composition_structure_v9.py','scripts/composition_v9_sample.py','scripts/composition_v9_prepare.py','docs/composition-v9-structure-protocol.md','tests/test_composition_v9.py','activeprobe/set_pilot_v8.py','scripts/composition_v9_analyze.py','scripts/composition_v9_fetch.py']
 lock={}
 for name in files:
  target=OUT/'snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target);lock[name]=sha256(target)
 write_new(OUT/'code-lock.json',lock)
 write_new(OUT/'review-preparation-lock.json',{p.name:sha256(p) for p in sorted(OUT.iterdir()) if p.is_file()})
 print('Prepared',len(cases),'cases,',len(hashes),'original images per reviewer; no answer calls.')
if __name__=='__main__':main()
