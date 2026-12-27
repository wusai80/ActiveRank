#!/usr/bin/env python3
"""Validate and compare independent source-only structure maps without adjudication."""
from collections import Counter
from datetime import datetime,timezone
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.data import sha256
from activeprobe.utility_measurement import write_new
from activeprobe.composition_structure_v9 import validate_review,canon
from scripts.utility_p0_run_readouts import verify_lock
OUT=ROOT/'outputs/composition-structure-v9'
def read(p):return json.loads(p.read_text())
def main():
 verify_lock(OUT,'review-preparation-lock.json')
 for name,h in read(OUT/'code-lock.json').items():assert sha256(ROOT/name)==sha256(OUT/'snapshot'/name)==h
 cases=read(OUT/'cases.json');derived={};raw={};labels={'a':'Grok 4.7 Medium Fast','b':'Claude Opus 5.5 Medium'}
 for tag in 'ab':
  folder=OUT/'reviews'/tag;verify_lock(folder,'packet-lock.json');raw[tag]=read(folder/'annotations.json')
  derived[tag]=validate_review(raw[tag],cases,sha256(folder/'input-lock.json'),labels[tag])
 rows=[]
 for case in cases:
  cid=case['case_id'];a,b=derived['a'][cid],derived['b'][cid]
  common=sorted(set(map(canon,a['sufficient_pairs']))&set(map(canon,b['sufficient_pairs'])))
  agreed_pair=a['class']==b['class']=='pair_necessary' and bool(common)
  mods={s['quote_id']:s['modality'] for s in case['sources']}
  rows.append({'case_id':cid,'class_a':a['class'],'class_b':b['class'],'class_agreement':a['class']==b['class'],
   'both_pair_necessary_with_shared_witness':agreed_pair,'shared_pairs':common,
   'shared_crossmodal_new_pairs':[p for p in common if len({mods[i] for i in p})>1] if agreed_pair else [],
   'axis_agreement':{k:a['axes'][k]['status']==b['axes'][k]['status'] for k in a['axes']},
   'required_unit_counts':{t:len(next(r for r in raw[t]['cases'] if r['case_id']==cid)['units']) for t in 'ab'}})
 result={'schema':'composition-v9-structure-comparison','completed_utc':datetime.now(timezone.utc).isoformat(),'case_count':len(cases),
  'reviewer_labels':labels,'class_counts':{t:dict(Counter(r['class'] for r in d.values())) for t,d in derived.items()},
  'class_agreement_count':sum(r['class_agreement'] for r in rows),'shared_witness_pair_necessary_count':sum(r['both_pair_necessary_with_shared_witness'] for r in rows),
  'shared_witness_crossmodal_pair_count':sum(bool(r['shared_crossmodal_new_pairs']) for r in rows),'rows':rows,'per_reviewer':derived,
  'new_answer_or_prediction_calls':0,'method_performance_evaluated':False,'adjudicated_truth':False,
  'limitations':['Independent model annotations, not certified ground truth.','Full supplied pool only; six-candidate retrieval coverage not tested.','Conditional on BM25 initial evidence E, without generated A0.','Alternatives considered exhaustive only by reviewer attestation; validators do not establish semantic correctness.','Full-pool negative evidence and greater-than-two claims depend on support map completeness.']}
 write_new(OUT/'analysis.json',result)
 print(json.dumps({k:v for k,v in result.items() if k not in ('rows','per_reviewer')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
