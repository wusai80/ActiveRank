"""B20 replay of frozen SPIQA joint-case B30 policies; no model invocation.

Keep source-local ordering and every already observed checkpoint record.
This is not fresh B20-conditioned planning or feedback.
"""
import hashlib
import json
from pathlib import Path
from replay_mmqa_budget_10_20_30 import proportional_prefix, credited_docs
from evaluate_spiqa_selection import score
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/spiqa-joint1-20261129'
GATE=ROOT/'outputs/spiqa-joint-source-screen-20261129'
OUT=ROOT/'outputs/spiqa-joint1-b20-replay-20261129'
BUDGET=20
SOURCES=('text','image')
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,obj):(OUT/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def main():
 assert not (OUT/'selection-lock.json').exists(), 'Replay already sealed'
 OUT.mkdir(exist_ok=True)
 proto=load(RUN/'protocol.json')
 for n,h in proto['input_hashes'].items():assert sha(Path(n))==h,n
 for n,h in load(RUN/'selection-lock.json').items():assert sha(RUN/n)==h,n
 for n,h in load(GATE/'eligibility-lock.json').items():assert sha(GATE/n)==h,n
 q=proto['questions'][0];qid=q['qid']
 term=load(RUN/'terminal'/f'{qid}.json');controls=load(RUN/'controls'/f'{qid}.json')
 assert term['failure'] is None
 timeline=load(RUN/'timelines'/f'{qid}.json')
 eligible={s:[r['id'] for r in timeline[s] if r['action']=='read'] for s in SOURCES}
 equal={s:eligible[s][:BUDGET//2] for s in SOURCES}
 refill={s:list(v) for s,v in equal.items()}
 while sum(map(len,refill.values()))<BUDGET:
  available=[s for s in SOURCES if len(refill[s])<len(eligible[s])]
  if not available:break
  s=min(available,key=lambda s:(len(refill[s]),s))
  refill[s].append(eligible[s][len(refill[s])])
 plans={'equal_fixed_prefix':equal,'capacity_aware_equal':refill}
 for method,obj in [('llm_initial_fixed_prefix',controls['llm_initial_fixed_prefix']),('joint_dynamic',term['methods']['joint_dynamic'])]:
  full={s:obj['details'][s]['read_ids'] for s in SOURCES}
  anchor={s:full[s][:2] for s in SOURCES} if method=='llm_initial_fixed_prefix' else term['checkpoint_paid']
  plans[method]=proportional_prefix(full,anchor,BUDGET)
  assert proportional_prefix(full,anchor,30)==full
  assert all(set(anchor[s])<=set(plans[method][s]) for s in SOURCES)
 selections={}
 for name,sel in plans.items():
  assert sum(map(len,sel.values()))<=BUDGET
  assert all(len(ids)==len(set(ids)) for ids in sel.values())
  docs=credited_docs(timeline,sel)
  actual={s:[next(r['doc_id'] for r in timeline[s] if r['id']==i) for i in sel[s]] for s in SOURCES}
  selections[name]=dict(selected_ids=sel,selected_doc_ids=docs,actual_read_doc_ids=actual,
   paid_counts={s:len(ids) for s,ids in sel.items()},selected=sum(map(len,sel.values())))
 policy=dict(question=q,selection_budget=BUDGET,metadata_horizon=36,
  status='Cached B30 policy replay under B20 selected-record ceiling; not fresh budget-conditioned LLM inference.',
  equality_rule='10 eligible records per source; capacity-aware control reallocates unused image slots to text.',
  initial_rule='Preserve2+2 initial observations; proportionally truncate cached B30 per-source continuation.',
  dynamic_rule='Preserve8-record checkpoint, source-local order, and cached feedback; proportionally truncate B30 continuation.',
  incremental_model_calls=0,incremental_model_tokens=0,
  limitations=['Historical B30 controller cost is unchanged; no claim of B20 inference-token savings.','Only the previously source-audited case; no sample expansion or outcome-based inclusion.','One diagnostic case; no final answer reader or answer-accuracy measurement.'],
  script_sha256=sha(Path(__file__)))
 write('protocol.json',policy);write('selections.json',selections)
 write('selection-lock.json',{n:sha(OUT/n) for n in ['protocol.json','selections.json']})
 # Audited support and official annotation access only after selection freeze.
 adm=load(GATE/'admission.json');official=load(ROOT/'outputs/spiqa-testc-baselines-20261129/evaluation-gold.json')[qid]
 rows=[]
 for name,sel in selections.items():
  ids=sum(sel['selected_doc_ids'].values(),[]);actual=set(sum(sel['actual_read_doc_ids'].values(),[]))
  hits=[sorted(actual&set(g['ids'])) for g in adm['evaluation_groups']]
  rows.append(dict(method=name,source_counts=sel['paid_counts'],selected=sel['selected'],
   audited_joint_covered=all(hits),actual_read_group_hits=hits,official_annotation_score=score(ids,official)))
 historical=load(RUN/'summary.json')
 summary=dict(qid=qid,questions=1,budget=BUDGET,methods=rows,incremental_llm_calls=0,
  historical_B30_controller_usage=historical['usage'],qualification=policy['status'],
  all_observed_checkpoint_records_retained=True,B30_endpoint_reproduced=True,
  all_methods_cover_audited_sources=all(r['audited_joint_covered'] for r in rows),
  final_answer_accuracy_measured=False)
 write('summary.json',summary)
 lines=['SPIQA audited joint-source case: B20 cached-policy replay','',q['question'],'',policy['status'],'',
  'Method | Text | Image | Total selected | Required cross-source facts covered']
 for r in rows:
  c=r['source_counts'];lines.append(f"{r['method']} | {c['text']} | {c['image']} | {r['selected']} | {r['audited_joint_covered']}")
 lines+=['','No new LLM calls. Initial2+2 and dynamic8-record checkpoint preserved.',
  'All methods retain the actual text definition and comparison table, not just alias credit.',
  'Budget20 still does not separate the methods on this question. Key text rank5, table rank2.',
  'These are B30-policy truncations, not newly elicited B20 quotas. Historical controller tokens cannot be treated as reduced.',
  'B20 is the selected-record ceiling for this comparison. Original B30 experiment remains intact.']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
