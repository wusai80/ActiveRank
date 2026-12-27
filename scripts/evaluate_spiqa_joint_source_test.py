"""Evaluate sealed selections using separately frozen audited and official supports."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_spiqa_selection import score
OUT=ROOT/'outputs/spiqa-joint1-20261129'
GATE=ROOT/'outputs/spiqa-joint-source-screen-20261129'
BASE=ROOT/'outputs/spiqa-testc-baselines-20261129'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,obj):(OUT/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def main():
 protocol=load(OUT/'protocol.json')
 for n,h in protocol['input_hashes'].items():assert sha(Path(n))==h,n
 for n,h in load(OUT/'selection-lock.json').items():assert sha(OUT/n)==h,n
 for n,h in load(GATE/'eligibility-lock.json').items():assert sha(GATE/n)==h,n
 old=load(ROOT/'outputs/spiqa-ease-pilot5-20261129/protocol.json')
 for k in ['model','effort','config','needs_prompt','parameter_prompt','aggregation_prompt','total_paid_budget','metadata_horizon','initial_depths','checkpoint_paid']:
  assert protocol[k]==old[k],k
 admission=load(GATE/'admission.json');q=protocol['questions'][0];qid=q['qid']
 assert qid==admission['qid'] and len(protocol['questions'])==1
 term=load(OUT/'terminal'/f'{qid}.json');controls=load(OUT/'controls'/f'{qid}.json')
 official=load(BASE/'evaluation-gold.json')[qid];raw=load(BASE/'selections.json')[qid]['30']
 groups=admission['evaluation_groups'];usage=Counter();initial=Counter();feedback=Counter()
 for p in (OUT/'calls').glob('*/validated.json'):
  u=load(p)['usage'];usage.update(u);(feedback if p.parent.name.startswith('A') else initial).update(u)
 def evaluate(method,ids,counts,controller_tokens,read_doc_ids=None):
  hits=[sorted(set(g['ids'])&set(ids)) for g in groups]
  return dict(method=method,budget_ceiling=30,paid_counts=counts,selected=sum(counts.values()),
   audited_joint_covered=all(hits),audited_group_hits=hits,official=score(ids,official),
   controller_tokens=controller_tokens,selected_doc_ids=ids,read_doc_ids=read_doc_ids,
   audited_metric='Coverage of source-audited definition+comparison groups, not answer accuracy or official SPIQA metric.')
 rows=[]
 timeline=load(OUT/'timelines'/f'{qid}.json') if (OUT/'timelines'/f'{qid}.json').exists() else None
 for method,sel in {**controls,**term['methods']}.items():
  ids=sum(sel['selected_doc_ids'].values(),[]);ct=initial['input_tokens']+initial['output_tokens']
  if method in ['candidate_only','candidate_stop','joint_dynamic']:ct+=feedback['input_tokens']+feedback['output_tokens']
  actual=[]
  if timeline:
   for s in ['text','image']:
    byid={r['id']:r['doc_id'] for r in timeline[s]}
    actual.extend(byid[i] for i in sel['details'][s]['read_ids'])
  rows.append(evaluate(method,ids,sel['paid_counts'],ct,actual))
 for method,ids in raw.items():
  counts=dict(text=sum(':s' in i or i.endswith(':abstract') for i in ids),image=sum(i.endswith('.png') for i in ids))
  assert sum(counts.values())==len(ids)
  rows.append(evaluate('raw_'+method,ids,counts,0,ids))
 required=set(i for g in groups for i in g['ids']);ranks=load(ROOT/'outputs/spiqa-testc-native-20261129/rankings.json')[qid]
 positions={s:[dict(rank=i,**r) for i,r in enumerate(rs,1) if r['id'] in required] for s,rs in ranks.items()}
 summary=dict(qid=qid,question=q['question'],questions=1,admission_type=admission['status'],
  methods=rows,required_record_positions=positions,usage=dict(usage),
  valid_calls=len(list((OUT/'calls').glob('*/validated.json'))),
  local_attempts=len(list((OUT/'calls').glob('*/started.json')))+len(list((OUT/'local-startup-attempt-archive').glob('*/started.json'))),
  feedback_valid=term['feedback_valid'],feedback_stop=term['feedback_stop'],failure=term['failure'],
  original_algorithm_prompts_model_budget_unchanged=True,answer_accuracy_measured=False,
  qualification='One source-audited diagnostic, not independent confirmation of necessity, generalization, or superiority. Audited support groups and official annotations are separate.',
  final_context_review_pending=True)
 write('results.json',rows);write('summary.json',summary)
 write('status.json',dict(stage='selection_test_scored_context_review_pending',completed=1,valid_model_returns=summary['valid_calls']))
 print(json.dumps({k:v for k,v in summary.items() if k not in ['methods']},indent=2))
 for r in rows:print(r['method'],r['paid_counts'],'joint',r['audited_joint_covered'],'official',r['official']['covered'])
if __name__=='__main__':main()
