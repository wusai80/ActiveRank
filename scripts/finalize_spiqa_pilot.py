"""Score the five sealed SPIQA pilot selections; no model invocation."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_spiqa_selection import score
from replay_mmqa_budget_10_20_30 import proportional_prefix,credited_docs
OUT=ROOT/'outputs/spiqa-ease-pilot5-20261129'
BASE=ROOT/'outputs/spiqa-testc-baselines-20261129'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def main():
 protocol=load(OUT/'protocol.json');lock=load(OUT/'selection-lock.json')
 for n,h in lock.items():assert sha(OUT/n)==h
 for n,h in protocol['input_hashes'].items():assert sha(Path(n))==h
 gold=load(BASE/'evaluation-gold.json');raw=load(BASE/'selections.json')
 rows=[];usage=Counter();failures=[]
 for q in protocol['questions']:
  qid=q['qid'];t=load(OUT/'terminal'/f'{qid}.json');control=load(OUT/'controls'/f'{qid}.json')
  if t['failure']:failures.append(dict(qid=qid,**t['failure']))
  methods={**control,**t['methods']};costs={}
  for stage in ['initial','feedback']:
   u=Counter()
   for name in ([f"W{q['index']:02d}N",f"W{q['index']:02d}P"] if stage=='initial' else [f"A{q['index']:02d}F"]):
    p=OUT/'calls'/name/'validated.json'
    if p.exists():v=load(p)['usage'];u.update(v);usage.update(v)
   costs[stage]=u['input_tokens']+u['output_tokens']
  for method,sel in methods.items():
   ids=sum(sel['selected_doc_ids'].values(),[]);v=score(ids,gold[qid]);v['selected']=sum(sel['paid_counts'].values())
   tokens=costs['initial']+(costs['feedback'] if method in ['candidate_only','candidate_stop','joint_dynamic'] else 0)
   rows.append(dict(qid=qid,method=method,budget=30,**v,controller_tokens=tokens,source_counts=sel['paid_counts']))
  for method,ids in raw[qid]['30'].items():
   rows.append(dict(qid=qid,method='raw_'+method,budget=30,**score(ids,gold[qid]),controller_tokens=0))
 summary=[]
 for method in dict.fromkeys(r['method'] for r in rows):
  rs=[r for r in rows if r['method']==method];tokens=sum(r['controller_tokens'] for r in rs)
  summary.append(dict(method=method,questions=len(rs),covered=sum(r['covered'] for r in rs),macro_recall=sum(r['recall'] for r in rs)/len(rs),
   mean_selected=sum(r['selected'] for r in rs)/len(rs),controller_tokens=tokens,records_per_1k_tokens=1000*sum(r['selected'] for r in rs)/tokens if tokens else None))
 write(OUT/'results.json',rows)
 replay=[]
 for q in protocol['questions']:
  qid=q['qid'];t=load(OUT/'terminal'/f'{qid}.json')
  if t['failure']:continue
  timeline=load(OUT/'timelines'/f'{qid}.json');control=load(OUT/'controls'/f'{qid}.json')
  for method,obj in [('llm_initial_fixed_prefix',control['llm_initial_fixed_prefix']),('joint_dynamic',t['methods']['joint_dynamic'])]:
   full={s:obj['details'][s]['read_ids'] for s in ['text','image']}
   anchor={s:full[s][:2] for s in full} if method=='llm_initial_fixed_prefix' else t['checkpoint_paid']
   for b in [10,20,30]:
    sel=proportional_prefix(full,anchor,b);docs=credited_docs(timeline,sel);v=score(sum(docs.values(),[]),gold[qid]);v['selected']=sum(map(len,sel.values()))
    replay.append(dict(qid=qid,method=method,budget=b,**v))
 write(OUT/'budget-replay.json',dict(qualification='Cached B30 plan truncation, not fresh budget-conditioned inference; retains initial anchors and feedback checkpoint.',results=replay))
 report=dict(questions=5,engineering_pilot=True,not_generalization_estimate=True,methods=summary,failures=failures,usage=dict(usage),
             valid_calls=len(list((OUT/'calls').glob('*/validated.json'))),attempts=len(list((OUT/'calls').glob('*/started.json'))),
             no_final_reader=True,source_model=protocol['model'],frozen_core_hashes_verified=True,all_selections_sealed_before_scoring=True,
             annotation_adapter_sha256=sha(BASE/'annotation-adapter.json'),next='Audit adapter and failure modes before scaling the remaining frozen sample. Do not tune on these outcomes.')
 write(OUT/'summary.json',report);write(OUT/'status.json',dict(stage='pilot_complete_evaluated',completed=5,valid_model_returns=report['valid_calls'],summary='summary.json'))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
