"""All400 extension of frozen soft-image pilot; no new inference or tuning."""
import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.image_soft_selection import select_soft
OUT=ROOT/'outputs/mmqa-soft-image400-20261203'
PRIOR=ROOT/'outputs/mmqa-image-filters400-20261203'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def main():
 assert not OUT.exists();OUT.mkdir();pins={}
 def read(p):pins[str(p.relative_to(ROOT))]=sha(p);return load(p)
 for f in [Path(__file__),ROOT/'activeprobe/image_soft_selection.py',ROOT/'activeprobe/aggregate_once.py',ROOT/'activeprobe/need_conditioned_online.py']:
  pins[str(f.relative_to(ROOT))]=sha(f)
 old=read(PRIOR/'selections.json');assert sha(PRIOR/'selections.json')==read(PRIOR/'selection-lock.json')['selections_sha256']
 cfg=read(ROOT/'configs/need-conditioned-dependencies-v4.json')
 emb=read(ROOT/'outputs/mmqa-validation300-pool-20261130/image-embeddings.json')
 mat=np.asarray(emb['image_embeddings'],dtype=np.float64);mat/=np.linalg.norm(mat,axis=1,keepdims=True);vec=dict(zip(emb['image_ids'],mat))
 # Freeze the formula before any new outcome scoring; no coefficient sweep.
 write(OUT/'protocol.json',dict(questions=400,budget=30,horizon=36,new_llm_calls=0,
  sample='All400 original questions; report pilot30 and remaining370 separately. Existing cached judgments; not a newly held-out benchmark.',
  arms=['hard_0.85','hard_0.999','exact_only','soft_visual','soft_same_entity'],
  formula='base_score * (1 - 0.75 * clip((max_sim - 0.85)/0.15, 0, 1)); feedback priority remains the first lexicographic key.',
  coefficient='0.85 from original image threshold; minimum multiplier0.25 reuses existing repeat_title_discount. No parameter fitting.',
  reference='Already selected images only; same_entity restricts comparisons to identical nonempty normalized titles. This is an entity proxy, not a semantic-equivalence guarantee.',
  scope='Text filters and selection unchanged; exact image aliases retained; soft arms never hard-exclude near matches. Initial quotas, checkpoint, cached feedback/stop fixed.',
  limitations='Cached feedback was generated on the original pool. No new LLM judgments, no final-reader answers, and no demonstrated token reduction.'))
 feedback={}
 for stem in ['old100-common400','validation300']:
  run=ROOT/f'outputs/mmqa-{stem}-run-20261130';wanted={p['question'] for p in old if ('old100-common400' if p['cohort']=='original100_reconciled' else 'validation300')==stem}
  for f in (run/'calls').glob('*/validated.json'):
   d=load(f)['response']
   if not isinstance(d,dict) or 'candidate_decisions' not in d:continue
   ip=run/'inputs'/f.parent.name/'input.json';inp=load(ip)
   if inp['question'] in wanted:
    feedback[(stem,inp['question'])]=read(f)['response'];read(ip)
 plans=[];regressions=0
 for p in old:
  stem='old100-common400' if p['cohort']=='original100_reconciled' else 'validation300'
  t=read(ROOT/f'outputs/mmqa-{stem}-run-20261130/terminal'/f"{p['qid']}.json")
  tl=dict(text=p['text_timeline'],image=p['thresholds']['exact_only']['image_timeline'])
  sims={r['id']:{v['id']:float(vec[r['doc_id']]@vec[v['doc_id']]) for v in tl['image']} for r in tl['image']}
  arms={name:dict(methods={m:p['thresholds'][k]['methods'][m] for m in ['initial_jump','cached_feedback_continuation']})
    for name,k in [('hard_0.85','0.85'),('hard_0.999','0.999'),('exact_only','exact_only')]}
  quota=t['methods']['static_jump']['paid_counts'];first={s:[r['id'] for r in rs[:2]] for s,rs in tl.items()}
  cp=t['checkpoint_paid'];resp=feedback[(stem,p['question'])] if t['feedback_valid'] else None
  for mode in ['none','visual','same_entity']:
   if t['no_feedback_reason']=='shared_initial_failure':
    initial=arms['exact_only']['methods']['initial_jump'];full=arms['exact_only']['methods']['cached_feedback_continuation'];trace0=trace1={s:[] for s in tl}
   else:
    initial,trace0=select_soft(tl,first,{s:quota[s]-2 for s in tl},[],cfg,sims,mode=mode)
    if resp is not None:full,trace1=select_soft(tl,cp,resp['additional_quota'],resp['candidate_decisions'],cfg,sims,mode=mode)
    elif cp is not None:full,trace1=select_soft(tl,cp,{s:quota[s]-len(cp[s]) for s in cp},[],cfg,sims,mode=mode)
    else:full,trace1=initial,trace0
   ms=dict(initial_jump=initial,cached_feedback_continuation=full)
   if mode=='none':
    assert ms==arms['exact_only']['methods'];regressions+=2;continue
   for m,v in ms.items():
    assert v['paid_counts']==arms['exact_only']['methods'][m]['paid_counts']
    assert v['details']['text']==arms['exact_only']['methods'][m]['details']['text']
    assert sum(v['paid_counts'].values())<=30
   arms['soft_'+mode]=dict(methods=ms,traces=dict(initial_jump=trace0,cached_feedback_continuation=trace1))
  for arm in arms.values():
   arm['image_diagnostics']={}
   for m,v in arm['methods'].items():
    chosen=v['details']['image']['read_ids'];original=arms['exact_only']['methods'][m]['details']['image']['read_ids']
    pairs=[(a,b,sims[a][b]) for i,a in enumerate(chosen) for b in chosen[i+1:]]
    arm['image_diagnostics'][m]=dict(replacements_vs_exact_only=len(set(chosen)-set(original)),
     pairs_ge_085=sum(sim>=.85 for a,b,sim in pairs),pairs_ge_095=sum(sim>=.95 for a,b,sim in pairs),
     max_read_rank=max(v['details']['image']['read_ranks']))
  plans.append(dict(**{k:p[k] for k in ['qid','combined_index','stratum','question']},timelines=tl,similarities=sims,arms=arms))
 write(OUT/'selections.json',plans);write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins))
 ids={p['qid'] for p in plans}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
  gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for l in f if (q:=json.loads(l))['qid'] in ids}
 results=[]
 for p in plans:
  g=gold[p['qid']];arms={}
  for name,arm in p['arms'].items():
   ms={}
   for m,v in arm['methods'].items():
    ms[m]=dict(complete=all(g[s]<=set(v['selected_doc_ids'][s]) for s in g),
     recall=sum(len(g[s]&set(v['selected_doc_ids'][s])) for s in g)/sum(map(len,g.values())),
     selected=sum(v['paid_counts'].values()),image_diagnostics=arm['image_diagnostics'][m])
   arms[name]=ms
  results.append(dict(**{k:p[k] for k in ['qid','combined_index','stratum','question']},arms=arms))
 write(OUT/'results400.json',results)
 def agg(rs):
  out={}
  for name in rs[0]['arms']:
   out[name]={}
   for m in rs[0]['arms'][name]:
    ds=[r['arms'][name][m] for r in rs]
    out[name][m]=dict(complete=sum(d['complete'] for d in ds),mean_recall=sum(d['recall'] for d in ds)/len(rs),
     mean_selected=sum(d['selected'] for d in ds)/len(rs),
     wins_vs_exact=sum(r['arms'][name][m]['complete'] and not r['arms']['exact_only'][m]['complete'] for r in rs),
     losses_vs_exact=sum(not r['arms'][name][m]['complete'] and r['arms']['exact_only'][m]['complete'] for r in rs),
     changed_image_sets=sum(d['image_diagnostics']['replacements_vs_exact_only']>0 for d in ds),
     image_replacements=sum(d['image_diagnostics']['replacements_vs_exact_only'] for d in ds),
     selected_pairs_ge_085=sum(d['image_diagnostics']['pairs_ge_085'] for d in ds),
     selected_pairs_ge_095=sum(d['image_diagnostics']['pairs_ge_095'] for d in ds),
     mean_max_image_rank=sum(d['image_diagnostics']['max_read_rank'] for d in ds)/len(ds))
  return dict(questions=len(rs),arms=out)
 summary=dict(pilot30=agg([r for r in results if r['stratum']=='pilot30']),remaining370=agg([r for r in results if r['stratum']=='remaining370']),all400=agg(results),zero_penalty_exact_reproductions=regressions)
 write(OUT/'summary.json',summary)
 for n,h in pins.items():assert sha(ROOT/n)==h
 lines=['Soft image redundancy; H36/B30, all400 archived questions, zero new LLM calls.',
 'Exact aliases retained; no near-image hard exclusion for soft arms. Same source quotas and cached feedback.',
 'Soft penalty uses selected images only, floor0.85 and minimum multiplier0.25; no tuning.',
 'Pilot30 and remaining370 reported separately. No answer/token-efficiency claim.']
 for group in ['all400','remaining370','pilot30']:
  lines+=['',group,'arm | initial coverage | cached feedback coverage | feedback W/L vs exact | changed image sets | selected image pairs >=.85']
  for name,ms in summary[group]['arms'].items():
   a=ms['cached_feedback_continuation'];lines.append(f"{name} | {ms['initial_jump']['complete']} | {a['complete']} | {a['wins_vs_exact']}/{a['losses_vs_exact']} | {a['changed_image_sets']} | {a['selected_pairs_ge_085']}")
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
