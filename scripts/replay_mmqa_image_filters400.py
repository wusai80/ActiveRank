"""H36/B30 image filtering replay on all400; no new generation.

Compare0.85,0.999,exact-only with fixed initial/feedback quotas. Preserve all
failure cases. Seal plans before scoring. Audit exact-alias credit uniformly.
"""
from copy import deepcopy
from collections import defaultdict
import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.image_redundancy import ImageRedundancy
from activeprobe.metadata_jump_probe import select
from activeprobe.aggregate_once import pack,continue_selection
from activeprobe.text_read_filter import exact_hash
OUT=ROOT/'outputs/mmqa-image-filters400-20261203'
THRESHOLDS=[0.85,0.999,None]
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
 assert not OUT.exists();OUT.mkdir();pins={}
 def read(p):pins[str(p.relative_to(ROOT))]=sha(p);return load(p)
 for f in [Path(__file__)]+[ROOT/'activeprobe'/n for n in ['image_redundancy.py','metadata_jump_probe.py','aggregate_once.py','text_read_filter.py']]:pins[str(f.relative_to(ROOT))]=sha(f)
 cfg=read(ROOT/'configs/need-conditioned-dependencies-v4.json')
 emb=read(ROOT/'outputs/mmqa-validation300-pool-20261130/image-embeddings.json');mat=np.asarray(emb['image_embeddings'],dtype=float);mat/=np.linalg.norm(mat,axis=1,keepdims=True);vectors=dict(zip(emb['image_ids'],mat))
 hashes=read(ROOT/'outputs/mmqa-common400-deeper-initial-20261202/canonical-image-hashes.json')
 texts=read(ROOT/'outputs/mmqa-validation300-pool-20261130/text-catalog.json');text_hashes={r['id']:exact_hash(r['text']) for r in texts}
 pilot={q['qid'] for q in read(ROOT/'outputs/mmqa-filter-ablation30-20261203/sample-lock.json')['questions']}
 questions=[];feedback={}
 for cohort,stem,offset in [('original100_reconciled','old100-common400',0),('fresh300','validation300',100)]:
  run=ROOT/f'outputs/mmqa-{stem}-run-20261130';proto=read(run/'protocol.json')
  questions += [dict(**q,cohort=cohort,stem=stem,combined_index=offset+q['index'],stratum='pilot30' if q['qid'] in pilot else 'remaining370') for q in proto['questions']]
  for f in (run/'calls').glob('*/validated.json'):
   d=load(f)['response']
   if not isinstance(d,dict) or 'candidate_decisions' not in d:continue
   ip=run/'inputs'/f.parent.name/'input.json';inp=read(ip);key=(stem,inp['question'])
   if key in feedback:assert feedback[key][0]==d
   feedback[key]=(read(f)['response'],inp)
 assert len(questions)==len({q['qid'] for q in questions})==400
 write(OUT/'protocol.json',dict(questions=questions,budget=30,horizon=36,thresholds=THRESHOLDS,new_llm_calls=0,
  held_fixed='Text screening, source rankings, initial source quotas, initial reads, historical checkpoint, cached feedback priorities/quotas/stop.',
  failure_handling='Six shared initial failures retain original unfiltered fallback. Feedback failure retains checkpoint and frozen static quotas without priorities. Initial stops stay at4.',
  evaluation='Report historical pipeline alias credit, uniformly recomputed exact-payload credit for every method, and strict selected-ID coverage. Uniform groups use normalized text/canonical image hashes within rawH36.',
  qualification='Replay of cached judgments, not newly elicited no-filter feedback or reader accuracy. Remaining370 excluded from threshold pilot, but not an untouched benchmark split.'))
 plans=[];checks=0
 for q in questions:
  run=ROOT/f"outputs/mmqa-{q['stem']}-run-20261130";fn=q['qid']+'.json'
  t=read(run/'terminal'/fn);comp=read(run/'comparator-plans'/fn);frozen=read(run/'all-selections'/fn)
  scores=read(ROOT/f"outputs/mmqa-{q['stem']}-gme-20261130/remote-results/terminal"/f"P{q['index']:03}.json")['scores'];scores=sorted(scores,key=lambda r:(-r['score'],r['id']))
  original=comp['timeline'];quota=t['methods']['static_jump']['paid_counts'];cp=t['checkpoint_paid'];failed=t['no_feedback_reason']=='shared_initial_failure'
  response=feedback[(q['stem'],q['question'])][0] if t['feedback_valid'] else None
  if response is not None:
   inp=feedback[(q['stem'],q['question'])][1]
   assert {d['id'] for d in inp['documents']+inp['images'] if d['id']!='C01'}=={i for s in cp for i in cp[s]}
  groups={}
  for s,rs in original.items():
   grouped=defaultdict(list)
   for r in rs:grouped[(hashes if s=='image' else text_hashes)[r['doc_id']]].append(r['doc_id'])
   groups[s]={did:ids for ids in grouped.values() for did in ids}
  arms={}
  for threshold in THRESHOLDS:
   key='exact_only' if threshold is None else f'{threshold:g}';tl=deepcopy(original);rows=tl['image']
   if not failed:
    screen=ImageRedundancy({r['id']:hashes[r['doc_id']] for r in rows},{r['id']:vectors[r['doc_id']] for r in rows},[r['id'] for r in rows[:2]],threshold)
    new=[]
    for r in rows:
     d=dict(action='read') if r['rank']<=2 else screen.classify(r['id'])
     if r['rank']>2 and d['action']=='read':screen.add(r['id'])
     new.append(dict(**{k:v for k,v in r.items() if k not in ['action','representative','similarity']},**d))
    tl['image']=new
    if threshold==.85:
     for a,b in zip(new,original['image']):
      for k in ['action','representative']:assert a.get(k)==b.get(k),(q['qid'],a['id'],k)
    picked=select(tl,quota,cfg);initial=pack(tl,{s:picked[s]['read_ids'] for s in tl})
   else:initial=t['methods']['static_jump']
   conflicts=[] if cp is None else [r['id'] for s,rs in tl.items() for r in rs if r['id'] in cp[s] and r['action']!='read']
   assert not conflicts,(q['qid'],key,conflicts)
   if response is not None:full=continue_selection(tl,cp,response['additional_quota'],response['candidate_decisions'],cfg)
   elif cp is not None:full=continue_selection(tl,cp,{s:quota[s]-len(cp[s]) for s in cp},[],cfg)
   else:full=initial
   eligible={s:[r['id'] for r in rs if r['action']=='read'] for s,rs in tl.items()};allids=set().union(*map(set,eligible.values()))
   gids=[r['id'] for r in scores if r['id'] in allids][:30]
   methods=dict(equal_fixed_prefix=pack(tl,{s:ids[:15] for s,ids in eligible.items()}),
     llm_initial_fixed_prefix=pack(tl,{s:ids[:quota[s]] for s,ids in eligible.items()}),
     initial_jump=initial,cached_feedback_continuation=full,
     gme_top30_filtered=pack(tl,{s:[i for i in gids if i.startswith('T' if s=='text' else 'I')] for s in tl}),
     gme_top30_raw=frozen['methods']['gme_raw_fixed_top30'])
   for name,m in methods.items():
    assert sum(m['paid_counts'].values())<=30
    if name in ['initial_jump','llm_initial_fixed_prefix']:assert m['paid_counts']==quota
   assert full['paid_counts']==t['methods']['joint_dynamic']['paid_counts']
   if key=='0.85':
    mapping=dict(equal_fixed_prefix='equal_fixed_prefix',llm_initial_fixed_prefix='llm_initial_fixed_prefix',initial_jump='static_jump',cached_feedback_continuation='joint_dynamic',gme_top30_filtered='gme_fixed_top30',gme_top30_raw='gme_raw_fixed_top30')
    for name,old in mapping.items():assert methods[name]==frozen['methods'][old],(q['qid'],name);checks+=1
   arms[key]=dict(methods=methods,image_timeline=tl['image'],pool=pack(tl,eligible),
    image_near_removed=sum(r['action']=='near_discard' for r in tl['image']),image_exact_aliases=sum(r['action']=='exact_alias' for r in tl['image']))
  plans.append(dict(**q,text_timeline=original['text'],alias_groups=groups,thresholds=arms,initial_failure=failed,feedback_valid=t['feedback_valid'],checkpoint=cp))
  if len(plans)%100==0:print('Selected',len(plans),'of400',flush=True)
 write(OUT/'selections.json',plans);write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins,baseline_exact_checks=checks))
 ids={q['qid'] for q in questions}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
  gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for l in f if (q:=json.loads(l))['qid'] in ids}
 oldrows={r['qid']:r for r in load(ROOT/'outputs/mmqa-common400-results-20261130/results400.json')}
 def metric(docs,g):return dict(complete=all(g[s]<=docs[s] for s in g),recall=sum(len(g[s]&docs[s]) for s in g)/sum(map(len,g.values())))
 results=[]
 for p in plans:
  g=gold[p['qid']];arms={}
  for key,arm in p['thresholds'].items():
   ms={}
   rows=dict(text=p['text_timeline'],image=arm['image_timeline'])
   for name,m in arm['methods'].items():
    selected={s:{r['doc_id'] for r in rs if r['id'] in m['details'][s]['read_ids']} for s,rs in rows.items()}
    uniform={s:{alias for did in ds for alias in p['alias_groups'][s][did]} for s,ds in selected.items()}
    ms[name]=dict(pipeline=metric({s:set(v) for s,v in m['selected_doc_ids'].items()},g),uniform_exact=metric(uniform,g),strict_ids=metric(selected,g),
      selected=sum(m['paid_counts'].values()),source_counts=m['paid_counts'])
    if key=='0.85':assert ms[name]['pipeline']['complete']==oldrows[p['qid']]['outcomes'][mapping[name]]
   pooldocs={s:set(ds) for s,ds in arm['pool']['selected_doc_ids'].items()}
   arms[key]=dict(methods=ms,pool_complete=metric(pooldocs,g)['complete'],image_near_removed=arm['image_near_removed'],image_exact_aliases=arm['image_exact_aliases'])
  results.append(dict(**{k:p[k] for k in ['qid','combined_index','cohort','stratum','question']},thresholds=arms))
 def agg(rs):
  out={}
  for key in rs[0]['thresholds']:
   ms={}
   for m in rs[0]['thresholds'][key]['methods']:
    ds=[r['thresholds'][key]['methods'][m] for r in rs];modes={}
    for mode in ['pipeline','uniform_exact','strict_ids']:
     modes[mode]=dict(complete=sum(d[mode]['complete'] for d in ds),coverage_percent=100*sum(d[mode]['complete'] for d in ds)/len(rs),
      macro_recall_percent=100*sum(d[mode]['recall'] for d in ds)/len(rs),
      wins=sum(r['thresholds'][key]['methods'][m][mode]['complete'] and not r['thresholds']['0.85']['methods'][m][mode]['complete'] for r in rs),
      losses=sum(not r['thresholds'][key]['methods'][m][mode]['complete'] and r['thresholds']['0.85']['methods'][m][mode]['complete'] for r in rs))
    ms[m]=dict(**modes,mean_selected=sum(d['selected'] for d in ds)/len(rs))
   out[key]=dict(methods=ms,pool_complete=sum(r['thresholds'][key]['pool_complete'] for r in rs),image_near_removed=sum(r['thresholds'][key]['image_near_removed'] for r in rs),image_exact_aliases=sum(r['thresholds'][key]['image_exact_aliases'] for r in rs))
  return dict(questions=len(rs),thresholds=out)
 summary=dict(all400=agg(results),remaining370=agg([r for r in results if r['stratum']=='remaining370']),pilot30=agg([r for r in results if r['stratum']=='pilot30']),
  cohorts={c:agg([r for r in results if r['cohort']==c]) for c in ['original100_reconciled','fresh300']},new_llm_calls=0,baseline_exact_checks=checks)
 write(OUT/'results400.json',results);write(OUT/'summary.json',summary)
 assert all(sha(ROOT/n)==h for n,h in pins.items())
 lines=['H36/B30 image-filter replay;400 questions; zero new LLM calls. Same quotas/checkpoint/cached feedback. Six shared initial failures retain their original unfiltered fallback.','Historical pipeline credit and uniform exact-payload credit are both shown; neither is answer accuracy.']
 for group in ['all400','remaining370','pilot30']:
  lines+=['',group,'threshold | method | historical complete | uniform exact complete | strict-ID complete | W/L historical | W/L uniform | mean selected']
  for key,a in summary[group]['thresholds'].items():
   for m,d in a['methods'].items():
    lines.append(f"{key} | {m} | {d['pipeline']['complete']} | {d['uniform_exact']['complete']} | {d['strict_ids']['complete']} | {d['pipeline']['wins']}/{d['pipeline']['losses']} | {d['uniform_exact']['wins']}/{d['uniform_exact']['losses']} | {d['mean_selected']:.4f}")
   lines.append(f"Near removed={a['image_near_removed']}; exact aliases={a['image_exact_aliases']}; pipeline pool ceiling={a['pool_complete']}")
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
