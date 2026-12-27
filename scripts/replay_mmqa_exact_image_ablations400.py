"""Cumulative J/P/S/Q execution ablation under exact-only image screening.

All400, B30/H36, zero new model calls. Preserve historical initial quotas and
feedback/checkpoint. Add a neutral checkpoint-retention bridge so candidate
priority effects are not confounded with retaining the old acquired records.
"""
from pathlib import Path
import sys,json,gzip,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.aggregate_once import continue_selection,pack
OUT=ROOT/'outputs/mmqa-exact-image-ablations400-20261203'
SOURCE=ROOT/'outputs/mmqa-image-filters400-20261203'
CHAIN=['initial_prefix','initial_jump','checkpoint_neutral','candidate_only','candidate_stop','joint_dynamic']
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
 assert not OUT.exists();OUT.mkdir();pins={}
 def read(p):pins[str(p.relative_to(ROOT))]=sha(p);return load(p)
 for f in [Path(__file__),ROOT/'activeprobe/aggregate_once.py']:pins[str(f.relative_to(ROOT))]=sha(f)
 old=read(SOURCE/'selections.json');assert sha(SOURCE/'selections.json')==read(SOURCE/'selection-lock.json')['selections_sha256']
 cfg=read(ROOT/'configs/need-conditioned-dependencies-v4.json');feedback={};tablegroups={}
 for stem in ['old100-common400','validation300']:
  run=ROOT/f'outputs/mmqa-{stem}-run-20261130'
  tablegroups.update(read(run/'evaluation-contract.json')['table_groups'])
  for f in (run/'calls').glob('*/validated.json'):
   d=load(f)['response']
   if not isinstance(d,dict) or 'candidate_decisions' not in d:continue
   inp=read(run/'inputs'/f.parent.name/'input.json');key=(stem,inp['question'])
   if key in feedback:assert feedback[key]==d
   feedback[key]=read(f)['response']
 write(OUT/'protocol.json',dict(questions=400,budget=30,horizon=36,new_llm_calls=0,
  settings=['original_0.85','exact_only'],chain=CHAIN,
  invariants=['Original rankings and text filters','Frozen initial source quotas','Historical acquired checkpoint retained for every continuation arm','Same cached feedback priorities, stop, and quota fields','All initial/feedback failure cases retained'],
  extra_bridge='checkpoint_neutral replays cheap jumping from the historical checkpoint, without candidate feedback. Compare candidate_only to this bridge to isolate priorities.',
  qualification='Offline execution ablation using responses generated on the original pool; newly eligible candidates remain neutral unless already mentioned. No freshly elicited exact-only feedback or final reader. Source quotas are not recomputed.',
  primary_metric='Complete official text+image support coverage with exact payload aliases. Also report strict IDs and uniform exact-alias audit.'))
 plans=[];baseline_checks=0;new_checks=0
 for p in old:
  run=ROOT/f"outputs/mmqa-{p['stem']}-run-20261130";t=read(run/'terminal'/f"{p['qid']}.json")
  frozen=read(run/'all-selections'/f"{p['qid']}.json")
  resp=feedback[(p['stem'],p['question'])] if t['feedback_valid'] else None
  cp=p['checkpoint'];arms={}
  for setting,key in [('original_0.85','0.85'),('exact_only','exact_only')]:
   saved=p['thresholds'][key];tl=dict(text=p['text_timeline'],image=saved['image_timeline']);initial=saved['methods']['initial_jump'];quotas=initial['paid_counts']
   fixed=None if cp is None else {s:quotas[s]-len(cp[s]) for s in cp}
   neutral=initial if cp is None else continue_selection(tl,cp,fixed,[],cfg)
   if resp is not None:
    candidate=continue_selection(tl,cp,fixed,resp['candidate_decisions'],cfg)
    stopped=pack(tl,cp) if resp['stop'] else candidate
    full=continue_selection(tl,cp,resp['additional_quota'],resp['candidate_decisions'],cfg)
   else:candidate=stopped=full=neutral
   methods=dict(initial_prefix=saved['methods']['llm_initial_fixed_prefix'],initial_jump=initial,
    checkpoint_neutral=neutral,candidate_only=candidate,candidate_stop=stopped,joint_dynamic=full)
   assert full==saved['methods']['cached_feedback_continuation'];new_checks+=1
   for name in ['initial_prefix','initial_jump','checkpoint_neutral','candidate_only']:assert methods[name]['paid_counts']==quotas
   for name,m in methods.items():
    assert sum(m['paid_counts'].values())<=30
    if name in ['checkpoint_neutral','candidate_only','candidate_stop','joint_dynamic'] and cp is not None:
     assert all(set(cp[s])<=set(m['details'][s]['read_ids']) for s in cp)
   if setting=='original_0.85':
    mapping=dict(initial_prefix='llm_initial_fixed_prefix',initial_jump='static_jump',checkpoint_neutral='static_jump',candidate_only='candidate_only',candidate_stop='candidate_stop',joint_dynamic='joint_dynamic')
    for name,m in methods.items():assert m==frozen['methods'][mapping[name]],(p['qid'],name);baseline_checks+=1
   else:
    for name,prior in [('initial_prefix','llm_initial_fixed_prefix'),('initial_jump','initial_jump')]:assert methods[name]==saved['methods'][prior];new_checks+=1
   arms[setting]=dict(methods=methods,timeline=tl)
  plans.append(dict(**{k:p[k] for k in ['qid','combined_index','cohort','stratum','question']},
   table_id=tablegroups[p['qid']],feedback_valid=t['feedback_valid'],feedback_stop=resp['stop'] if resp else None,
   checkpoint=cp,feedback_response=resp,alias_groups=p['alias_groups'],settings=arms))
 write(OUT/'selections.json',plans);write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins,baseline_exact_checks=baseline_checks,new_endpoint_checks=new_checks))
 wanted={p['qid'] for p in plans}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
  gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for l in f if (q:=json.loads(l))['qid'] in wanted}
 def metric(ds,g):return dict(complete=all(g[s]<=ds[s] for s in g),recall=sum(len(g[s]&ds[s]) for s in g)/sum(map(len,g.values())))
 results=[]
 for p in plans:
  g=gold[p['qid']];settings={}
  for setting,arm in p['settings'].items():
   ms={}
   for name,m in arm['methods'].items():
    strict={s:{r['doc_id'] for r in rows if r['id'] in m['details'][s]['read_ids']} for s,rows in arm['timeline'].items()}
    uni={s:{d for x in ds for d in p['alias_groups'][s][x]} for s,ds in strict.items()}
    basic=metric({s:set(ds) for s,ds in m['selected_doc_ids'].items()},g)
    assert basic==metric(uni,g),(p['qid'],setting,name,'uniform alias mismatch')
    ms[name]=dict(**basic,strict_ids=metric(strict,g),selected=sum(m['paid_counts'].values()),source_counts=m['paid_counts'])
   settings[setting]=ms
  results.append(dict(**{k:p[k] for k in ['qid','combined_index','cohort','stratum','question','table_id']},settings=settings))
 def pair(rs,setting,before,after):
  aa=[r['settings'][setting][before] for r in rs];bb=[r['settings'][setting][after] for r in rs]
  return dict(before=before,after=after,wins=sum(b['complete'] and not a['complete'] for a,b in zip(aa,bb)),losses=sum(a['complete'] and not b['complete'] for a,b in zip(aa,bb)),
   recall_improves=sum(b['recall']>a['recall']+1e-12 for a,b in zip(aa,bb)),recall_declines=sum(b['recall']<a['recall']-1e-12 for a,b in zip(aa,bb)),
   fewer_records=sum(b['selected']<a['selected'] for a,b in zip(aa,bb)),more_records=sum(b['selected']>a['selected'] for a,b in zip(aa,bb)),
   record_delta=sum(b['selected']-a['selected'] for a,b in zip(aa,bb)),source_counts_changed=sum(a['source_counts']!=b['source_counts'] for a,b in zip(aa,bb)))
 def agg(rs):
  out={}
  for setting in ['original_0.85','exact_only']:
   stats={}
   for m in CHAIN:
    ds=[r['settings'][setting][m] for r in rs];stats[m]=dict(complete=sum(d['complete'] for d in ds),coverage_percent=100*sum(d['complete'] for d in ds)/len(rs),
     macro_recall_percent=100*sum(d['recall'] for d in ds)/len(rs),mean_selected=sum(d['selected'] for d in ds)/len(rs),strict_complete=sum(d['strict_ids']['complete'] for d in ds))
   out[setting]=dict(stats=stats,components=[pair(rs,setting,a,b) for a,b in zip(CHAIN,CHAIN[1:])])
  return dict(questions=len(rs),settings=out)
 summary=dict(all400=agg(results),pilot30=agg([r for r in results if r['stratum']=='pilot30']),remaining370=agg([r for r in results if r['stratum']=='remaining370']),
  cohorts={c:agg([r for r in results if r['cohort']==c]) for c in ['original100_reconciled','fresh300']},new_llm_calls=0,
  baseline_exact_checks=baseline_checks,new_endpoint_checks=new_checks)
 write(OUT/'results400.json',results);write(OUT/'summary.json',summary)
 assert all(sha(ROOT/n)==h for n,h in pins.items())
 lines=['Exact-only image deduplication: J/P/S/Q ablations,400 questions, B30/H36; zero new LLM calls.',
 'Historical initial quotas/checkpoint/feedback held fixed. Neutral checkpoint bridge isolates priorities from checkpoint retention. No pipeline defaults or manuscript edits.']
 for group in ['all400','remaining370','pilot30']:
  lines+=['',group]
  for setting,block in summary[group]['settings'].items():
   lines += [setting,'method | covered | coverage% | recall% | mean selected | wins/losses vs preceding']
   for i,m in enumerate(CHAIN):
    d=block['stats'][m];pairstr='-' if i==0 else f"{block['components'][i-1]['wins']}/{block['components'][i-1]['losses']}"
    lines.append(f"{m} | {d['complete']} | {d['coverage_percent']:.2f} | {d['macro_recall_percent']:.4f} | {d['mean_selected']:.4f} | {pairstr}")
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
