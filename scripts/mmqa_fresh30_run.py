"""Fresh30 fixed-initial-quota EASE + three controls + blinded matched readers."""
import argparse,gzip,hashlib,json,sys,time,shutil,fcntl
from pathlib import Path
from copy import deepcopy
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/private/tmp/activerank-wide-eval-deps-20261124');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.text_read_filter import exact_hash
import mmqa_aggregate30 as base
from activeprobe.aggregate_once import pack,validate,continue_selection
from activeprobe.aggregate_comparison import prepare_selection
OUT=ROOT/'outputs/mmqa-fresh30-run-20261203';POOL=ROOT/'outputs/mmqa-fresh30-pool-20261203';GME=ROOT/'outputs/mmqa-fresh30-gme-20261203'
METHODS=['ease','equal_fixed_prefix','llm_initial_fixed_prefix','gme_raw_top30']
load,sha,write,save=base.load,base.sha,base.write,base.save

def status(stage,**extra):
 OUT.mkdir(exist_ok=True)
 d=dict(stage=stage,updated_unix=time.time(),questions=30,controller_completed=len(list((OUT/'terminal').glob('*.json'))),
  reader_completed=len(list((OUT/'readers').glob('*/validated.json'))),valid_calls=len(list((OUT/'calls').glob('*/validated.json'))),**extra)
 tmp=OUT/'status.next.json';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'status.json');print(json.dumps(d),flush=True)

def install():
 base.OUT=OUT;base.POOL=POOL;base.status=status;base.install()
 base.old.initial_failure=base.initial_failure

def prepare():
 assert not (OUT/'protocol.json').exists();OUT.mkdir(exist_ok=True)
 sample=load(POOL/'questions.json');assert len(sample)==30
 assert sha(POOL/'rankings.json')==load(POOL/'rankings-lock.json')['rankings_sha256']
 tables={t['id']:dict(title=t['title'],table_name=t['table']['table_name'],header=[c['column_name'] for c in t['table']['header']],rows=[[c['text'] for c in row] for row in t['table']['table_rows']]) for t in load(POOL/'common-tables.json')}
 write(OUT/'common-tables.json',{q['qid']:tables[q['metadata']['table_id']] for q in sample})
 prior=ROOT/'outputs/mmqa-validation300-run-20261130';shutil.copyfile(prior/'legacy-initial-config.json',OUT/'legacy-initial-config.json')
 p=load(prior/'protocol.json');cfg=dict(p['config'],image_similarity=None)
 proto=dict(questions=load(POOL/'inference-questions.json'),config=cfg,model=base.old.native.MODEL,effort=base.old.native.EFFORT,
  needs_prompt=p['needs_prompt'],parameter_prompt=p['parameter_prompt'],aggregation_prompt=(ROOT/'prompts/aggregate-fixed-quota-v1.txt').read_text(),reader_prompt=(ROOT/'prompts/mmqa-controlled-reader-v1.txt').read_text(),
  max_model_calls=210,max_attempts=210,max_no_output_transport_retries=0,request_start_spacing_seconds=15,concurrency=1,
  budget=30,horizon=36,methods=METHODS,initial_depths={'text':2,'image':2},checkpoint=8,
  strategy='Fresh two-call initial semantic planning and local B30 quotas; exact-only image dedup, original text screening, non-prefix selection, one fresh fixed-quota candidate-priority/stopping feedback. No quota revision.',
  alias_credit='Uniform canonical-image/normalized-text payload groups within rawH36 for all four arms. Alias titles supplied consistently; strict-ID coverage also reported.',
  reader='Same model/prompt across four arms; actual native images and original text/shared table, no requirements/scores/selection rationale; deterministic context order; exact identical input/image hashes share one reader receipt.',
  split='Previously unexposed official train questions. All84 matchingdev questions were already registered; no official held-out or resource-disjoint claim.',
  failure='Original shared15+15 fallback on initial contract failure. Static jump fallback on feedback contract failure. Three consecutive initial failures pause. No retries of completed semantic outputs. Transport errors pause. Reader malformed output retained as failure, scored empty.',
  authorization='User approved fresh30 strategy+four-arm answer evaluation on20261203. Maximum90 controller +120 reader calls. Public evidence only; no gold/reference answers transmitted.',
  scoring='Seal all controller/control selections and all reader outputs before accessing gold answers/supports. Official MMQA list EM/F1 plus support coverage. Record controller and reader usage separately; encoder time separate.')
 pins=[Path(__file__),Path(base.__file__),Path(base.old.__file__),Path(base.old.native.__file__),ROOT/'scripts/mmqa_conditional_acquisition_pilot.py',ROOT/'prompts/aggregate-fixed-quota-v1.txt',ROOT/'prompts/mmqa-controlled-reader-v1.txt',OUT/'common-tables.json',OUT/'legacy-initial-config.json',ROOT/'upstream/multimodalqa-v16/evaluate.py',ROOT/'upstream/multimodalqa-v16/common_utils.py']
 pins+=list((ROOT/'activeprobe').glob('*.py'));pins+=[POOL/n for n in ['questions.json','sample-lock.json','inference-questions.json','rankings.json','rankings-lock.json','image-embeddings.json','image-receipts.json','asset-quality.json','text-catalog.json','image-catalog.json']]
 proto['input_hashes']={str(f):sha(f) for f in pins};write(OUT/'protocol.json',proto);status('prepared')

def run_question(q,p):
 target=OUT/'terminal'/f"{q['qid']}.json"
 if target.exists():return load(target)
 failure_path=OUT/'initial-failures'/f"{q['qid']}.json"
 a=None if failure_path.exists() else base.old.initial(q,p)
 resp=None;failure=None;cp=None;no_feedback=None
 if a is None:
  failure=load(failure_path);no_feedback='shared_initial_failure'
  tl={s:[dict(r,action='read') for r in rs] for s,rs in base.old.record_lists(q).items()}
  baseline=pack(tl,{s:[r['id'] for r in rs[:15]] for s,rs in tl.items()});ease=baseline;quotas=baseline['paid_counts']
 else:
  tl=base.old.timelines(q,a,p['config']);allocation=base.old.plan(a['state'],a['parameters'],tl,p['config'],a['acquisition'],a['priorities'])
  save(OUT/'initial-plans'/f"{q['qid']}.json",allocation)
  quotas=allocation['paid_counts'];baseline,cp=prepare_selection(tl,quotas,p['config'])
  save(OUT/'checkpoints'/f"{q['qid']}.json",dict(baseline=baseline,paid=cp))
  ease=baseline
  if sum(map(len,cp.values()))<8:no_feedback='initial_stop_below_eight'
  else:
   data,files=base.old.evidence(q,cp);fields=['id','title','rank','scope_match','question_match','cross_source_match']
   remaining={s:[{k:r[k] for k in fields if k in r} for r in rs if r['action']=='read' and r['id'] not in cp[s]] for s,rs in tl.items()}
   fixed={s:quotas[s]-len(cp[s]) for s in cp}
   data.update(initial_requirements=a['state']['requirements'],remaining_metadata=remaining,total_paid_budget=30,
    already_paid_counts={s:len(cp[s]) for s in cp},remaining_budget=sum(fixed.values()),fixed_additional_quotas=fixed,original_total_quotas=quotas,metadata_horizon=36,common_table_is_fixed_background=True)
   receipt=base.invoke(f"A{q['index']:02d}F",data,files,p['aggregation_prompt'],p)
   try:
    r=receipt['response'];assert set(r)=={'evidence_summary','requirements','candidate_decisions','stop','selection_reason'}
    adapted={k:v for k,v in r.items() if k!='selection_reason'};adapted.update(additional_quota={s:0 for s in fixed} if r['stop'] else fixed,allocation_reason=r['selection_reason'])
    resp=validate(adapted,data)
    ease=pack(tl,cp) if resp['stop'] else continue_selection(tl,cp,fixed,resp['candidate_decisions'],p['config'])
   except Exception as exc:
    failure=dict(stage='feedback_contract',error=repr(exc),fallback='static_jump',repaired=False);save(OUT/'failures'/f"A{q['index']:02d}F.json",failure)
 eligible={s:[r['id'] for r in rs if r['action']=='read'] for s,rs in tl.items()}
 controls=dict(equal_fixed_prefix=pack(tl,{s:ids[:15] for s,ids in eligible.items()}),llm_initial_fixed_prefix=pack(tl,{s:ids[:quotas[s]] for s,ids in eligible.items()}))
 methods=dict(ease=ease,**controls)
 for m in methods.values():assert sum(m['paid_counts'].values())<=30
 write(OUT/'comparator-plans'/f"{q['qid']}.json",dict(**q,timeline=tl,controls=controls))
 result=dict(**q,methods=methods,static_jump=baseline,failure=failure,no_feedback_reason=no_feedback,feedback_valid=resp is not None,feedback_stop=resp['stop'] if resp else None,checkpoint_paid=cp)
 write(target,result);status('question_complete',index=q['index']);return result

def controller(limit=None):
 p=load(OUT/'protocol.json');base.verify(p);consecutive=0
 for q in p['questions']:
  if limit and q['index']>limit:break
  r=run_question(q,p);consecutive=consecutive+1 if r['failure'] and r['failure']['stage']=='initial' else 0
  if consecutive>=3:raise RuntimeError('Three consecutive initial contract failures; audit required')
 status('controllers_complete' if len(list((OUT/'terminal').glob('*.json')))==30 else 'controller_bounded_check_complete')

def uniform_aliases(raw,method):
 # Equal evidence credit for equal payloads, irrespective of filtering or arm.
 method=deepcopy(method);aliases=[];strict={}
 for source,rows in raw.items():
  selected=set(method['details'][source]['read_ids']);strict[source]=[r['doc_id'] for r in rows if r['id'] in selected]
  groups=defaultdict(list)
  for r in rows:
   key=sha(base.old.canonical(r['doc_id'])) if source=='image' else exact_hash(r['content'])
   groups[key].append(r)
  credited=set(strict[source])
  for members in groups.values():
   chosen=[r for r in members if r['id'] in selected]
   if not chosen:continue
   representative=chosen[0]['id']
   for r in members:
    credited.add(r['doc_id'])
    if r['id'] not in selected:aliases.append(dict(id=r['id'],source=source,title=r['title'],representative=representative))
  method['selected_doc_ids'][source]=sorted(credited)
 method['strict_selected_doc_ids']=strict;method['reader_aliases']=aliases
 return method

def seal():
 p=load(OUT/'protocol.json');base.verify(p);encoder=load(GME/'remote-results/encoder-summary.json')
 assert encoder['questions']==30 and encoder['protocol_sha256']==sha(GME/'payload/protocol.json')
 allsel=[]
 for q in p['questions']:
  t=load(OUT/'terminal'/f"{q['qid']}.json");f=GME/'remote-results/terminal'/f"P{q['index']:03}.json";assert sha(f)==encoder['terminal_hashes'][f.name]
  scores=load(f);assert scores['qid']==q['qid'];ranked=sorted(scores['scores'],key=lambda r:(-r['score'],r['id']))[:30]
  raw={s:[dict(r,action='read') for r in rs] for s,rs in base.old.record_lists(q).items()}
  methods=dict(t['methods'],gme_raw_top30=pack(raw,{s:[r['id'] for r in ranked if r['library']==s] for s in raw}))
  methods={name:uniform_aliases(raw,m) for name,m in methods.items()}
  allsel.append(dict(**q,methods=methods))
 save(OUT/'all-selections.json',allsel);save(OUT/'all-selection-lock.json',dict(selections_sha256=sha(OUT/'all-selections.json')))
 status('all_selections_sealed')

def readers(limit=None):
 p=load(OUT/'protocol.json');base.verify(p);assert sha(OUT/'all-selections.json')==load(OUT/'all-selection-lock.json')['selections_sha256']
 index=[];reuse={}
 for row in load(OUT/'all-selections.json'):
  if limit and row['index']>limit:break
  # Global per-question/source-rank order is identical across methods.
  for method in METHODS:
   sel=row['methods'][method];ids={s:sel['details'][s]['read_ids'] for s in sel['details']}
   aliases=sel['reader_aliases']
   data,files=base.old.evidence(row,ids,aliases)
   identity=hashlib.sha256((json.dumps(data,sort_keys=True,ensure_ascii=False)+json.dumps({k:sha(v) for k,v in files.items()},sort_keys=True)+p['reader_prompt']).encode()).hexdigest()
   if identity in reuse:job=reuse[identity];reused=True
   else:
    job=f"R{row['index']:02d}{METHODS.index(method)}";reused=False;reuse[identity]=job
    receipt=base.invoke(job,data,files,p['reader_prompt'],p)
    valid=True;error=None
    try:
     r=receipt['response'];assert set(r)=={'answers','insufficient_evidence','evidence_ids','reason'}
     assert isinstance(r['answers'],list) and all(isinstance(x,str) for x in r['answers'])
     assert type(r['insufficient_evidence']) is bool and isinstance(r['reason'],str)
     assert isinstance(r['evidence_ids'],list) and set(r['evidence_ids'])<={d['id'] for d in data['documents']+data['images']}
     assert not r['insufficient_evidence'] or not r['answers']
    except Exception as exc:valid=False;error=repr(exc)
    save(OUT/'readers'/job/'validated.json',dict(job=job,reader_contract_valid=valid,error=error,response=receipt['response'],usage=receipt['usage'],context_identity=identity))
   index.append(dict(qid=row['qid'],index=row['index'],method=method,job=job,reused=reused,context_identity=identity,selected=sum(sel['paid_counts'].values())))
   status('reader_complete',index=row['index'],method=method,job=job,reused=reused)
 if len(index)==120:
  save(OUT/'reader-index.json',index);save(OUT/'reader-lock.json',dict(index_sha256=sha(OUT/'reader-index.json'),receipts={p.parent.name:sha(p) for p in (OUT/'readers').glob('*/validated.json')}));status('readers_sealed')

def evaluate():
 p=load(OUT/'protocol.json');idx=load(OUT/'reader-index.json');assert len(idx)==120
 lock=load(OUT/'reader-lock.json');assert sha(OUT/'reader-index.json')==lock['index_sha256']
 for name,h in lock['receipts'].items():assert sha(OUT/'readers'/name/'validated.json')==h
 wanted={q['qid'] for q in p['questions']}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:gold={q['qid']:q for l in f if (q:=json.loads(l))['qid'] in wanted}
 sys.path.insert(0,str(ROOT/'upstream/multimodalqa-v16'));import evaluate as metrics
 refs={qid:[[str(a['answer']) for a in q['answers']]] for qid,q in gold.items()};summaries={};rows=[]
 selections={r['qid']:r for r in load(OUT/'all-selections.json')}
 for method in METHODS:
  preds={}
  for item in idx:
   if item['method']!=method:continue
   receipt=load(OUT/'readers'/item['job']/'validated.json');preds[item['qid']]=receipt['response']['answers'] if receipt['reader_contract_valid'] else []
  overall,scores=metrics.evaluate_predictions(preds,refs);summaries[method]={k:float(v) for k,v in overall.items()}
  coverage=0;strict_coverage=0;recalls=[];records=[];reader_usage=Counter()
  for qid in wanted:
   sel=selections[qid]['methods'][method];covered=all(e['doc_id'] in sel['selected_doc_ids'][e['doc_part']] for e in gold[qid]['supporting_context'] if e['doc_part'] in ['text','image']);coverage+=covered
   supports=[e for e in gold[qid]['supporting_context'] if e['doc_part'] in ['text','image']]
   strict=all(e['doc_id'] in sel['strict_selected_doc_ids'][e['doc_part']] for e in supports);strict_coverage+=strict
   recalls.append(sum(e['doc_id'] in sel['selected_doc_ids'][e['doc_part']] for e in supports)/len(supports));records.append(sum(sel['paid_counts'].values()))
   item=next(i for i in idx if i['qid']==qid and i['method']==method);reader_usage.update(load(OUT/'readers'/item['job']/'validated.json')['usage'])
   rows.append(dict(qid=qid,method=method,prediction=preds[qid],scores={k:float(v) for k,v in scores[qid].items()},evidence_covered=covered,strict_id_covered=strict,selected=sum(sel['paid_counts'].values())))
  summaries[method].update(evidence_covered=coverage,strict_id_covered=strict_coverage,macro_support_recall=sum(recalls)/30,mean_selected=sum(records)/30,logical_reader_usage=dict(reader_usage))
 usage={}
 for stage,prefix in [('initial','W'),('feedback','A'),('reader','R')]:
  ct=Counter();calls=0
  for f in (OUT/'calls').glob(prefix+'*/validated.json'):ct.update(load(f)['usage']);calls+=1
  usage[stage]=dict(calls=calls,usage=dict(ct))
 for method in METHODS:
  cost=Counter(summaries[method]['logical_reader_usage'])
  if method!='gme_raw_top30':cost.update(usage['initial']['usage'])
  if method=='ease':cost.update(usage['feedback']['usage'])
  summaries[method]['logical_total_usage']=dict(cost)
 save(OUT/'results.json',rows);save(OUT/'summary.json',dict(questions=30,methods=summaries,actual_usage=usage,reader_context_reuses=sum(x['reused'] for x in idx),reader_contract_failures=sum(not load(f)['reader_contract_valid'] for f in (OUT/'readers').glob('*/validated.json'))));status('complete',summary=load(OUT/'summary.json'))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','controller','seal','readers','evaluate','all']);ap.add_argument('--limit',type=int);a=ap.parse_args();install()
 if a.action=='prepare':prepare();return
 try:
  with (OUT/'runner.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   if a.action in ['controller','all']:controller(a.limit)
   if a.action in ['seal','all']:seal()
   if a.action in ['readers','all']:readers(a.limit)
   if a.action in ['evaluate','all']:evaluate()
 except BaseException as exc:status('blocked',error=repr(exc));raise
if __name__=='__main__':main()
