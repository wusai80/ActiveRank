"""SPIQA dataset adapter around frozen EASE; one source-audited joint question, <=3 calls.

Preparation checks the source-audit admission; model inputs exclude answers and
support labels. Raw table images consume
image budget; C01 contains only the question-given paper title, not an answer table.
"""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/tmp/activerank-spiqa-deps')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_aggregate30 as base
from activeprobe.aggregate_once import pack
BASE=ROOT/'outputs/spiqa-testc-preflight-20261129'
RANK=ROOT/'outputs/spiqa-testc-native-20261129'
OUT=ROOT/'outputs/spiqa-joint1-20261129'
GATE=ROOT/'outputs/spiqa-joint-source-screen-20261129'
POOL=OUT/'pool'
load,sha,write,save=base.load,base.sha,base.write,base.save
ADAPTER='''SPIQA DATASET INTERFACE: The question concerns the single identified scientific
paper. Text records are paper paragraphs with section headings. Image records
are native figures OR table images; both belong to source image. C01 contains
only the paper title (question-given scope), not a shared answer-bearing table.
For an unmet fact that requires a table image, include image in sources, not
only table. Unread visual titles are released captions, truncated to 160 chars;
they are routing metadata, not observations of unread pixels. Text titles are
section headings; identical headings can contain complementary paragraphs.
The algorithm, decision schemas, budgets and coefficients below are unchanged.
'''
def status(stage,**extra):
 OUT.mkdir(exist_ok=True)
 obj=dict(stage=stage,updated_unix=time.time(),assigned=1,completed=len(list((OUT/'terminal').glob('*.json'))),
          valid_model_returns=len(list((OUT/'calls').glob('*/validated.json'))),max_model_calls=3,**extra)
 (OUT/'status.json').write_text(json.dumps(obj,indent=2)+'\n')
def prepare():
 assert not (OUT/'protocol.json').exists()
 for name,h in load(GATE/'eligibility-lock.json').items():assert sha(GATE/name)==h
 assert load(GATE/'admission.json')['status']=='admitted_by_reference_visible_source_audit'
 assert [q['qid'] for q in load(GATE/'eligible-questions.json')]==[load(GATE/'admission.json')['qid']]
 for file,h in load(RANK/'rankings-lock.json').items():assert sha(RANK/file)==h
 for file,h in load(BASE/'selection-lock.json').items():assert sha(BASE/file)==h
 OUT.mkdir(exist_ok=True);POOL.mkdir(exist_ok=True)
 qs=[dict(index=i,**q) for i,q in enumerate(load(GATE/'eligible-questions.json'),1)]
 papers=load(BASE/'paper-catalog.json');rank=load(RANK/'rankings.json')
 text={};images={};receipts={};common={};ranks={}
 for q in qs:
  p=papers[q['paper_id']]
  assert len(p['text'])>=2 and len(p['image'])>=2
  for r in p['text']:text[r['id']]=dict(id=r['id'],title=r['title'],text=r['text'])
  for r in p['image']:
   images[r['id']]=dict(id=r['id'],title=r['caption'][:160])
   receipts[r['id']]=dict(path=str(ROOT/r['file']),sha256=r['sha256'])
  common[q['qid']]=dict(title='Question-given paper: '+p['title'],table_name='No shared table; table images belong to the image queue.',header=[],rows=[])
  ranks[q['qid']]=dict(text=[r['id'] for r in rank[q['qid']]['text']],image_clip=[r['id'] for r in rank[q['qid']]['image']])
 for n,obj in [('rankings.json',ranks),('text-catalog.json',list(text.values())),('image-catalog.json',list(images.values())),('image-receipts.json',dict(files=receipts))]:write(POOL/n,obj)
 vectors=load(RANK/'image-embeddings.json');wanted=set(images)
 pairs=[(i,v) for i,v in zip(vectors['image_ids'],vectors['image_embeddings']) if i in wanted]
 write(POOL/'image-embeddings.json',dict(image_ids=[x[0] for x in pairs],image_embeddings=[x[1] for x in pairs]))
 write(OUT/'common-tables.json',common)
 prior=ROOT/'outputs/mmqa-validation100-run-20261127';write(OUT/'legacy-initial-config.json',load(prior/'legacy-initial-config.json'))
 old=load(prior/'protocol.json')
 proto={k:old[k] for k in ['model','effort','config','needs_prompt','parameter_prompt','aggregation_prompt','total_paid_budget','metadata_horizon','initial_depths','checkpoint_paid','methods']}
 for k in ['needs_prompt','parameter_prompt','aggregation_prompt']:proto[k]=ADAPTER+'\n'+proto[k]
 proto.update(questions=qs,max_model_calls=3,max_attempts=3,max_no_output_transport_retries=0,request_start_spacing_seconds=15,
  dataset='SPIQA test-C',revision='1774b71511f029b82089a069d75328f25fbf0705',training=False,parameter_tuning=False,
  scope='1 question admitted by complementary-source audit before inference; diagnostic, not a generalization estimate.',
  label_isolation='Inference reads only question/title/raw evidence/rankings; evaluate after the terminal sealed.',
  source_adaptation='text paragraphs; image figures+tables; paper-title-only C01; caption metadata max160chars.',
  authorization='User requested testing only questions needing multiple sources on20261129. One admitted joint-source question, <=3 same-model controller calls; no final reader.')
 files=[Path(__file__),Path(base.__file__),Path(base.old.__file__),Path(base.old.native.__file__),
        OUT/'common-tables.json',OUT/'legacy-initial-config.json',BASE/'sample-lock.json',RANK/'rankings-lock.json']
 files += [GATE/'eligible-questions.json',GATE/'eligibility-lock.json']
 files+=list(POOL.glob('*.json'))+list((ROOT/'activeprobe').glob('*.py'))
 proto['input_hashes']={str(p):sha(p) for p in files}
 write(OUT/'protocol.json',proto);status('prepared')
def install():
 base.OUT=OUT;base.POOL=POOL;base.status=status;base.install()
def controls(q):
 if (OUT/'initial-failures'/f"{q['qid']}.json").exists():
  timeline={s:[dict(r,action='read') for r in rows] for s,rows in base.old.record_lists(q).items()}
  counts={s:min(15,len(rows)) for s,rows in timeline.items()}
 else:
  timeline=load(OUT/'timelines'/f"{q['qid']}.json");counts=load(OUT/'initial-plans'/f"{q['qid']}.json")['paid_counts']
 eligible={s:[r['id'] for r in rows if r['action']=='read'] for s,rows in timeline.items()}
 selected={s:ids[:15] for s,ids in eligible.items()}
 eq=pack(timeline,selected)
 while sum(map(len,selected.values()))<30:
  available=[s for s in eligible if len(selected[s])<len(eligible[s])]
  if not available:break
  s=min(available,key=lambda s:(len(selected[s]),s));selected[s].append(eligible[s][len(selected[s])])
 save(OUT/'controls'/f"{q['qid']}.json",dict(equal_fixed_prefix=eq,capacity_aware_equal=pack(timeline,selected),
  llm_initial_fixed_prefix=pack(timeline,{s:ids[:counts[s]] for s,ids in eligible.items()})))
def run(limit):
 proto=load(OUT/'protocol.json');base.verify(proto)
 try:
  for q in proto['questions'][:limit]:
   base.run_question(q,proto);controls(q);status('question_complete',active_index=q['index'])
  done=len(list((OUT/'terminal').glob('*.json')))
  if done==1:
   write(OUT/'selection-lock.json',{str(p.relative_to(OUT)):sha(p) for d in ['terminal','controls'] for p in (OUT/d).glob('*.json')})
   status('selections_sealed_awaiting_evaluation')
  else:status('bounded_pilot_progress',limit=limit)
 except BaseException as e:status('blocked',error=repr(e));raise
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('action',choices=['prepare','run']);a.add_argument('--limit',type=int,default=1);args=a.parse_args();install()
 if args.action=='prepare':prepare()
 else:run(args.limit)
