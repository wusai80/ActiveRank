"""SPIQA-C preparation and lexical feasibility controls; no LLM inference.

Candidate construction/ranking use only raw paper content and questions.
Annotation matching and scoring happen after the candidate/selection lock.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,re,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.append('/tmp/activerank-spiqa-deps')
from herb_fusion_v14 import BM25
DATA=ROOT/'data/spiqa-testc-1774b715'
OUT=ROOT/'outputs/spiqa-testc-preflight-20261129'
REV='1774b71511f029b82089a069d75328f25fbf0705'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return ' '.join(s.split())
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def rank(rows,q):
 scores=BM25([dict(id=r['id'],text=r.get('text',r.get('caption',''))) for r in rows]).scores(q)
 return [dict(id=r['id'],score=scores.get(r['id'],0)) for r in sorted(rows,key=lambda r:(-scores.get(r['id'],0),r['id']))]
def balanced(queues,budget,refill):
 chosen={s:[r['id'] for r in queues[s][:budget//2]] for s in queues}
 if refill:
  while sum(map(len,chosen.values()))<budget:
   available=[s for s in queues if len(chosen[s])<len(queues[s])]
   if not available:break
   s=min(available,key=lambda s:(len(chosen[s]),s))
   chosen[s].append(queues[s][len(chosen[s])]['id'])
 return sum(chosen.values(),[])
def main():
 OUT.mkdir(exist_ok=True)
 assert not (OUT/'selection-lock.json').exists(), 'Preparation already sealed'
 raw=json.loads((DATA/'SPIQA_testC.json').read_text())
 zpath=DATA/'SPIQA_testC_Images.zip'
 assert sha(zpath)=='e7978cf15d3bba367381ac2cceddbbe05f2e20c37aaecb2b33fb896537ee2ca4'
 with zipfile.ZipFile(zpath) as z:
  for n in z.namelist():assert not Path(n).is_absolute() and '..' not in Path(n).parts
  z.extractall(DATA)
 papers={};questions=[];inventory=Counter();bad=[]
 from PIL import Image
 for pid,v in sorted(raw.items()):
  texts=[]
  if v.get('abstract'):texts.append(dict(id=pid+':abstract',text=v['abstract'],title='Abstract'))
  for si,section in enumerate(v['full_text']):
   for pi,text in enumerate(section['paragraphs']):
    if text.strip():texts.append(dict(id=f'{pid}:s{si}:p{pi}',text=text,title=section['section_name'] or 'Untitled section'))
  images=[]
  for x in v['figures_and_tables']:
   ip=DATA/'SPIQA_testC_Images'/pid/x['file']
   try:
    with Image.open(ip) as im:im.verify()
   except Exception as ex:bad.append(dict(paper=pid,file=x['file'],error=str(ex)));continue
   images.append(dict(id=f"{pid}:{x['file']}",file=str(ip.relative_to(ROOT)),caption=x['caption'],
                      type=v['figure_types'].get(pid+'/'+x['file'],'unknown'),sha256=sha(ip)))
  papers[pid]=dict(title=v['paper_title'],text=texts,image=images)
  inventory['text_records']+=len(texts);inventory['image_records']+=len(images)
  for i,(key,q) in enumerate(zip(v['question_key'],v['question'])):
   questions.append(dict(qid=f'{pid}:{key}',paper_id=pid,question=q,source_index=i))
 assert len(questions)==493 and len({q['qid'] for q in questions})==493
 # One known schema-inspection paper is explicitly development-only.
 validation=sorted([q for q in questions if q['paper_id']!='1912.01214'],key=lambda q:hashlib.sha256(('SPIQA-EASE-20261129:'+q['qid']).encode()).hexdigest())[:100]
 save('protocol.json',dict(dataset='google/spiqa',revision=REV,split='test-C',questions=493,
  candidate_scope='All released paragraphs and visual records of the question-given paper. No cross-paper distractors added.',
  sources=['text','image'],tables='Native table images are included in the image queue; no free common table.',
  intended_primary_retrievers='Existing BM25 on text and native-image CLIP ViT-B/32; no retriever training.',
  preflight_only='BM25 text + BM25 figure/table captions. Caption scores are not native multimodal baseline results.',
  budgets=[10,20,30],horizon_per_source=36,
  validation_selection='100 fixed-hash questions, excluding only schema-inspected paper 1912.01214; no support/rank/outcome filtering.',
  pilot_qids=[q['qid'] for q in validation[:5]],llm_calls=0,
  reference_metric='Joint coverage of released textual evidence paragraphs and referred visual records; unmatched annotations remain failures.',
  note='SPIQA adaptation, not official answer-quality evaluation or proof that both modalities are causally necessary.'))
 save('inference-questions.json',[{k:q[k] for k in ['qid','paper_id','question']} for q in questions])
 save('validation100.json',[{k:q[k] for k in ['qid','paper_id','question']} for q in validation])
 save('sample-lock.json',dict(qids=[q['qid'] for q in validation],metadata_sha256=sha(DATA/'SPIQA_testC.json'),seed='SPIQA-EASE-20261129'))
 save('paper-catalog.json',papers)
 rankings={};selections={}
 for q in questions:
  p=papers[q['paper_id']];queues={s:rank(p[s],q['question'])[:36] for s in ['text','image']}
  rankings[q['qid']]=queues
  selections[q['qid']]={str(b):{m:balanced(queues,b,m=='capacity_aware_equal') for m in ['equal_prefix','capacity_aware_equal']} for b in [10,20,30]}
 save('lexical-rankings.json',rankings);save('lexical-selections.json',selections)
 save('selection-lock.json',{n:sha(OUT/n) for n in ['protocol.json','inference-questions.json','validation100.json','sample-lock.json','paper-catalog.json','lexical-rankings.json','lexical-selections.json']})
 # Evaluation begins only after the above selections are locked.
 gold={};audit=Counter();examples=[]
 for q in questions:
  pid=q['paper_id'];i=q['source_index'];v=raw[pid];p=papers[pid];groups=[];unmatched=[]
  for ev in v['answer'][i]['evidence']:
   if ev.startswith('FLOAT SELECTED:'):
    key=norm(ev.removeprefix('FLOAT SELECTED:'))
    ids=[r['id'] for r in p['image'] if norm(r['caption'])==key];source='image'
   else:
    ids=[r['id'] for r in p['text'] if norm(r['text'])==norm(ev)];source='text'
   if not ids:
    # Do not fuzzy-match or infer supports from model answers.
    unmatched.append(dict(source=source,evidence=ev));ids=[f"UNMAPPED:{q['qid']}:{len(unmatched)}"]
   groups.append(dict(source=source,ids=ids))
  for name in v['referred_figures_tables'][i]:
   rid=f'{pid}:{name}'
   if not any(r['id']==rid for r in p['image']):unmatched.append(dict(source='image',file=name))
   if not any(rid in g['ids'] for g in groups):groups.append(dict(source='image',ids=[rid]))
  # Equivalent support groups need not be counted twice.
  groups=list({(g['source'],tuple(g['ids'])):g for g in groups}.values())
  gold[q['qid']]=dict(groups=groups,unmatched=unmatched)
  audit['questions_with_unmapped_annotations']+=bool(unmatched)
  audit['questions_with_text_and_image_annotations']+=set(g['source'] for g in groups)=={'text','image'}
  audit['questions_with_multiple_visual_supports']+=sum(g['source']=='image' for g in groups)>1
  audit['questions_with_empty_support']+=not groups
  audit['questions_whose_entire_paper_fits_B30']+=sum(len(p[s]) for s in ['text','image'])<=30
  if unmatched and len(examples)<5:examples.append(dict(qid=q['qid'],unmatched=unmatched))
 save('evaluation-gold.json',gold)
 def score(ids,groups):
  seen=set(ids);hits=[bool(seen.intersection(g['ids'])) for g in groups]
  return dict(covered=bool(hits) and all(hits),recall=sum(hits)/len(hits) if hits else 0,selected=len(ids))
 results=[]
 for scope,qs in [('all493',questions),('validation100',validation)]:
  for b in [10,20,30]:
   for method in ['equal_prefix','capacity_aware_equal']:
    scored=[score(selections[q['qid']][str(b)][method],gold[q['qid']]['groups']) for q in qs]
    results.append(dict(scope=scope,budget=b,method=method,questions=len(qs),covered=sum(x['covered'] for x in scored),
                        coverage_percent=100*sum(x['covered'] for x in scored)/len(qs),macro_recall_percent=100*sum(x['recall'] for x in scored)/len(qs),mean_selected=sum(x['selected'] for x in scored)/len(qs)))
 horizon={}
 for scope,qs in [('all493',questions),('validation100',validation)]:
  horizon[scope]=sum(score([r['id'] for rows in rankings[q['qid']].values() for r in rows],gold[q['qid']]['groups'])['covered'] for q in qs)
 summary=dict(dataset_revision=REV,papers=len(papers),questions=len(questions),validation_questions=len(validation),inventory=dict(inventory),
              asset_failures=bad,annotation_audit=dict(audit),unmatched_examples=examples,caption_only_preflight=results,
              lexical_H36_joint_availability=horizon,llm_calls=0,ease_runs=0,native_image_ranking_completed=False,
              next='Complete native CLIP rankings and adaptation preflight before fresh EASE controller calls; do not interpret caption-only diagnostics as EASE performance.')
 save('summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='unmatched_examples'},indent=2))
if __name__=='__main__':main()
