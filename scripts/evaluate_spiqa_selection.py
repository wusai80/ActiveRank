"""Offline SPIQA evidence coverage; schema adaptation distinct from algorithm tuning."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_spiqa_testc import balanced,norm
BASE=ROOT/'outputs/spiqa-testc-preflight-20261129'
NATIVE=ROOT/'outputs/spiqa-testc-native-20261129'
OUT=ROOT/'outputs/spiqa-testc-baselines-20261129'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def match_gold():
 raw=load(ROOT/'data/spiqa-testc-1774b715/SPIQA_testC.json');papers=load(BASE/'paper-catalog.json')
 gold={};headings=[];unmapped=[]
 for pid,v in raw.items():
  p=papers[pid]
  for i,key in enumerate(v['question_key']):
   qid=f'{pid}:{key}';groups=[]
   for ev in v['answer'][i]['evidence']:
    if ev.startswith('FLOAT SELECTED:'):
     ids=[r['id'] for r in p['image'] if norm(r['caption'])==norm(ev.removeprefix('FLOAT SELECTED:'))];source='image';kind='caption'
    else:
     ids=[r['id'] for r in p['text'] if norm(r['text'])==norm(ev)];source='text';kind='paragraph'
     if not ids:
      ids=[r['id'] for r in p['text'] if norm(r['title'])==norm(ev)]
      if ids:kind='section_heading';headings.append(dict(qid=qid,heading=ev,matched_records=ids))
    if not ids:
     ids=[f'UNMAPPED:{qid}:{len(groups)}'];unmapped.append(dict(qid=qid,evidence=ev))
    groups.append(dict(source=source,ids=ids,kind=kind))
   for fn in v['referred_figures_tables'][i]:
    rid=pid+':'+fn
    if not any(rid in g['ids'] for g in groups):groups.append(dict(source='image',ids=[rid],kind='reference_visual'))
   groups=list({(g['source'],tuple(g['ids'])):g for g in groups}.values())
   gold[qid]=groups
 return gold,headings,unmapped

def score(ids,groups):
 seen=set(ids);hits=[bool(seen.intersection(g['ids'])) for g in groups]
 return dict(covered=bool(hits) and all(hits),recall=sum(hits)/len(hits) if hits else 0,selected=len(seen))
def summarize(rows,scope,method,budget):
 return dict(scope=scope,method=method,budget=budget,questions=len(rows),covered=sum(r['covered'] for r in rows),
             coverage_percent=100*sum(r['covered'] for r in rows)/len(rows),macro_recall_percent=100*sum(r['recall'] for r in rows)/len(rows),mean_selected=sum(r['selected'] for r in rows)/len(rows))
def main():
 OUT.mkdir(exist_ok=False)
 for n,h in load(NATIVE/'rankings-lock.json').items():assert sha(NATIVE/n)==h
 qs=load(BASE/'inference-questions.json');sample=load(BASE/'validation100.json');ranks=load(NATIVE/'rankings.json')
 selected={q['qid']:{str(b):{m:balanced(ranks[q['qid']],b,m=='capacity_aware_equal') for m in ['equal_prefix','capacity_aware_equal']} for b in [10,20,30]} for q in qs}
 write(OUT/'selections.json',selected)
 write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),native_rankings_sha256=sha(NATIVE/'rankings.json'),sample_sha256=sha(BASE/'sample-lock.json')))
 gold,headings,unmapped=match_gold();write(OUT/'evaluation-gold.json',gold)
 write(OUT/'annotation-adapter.json',dict(rule='Whitespace-normalized exact paragraphs, captions and visual filenames. An exact section-heading annotation is covered by any selected paragraph carrying that exact heading. No fuzzy matches, inferred supports, or use of answers.',
  heading_matches=headings,unmapped=unmapped,change='Preflight-v1 could not map section headings. V2 adds this source-format rule, before EASE outputs are scored. All original preflight files retained.',old_gold_sha256=sha(BASE/'evaluation-gold.json'),new_gold_sha256=sha(OUT/'evaluation-gold.json')))
 result=[];perq=[]
 for scope,cohort in [('all493',qs),('validation100',sample)]:
  for b in [10,20,30]:
   for method in ['equal_prefix','capacity_aware_equal']:
    rows=[]
    for q in cohort:
     r=score(selected[q['qid']][str(b)][method],gold[q['qid']]);rows.append(r)
     perq.append(dict(qid=q['qid'],scope=scope,budget=b,method=method,**r))
    result.append(summarize(rows,scope,method,b))
 availability={scope:sum(score([r['id'] for rows in ranks[q['qid']].values() for r in rows],gold[q['qid']])['covered'] for q in cohort) for scope,cohort in [('all493',qs),('validation100',sample)]}
 write(OUT/'results.json',perq)
 report=dict(questions=493,validation_questions=100,native_image_ranking=True,retrievers='BM25 text + official CLIP ViT-B/32 native pixels',
             results=result,joint_H36_availability=availability,unmatched_annotations=len(unmapped),heading_annotations=len(headings),
             heading_questions=len(set(r['qid'] for r in headings)),llm_calls=0,ease_results_pending=True,
             scope='Paper-conditioned evidence selection, not end-to-end QA. Capacity-aware equal transfers otherwise unused record slots to the non-exhausted queue.')
 write(OUT/'summary.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
