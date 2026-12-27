"""Score locked queues against labels; this is coverage, not QA or EASE execution."""
from pathlib import Path
import json,hashlib,collections,statistics
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'outputs/mmdocrag-preflight-20261129'
def read(n):return json.loads((O/n).read_text())
def save(n,x):(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def norm(x):return ' '.join(x.split())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def allocation(b,cap,refill=True):
 k={s:min(b//2,cap[s]) for s in ['text','image']}
 if refill:
  while sum(k.values())<b:
   avail=[s for s in k if k[s]<cap[s]]
   if not avail:break
   k[min(avail,key=lambda s:(k[s],s))]+=1
 return k

def score(qid,groups,ranks,strict_invalid=False):
 lookup={s:{r['id']:i+1 for i,r in enumerate(ranks[s])} for s in ['text','image']};depth={};detail={}
 for s in lookup:
  detail[s]=[{'ids':g,'ranks':[lookup[s].get(x) for x in g],'minimum_rank':min((lookup[s][x] for x in g if x in lookup[s]),default=None)} for g in groups[s]]
  depth[s]=None if any(x['minimum_rank'] is None for x in detail[s]) else max((x['minimum_rank'] for x in detail[s]),default=0)
 finite=all(v is not None for v in depth.values());minimum=sum(depth.values()) if finite else None;cap={s:len(ranks[s]) for s in ranks};bs={}
 for b in [10,20,30]:
  eq=allocation(b,cap);plain=allocation(b,cap,False)
  ec=finite and all(eq[s]>=depth[s] for s in depth);pc=finite and all(plain[s]>=depth[s] for s in depth);oc=finite and minimum<=b
  independent=finite and all(depth[s]<=b for s in depth)
  bs[str(b)]={'capacity_aware_equal':ec,'plain_equal':pc,'equal_allocation':eq,'oracle_prefix_allocation':oc,'allocation_headroom':oc and not ec,'both_sources_within_top_B':independent,'strict_metadata_equal':ec and not strict_invalid,'strict_metadata_oracle':oc and not strict_invalid,'category':'unmapped' if not finite else 'equal_covered' if ec else 'allocation_sensitive' if oc else 'beyond_budget'}
 return {'qid':qid,'source_depths':depth,'minimum_prefix_budget':minimum,'group_ranks':detail,'budgets':bs}

def aggregate(rows):
 return {'n':len(rows),'budgets':{str(b):{k:sum(q['budgets'][str(b)][k] for q in rows) for k in ['capacity_aware_equal','plain_equal','oracle_prefix_allocation','allocation_headroom','both_sources_within_top_B','strict_metadata_equal','strict_metadata_oracle']} for b in [10,20,30]}}

def main():
 for n,h in read('rankings-lock.json').items():assert sha(O/n)==h
 assert sha(O/'audit20.json')==read('audit20-lock.json')['sha256']
 qs=read('sample100.json');cat=read('catalog.json');ranks=read('rankings.json');maps=read('quote-mapping.json');audit=read('audit20.json');out=[];gold={};warnings=[]
 for q in qs:
  qid=str(q['q_id']);c=cat[q['doc_name']];g={'text':[],'image':[]};bad=False
  for local in q['gold_quotes']:
   m=maps[qid][local];s=m['source'];rec=next(r for r in q['text_quotes']+q['img_quotes'] if r['quote_id']==local)
   if m['errors']:bad=True;warnings.append({'qid':qid,'quote_id':local,'errors':m['errors'],'resolution':'Exact content equivalence; strict metadata sensitivity also reported'})
   ids=[r['id'] for r in c['text'] if norm(r['text'])==norm(rec['text'])] if s=='text' else ([m['id']] if m['id'] else [])
   g[s].append(ids)
  gold[qid]=g
  x=score(qid,g,ranks[qid],bad);x.update(question=q['question'],doc_name=q['doc_name']);out.append(x)
 prov=[dict(score(qid,g,ranks[qid]),question=next(q['question'] for q in qs if str(q['q_id'])==qid)) for qid,g in audit['provisional_sufficient_groups'].items()]
 caps={s:[len(cat[q['doc_name']][s]) for q in qs] for s in ['text','image']}
 summary={'questions':100,'eligible_development_questions':read('sample-lock.json')['eligible_count'],'documents':49,'audit20':audit['summary'],
   'sample_domains':read('sample-statistics.json')['domains'],
   'candidate_sizes_question_weighted':{s:{'min':min(v),'median':statistics.median(v),'max':max(v)} for s,v in caps.items()},
   'annotation_coverage_proxy':aggregate(out),'provisional_complementary_cases':aggregate(prov),
   'source_only_top30_annotation_coverage':{s:sum(x['source_depths'][s] is not None and x['source_depths'][s]<=30 for x in out) for s in ['text','image']},
   'unmapped_gold_groups':sum(not g for x in gold.values() for gs in x.values() for g in gs),
   'gold_metadata_warnings':warnings,'unavailable_parent_visual_layouts':len(read('excluded-layouts.json')),
   'external_llm_calls':0,'ease_controller_executed':False,'qa_accuracy_measured':False,
   'caveats':['Only20/100 have qualitative source-necessity screening. Two complementary cases are provisional, not exhaustively validated over every image.','All100 aggregate results collect published gold citations, some redundant or illustrative; they do not prove both sources necessary.','Oracle varies prefix quotas only, using evaluation labels; it is not EASE and is not an upper bound for arbitrary jump selection.','CLIP ViT-B/32 is an existing generic image retriever, not a strong document-specialized retrieval baseline. Poor image recall may dominate allocation outcomes.','Question-given document retrieval; no cross-document search or added distractors.','25 parent visual-type layouts stored in the text-image archive are unavailable in the MMDocRAG image release and excluded with IDs; no sampled gold image is missing.']}
 save('evaluation-gold.json',gold);save('coverage100.json',out);save('provisional-case-depths.json',prov);save('summary.json',summary)
 lines=['MMDocRAG offline preflight — frozen development100','',
  'No external LLM calls; no EASE controller, final-reader or answer-accuracy experiment.',
  'Selection:100 fixed-hash questions from1208 development questions with both text/image gold labels.49 documents.',
  'Sample domains:75 financial reports,9 news,8 academic papers,8 research reports/introduction. This is not a balanced domain sample.',
  'Source audit: first20 only:13 single-source witnesses,5 unresolved/support issues,2 provisional complementary cases. Not independent/blind validation.',
  'Full-document candidate content:61125 nonempty text/equation layouts and6503 native table/image crops.25 unavailable parent visual layouts excluded and recorded; none are sampled gold images.',
  'Median candidate counts per sampled question:1108 text records and101 native images.',
  'Retrieval: unchanged BM25 on raw text, official CLIP ViT-B/32 on native image pixels; original queries. No VLM descriptions in retrieval or text queue.',
  '', 'Published-gold citation coverage (proxy, n=100):','B | capacity-aware equal | oracle prefix | allocation headroom']
 for b,v in summary['annotation_coverage_proxy']['budgets'].items():lines.append(f"{b} | {v['capacity_aware_equal']} | {v['oracle_prefix_allocation']} | {v['allocation_headroom']}")
 lines+=['','Provisional complementary cases (audited sufficient groups, not exhaustive gold):','qid | text depth | image depth | minimum prefix budget']
 for x in prov:lines.append(f"{x['qid']} | {x['source_depths']['text']} | {x['source_depths']['image']} | {x['minimum_prefix_budget']}")
 lines+=['','1313: Prolia/Neulasta regional sales figures from native tables plus causal explanations in prose.',
  '1459: customer-related asset values from a native table plus annual aggregate amortization expense in prose. Do not attribute all expense to customer-related assets.',
  '',f"Source-only annotated support within top30: {summary['source_only_top30_annotation_coverage']}",
  f"Unmapped gold groups:{summary['unmapped_gold_groups']}. Two page metadata discrepancies resolved by exact text equivalence; strict sensitivity is in summary.json.",
  '', 'Interpretation: use these results to separate source-necessity, retrieval and allocation bottlenecks. Neither gold overlap nor oracle headroom is an observed EASE improvement. Validate a larger complementary cohort and a document-appropriate frozen retriever before paid controller experiments.']
 (O/'report.txt').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2))
 # Independent selected-ID coverage check and budget conservation.
 for q in out:
  for b,v in q['budgets'].items():
   selected={s:{x['id'] for x in ranks[q['qid']][s][:v['equal_allocation'][s]]} for s in ['text','image']}
   explicit=all(set(g)&selected[s] for s in ['text','image'] for g in gold[q['qid']][s])
   assert explicit==v['capacity_aware_equal'];assert sum(v['equal_allocation'].values())<=int(b)
   oracle_brute=any(all(all(set(g)&{x['id'] for x in ranks[q['qid']][s][:k]} for g in gold[q['qid']][s]) for s,k in [('text',t),('image',int(b)-t)]) for t in range(int(b)+1))
   assert oracle_brute==v['oracle_prefix_allocation']
 save('validation.json',{'all100_equal_and_oracle_results_checked_by_explicit_ID_selection':True,'budget_decisions':300,'ranking_and_audit_hashes_valid':True})
if __name__=='__main__':main()
