"""Compare frozen retrievers without conflating gold citations with source necessity."""
from pathlib import Path
import json,hashlib,math,statistics
from evaluate_mmdocrag_preflight import score,aggregate
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/mmdocrag-preflight-20261129';O=ROOT/'outputs/mmdocrag-final-check-20261129'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):(O/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 assert read(O/'model-verification.json')['all_verified']
 audit=read(O/'audit100.json');assert sha(O/'audit100.json')==read(O/'audit100-lock.json')['sha256']
 qs=read(P/'sample100.json');cat=read(P/'catalog.json');old=read(P/'rankings.json');images=read(O/'image-rankings.json');gold=read(P/'evaluation-gold.json');configuration=read(O/'configuration.json');completion=read(O/'completion.json')
 assert completion['stage']=='complete' and completion['questions']==100 and completion['images']==6503
 assert completion['rankings_sha256']==sha(O/'image-rankings.json')
 assert configuration['input_sha256']==sha(O/'image-inputs.json')
 assert configuration['questions_sha256']==sha(P/'inference-questions.json')
 assert configuration['script_sha256']==sha(ROOT/'scripts/mmdocrag_colpali_remote.py')
 assert set(images)==set(old)=={str(q['q_id']) for q in qs}
 rankings={q:{'text':old[q]['text'],'image':images[q]} for q in old}
 for q in qs:
  qid=str(q['q_id']);v=images[qid];expected={r['id'] for r in cat[q['doc_name']]['image']}
  assert len(v)==len(expected) and {r['id'] for r in v}==expected
  assert all(math.isfinite(r['score']) for r in v)
  assert v==sorted(v,key=lambda r:(-r['score'],r['id']))
 maps=read(P/'quote-mapping.json');invalid={str(q['q_id']) for q in qs if any(maps[str(q['q_id'])][k]['errors'] for k in q['gold_quotes'])}
 classes={r['qid']:r['classification'] for r in audit['records']};results={};summary={};oldrecords={r['qid']:r for r in read(P/'coverage100.json')};checks=0
 for method,rs in [('BM25+CLIP',old),('BM25+ColPali',rankings)]:
  rows=[]
  for q in qs:
   qid=str(q['q_id']);r=score(qid,gold[qid],rs[qid],qid in invalid);r.update(question=q['question'],doc_name=q['doc_name'],audit_class=classes[qid]);rows.append(r)
   for b,v in r['budgets'].items():
    selected={s:{x['id'] for x in rs[qid][s][:v['equal_allocation'][s]]} for s in ['text','image']}
    explicit=all(set(g)&selected[s] for s in ['text','image'] for g in gold[qid][s]);assert explicit==v['capacity_aware_equal'];assert sum(v['equal_allocation'].values())<=int(b)
    brute=any(all(all(set(g)&{x['id'] for x in rs[qid][s][:k]} for g in gold[qid][s]) for s,k in [('text',t),('image',int(b)-t)]) for t in range(int(b)+1));assert brute==v['oracle_prefix_allocation'];checks+=1
   if method=='BM25+CLIP':assert r['budgets']==oldrecords[qid]['budgets'] and r['source_depths']==oldrecords[qid]['source_depths']
  results[method]=rows
  depths=[r['source_depths']['image'] for r in rows if r['source_depths']['image'] is not None]
  summary[method]={'all100_gold_citation_proxy':aggregate(rows),'by_audit_class':{c:aggregate([r for r in rows if r['audit_class']==c]) for c in sorted(set(classes.values()))},'image_gold_max_depth_median':statistics.median(depths),'image_source_all_gold_topB':{str(b):sum(x<=b for x in depths) for b in [10,20,30]},'provisional_complementary_sufficient_sets':[score(q,g,rs[q]) for q,g in audit['provisional_sufficient_groups'].items()]}
 paired={}
 for b in ['10','20','30']:
  a={r['qid']:r['budgets'][b] for r in results['BM25+CLIP']};z={r['qid']:r['budgets'][b] for r in results['BM25+ColPali']}
  paired[b]={k:{'both':sum(a[q][k] and z[q][k] for q in a),'colpali_only':sum(not a[q][k] and z[q][k] for q in a),'clip_only':sum(a[q][k] and not z[q][k] for q in a),'neither':sum(not a[q][k] and not z[q][k] for q in a)} for k in ['capacity_aware_equal','oracle_prefix_allocation']}
 out={'audit_summary':audit['summary'],'single_source_breakdown':audit['single_source_breakdown'],'retrievers':summary,'paired':paired,'budgets':[10,20,30],'external_generative_llm_calls':0,'training':False,'ease_controller_executed':False,'answer_accuracy_measured':False,'audit_is_independent_or_exhaustive':False,'limitations':audit['limits']+['Gold-citation proxy counts redundant/incorrect citations and is not jointly necessary evidence coverage.','Oracle prefix allocation uses evaluation labels; it is not EASE and is not an upper bound for arbitrary jumps.','Question-given document pools,49 documents,75financial questions; not a corpus-wide or balanced-domain evaluation.','ColPali v1.2 native-crop retrieval is a document-focused robustness check, not an assertion of current SOTA.','25 unavailable parent visual layouts excluded identically; none are sampled gold.']}
 save('coverage-by-retriever.json',results);save('summary.json',out);save('validation.json',{'budget_decisions_checked_by_explicit_sets_and_bruteforce_oracle':checks,'old_CLIP_results_reproduced':True,'identical_sample_and_image_ID_pools':True,'text_rankings_reused_unchanged':True,'audit_hash_valid':True,'remote_input_script_and_output_hashes_valid':True,'all_reused_model_assets_verified_against_pinned_revisions':True})
 lines=['MMDocRAG final offline check: frozen100','','Source-necessity screening: '+str(audit['summary']),'Single-source positive witnesses: '+str(audit['single_source_breakdown']),'Not independent/blind/exhaustive QA. Unresolved cases are not counted as genuine joint necessity.','','Published-gold citation coverage proxy (n=100):','Retriever | B | equal with capacity transfer | oracle prefix | headroom']
 for name,v in summary.items():
  for b,r in v['all100_gold_citation_proxy']['budgets'].items():lines.append(f"{name} | {b} | {r['capacity_aware_equal']} | {r['oracle_prefix_allocation']} | {r['allocation_headroom']}")
 lines+=['','Provisional complementary cases (audited sufficient groups):','Retriever | qid | text depth | image depth | minimum prefix budget | B10/20/30 equal | B10/20/30 oracle']
 for name,v in summary.items():
  for r in v['provisional_complementary_sufficient_sets']:lines.append(f"{name} | {r['qid']} | {r['source_depths']['text']} | {r['source_depths']['image']} | {r['minimum_prefix_budget']} | {[r['budgets'][str(b)]['capacity_aware_equal'] for b in [10,20,30]]} | {[r['budgets'][str(b)]['oracle_prefix_allocation'] for b in [10,20,30]]}")
 lines+=['','Interpretation: the100-question citation proxy cannot demonstrate EASE generalization. Only2cases passed the provisional complementary screen;30remain unresolved. Do not start a large paid controller run on this cohort without a sufficient, independently verified complementary test set.','','No paid/external generative LLM calls, no training, no EASE run, no answer-accuracy claim.','Validation: '+str(checks)+'budget decisions checked independently; same questions/pools/text queues.','','Limitations:']+out['limitations']
 if all(r['budgets']['10']['capacity_aware_equal'] for r in summary['BM25+ColPali']['provisional_complementary_sufficient_sets']):
  lines+=['','With ColPali both provisional complementary cases are covered by equal5+5 atB10, hence also atB20/B30. The previously observed complementary-case allocation gap does not survive this retriever check.']
 (O/'report.txt').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines[:20]))
if __name__=='__main__':main()
