#!/usr/bin/env python3
"""Recover source identity from verified generator block order, never from grades."""
import ast,json,sys,shutil
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.federated_fusion_v13_prepare import OUT,RAW,sha,write
from activeprobe.federated_fusion_v13 import identity,merge,metrics,macro_bounds
DEST=OUT/'source-aware'
METHODS=['round_robin','rank_reciprocal','score_minmax','score_zscore']

def recover(blocks,order,expected):
    result={};audit=[]
    if len(blocks)!=len(order):raise ValueError('wrong source block count')
    for source,block in zip(order,blocks):
        actual=[(r[0],r[2]) for r in block]
        if Counter(actual)!=Counter(expected[source]):raise ValueError('source block does not match retrieved candidates')
        for qid,_,raw,grade in block:
            key=(qid,identity(source,raw))
            if key in result:raise ValueError('duplicate source-scoped label')
            g=int(grade)
            if g not in (0,1,2,3):raise ValueError('invalid label')
            result[key]=g
        audit.append({'source':source,'rows':len(block),'exact_multiset_match':True})
    return result,audit

def main():
    for lock in ['sample-lock.json','implementation-lock.json']:
        for n,h in json.loads((OUT/lock).read_text()).items():assert sha(ROOT/n)==h
    DEST.mkdir(exist_ok=False)
    files=['scripts/federated_fusion_v13_labels.py','docs/federated-fusion-v13-label-recovery.md','tests/test_federated_fusion_v13_labels.py']
    write(DEST/'rule-lock.json',{n:sha(ROOT/n) for n in files})
    generator=RAW/'dataset_creation/3_relevance_labeling/LABEL2RM.py'
    node=next(n for n in ast.walk(ast.parse(generator.read_text())) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='sub_collections' for t in n.targets))
    order=ast.literal_eval(node.value)
    tree=json.loads((RAW/'tree.json').read_text());entry=next(x for x in tree['tree'] if x['path']=='dataset_creation/3_relevance_labeling/LABEL2RM.py')
    import hashlib
    b=generator.read_bytes();assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==entry['sha']
    expected={}
    for source in order:
        run=next((RAW/'dataset/search_results'/source).glob('*.txt'));rows=[]
        with run.open() as f:
            for line in f:
                qid,_,docid,rank,score,_=line.split()
                if int(rank)<10:rows.append((qid,docid))
        assert len(rows)==7900;expected[source]=rows
    rows=[s.split() for s in (RAW/'dataset/qrels/BEIR-QRELS-RM.txt').read_text().splitlines()]
    assert len(rows)==126400
    labels,audit=recover([rows[i:i+7900] for i in range(0,len(rows),7900)],order,expected)
    packets=json.loads((OUT/'packets.json').read_text());original=json.loads((OUT/'baseline-results.json').read_text())
    results=[];per_query={}
    for p in packets:
        qid=p['query_id'];lab={c['id']:labels[qid,c['id']] for c in p['candidates']};assert len(lab)==160;per_query[qid]=lab
        for method in METHODS:
            order=merge(qid,p['candidates'],method)
            old=next(r for r in original if r['query_id']==qid and r['method']==method);assert order==old['ranking']
            results.append({'query_id':qid,'method':method,'ranking':order,'status':'scored',
                            'metrics':{str(k):metrics(order,lab,k) for k in [5,10]}})
    write(DEST/'labels.json',per_query);write(DEST/'baseline-results.json',results)
    summary={'queries':80,'candidate_occurrences':12800,'labels_recovered':12800,'all_rankings_unchanged':True,
       'no_positive_cases':sum(all(v==0 for v in lab.values()) for lab in per_query.values()),
       'ndcg':{m:{str(k):macro_bounds([r['metrics'][str(k)]['ndcg'] for r in results if r['method']==m],80) for k in [5,10]} for m in METHODS},
       'llm_calls':0,'answer_generation_calls':0,'claim':'local rank-only baselines; no evidence of LLM advantage'}
    write(DEST/'summary.json',summary)
    write(DEST/'audit.json',{'passed':True,'generator_git_blob_verified':True,'source_blocks':audit,
          'all_126400_source_scoped_keys_unique':len(labels)==126400,'selected_labels':12800,
          'all_rankings_unchanged':True,'sample_unchanged':True,'original_unresolved_outputs_preserved':True})
    for n in files:
        p=DEST/'snapshot'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
