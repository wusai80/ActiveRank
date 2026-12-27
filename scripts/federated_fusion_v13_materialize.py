#!/usr/bin/env python3
"""Reconstruct fixed candidates, harvest exact archive text, then run ordinary mergers."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,hashlib,json,math,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.federated_fusion_v13_prepare import OUT,RAW,REV,sha,write
from activeprobe.federated_fusion_v13 import identity,merge,resolve_labels,metrics,macro_bounds
ARCHIVE_ORDER=['arguana','scidocs','scifact','dbpedia-entity','signal1m','trec-news','fever','climate-fever',
               'nfcorpus','fiqa','trec-covid','nq','hotpotqa','robust04','msmarco','webis-touche2020']
METHODS=['round_robin','rank_reciprocal','score_minmax','score_zscore']

def main():
    for name,h in json.loads((OUT/'sample-lock.json').read_text()).items():assert sha(ROOT/name)==h
    manifest=json.loads((RAW/'download-manifest.json').read_text())
    for r in manifest:assert r['commit']==REV and sha(RAW/r['path'])==r['sha256']
    config=json.loads((OUT/'config.json').read_text());sample=json.loads((OUT/'sample.json').read_text())['query_ids']
    queries={str(q['_id']):q['text'] for q in map(json.loads,(OUT/'metadata/requests.jsonl').read_text().splitlines())}
    pools=defaultdict(list);run_audit={};selected_runs=[]
    for r in manifest:
        if not r['path'].startswith('dataset/search_results/'):continue
        source=Path(r['path']).parts[2];rows=0
        with (RAW/r['path']).open() as f:
            for line in f:
                qid,_,docid,rank,score,_=line.split();rank=int(rank);score=float(score);rows+=1
                assert math.isfinite(score) and rank>=0
                if rank<10:
                    pools[qid].append({'id':identity(source,docid),'source':source,'docid':docid,'rank':rank+1,'score':score})
                    if qid in sample:selected_runs.append({'qid':qid,'source':source,'raw_line':line.rstrip('\n')})
        run_audit[source]={'raw_rows':rows,'sha256':r['sha256']}
    assert set(pools)==set(queries) and len(run_audit)==16
    for qid,rows in pools.items():
        assert len(rows)==160 and len({c['id'] for c in rows})==160
        for s in config['sources']:
            ranks=sorted(c['rank'] for c in rows if c['source']==s);assert ranks==list(range(1,11))
    # Extract only document text from published archives. Generated responses are
    # never retained or used as selector input, labels, or answer references.
    text_variants=defaultdict(dict);archive_audit={}
    for kind in ['naive-fed','best-fed']:
        path=RAW/f'dataset/response_generated/{kind}/gpt4.jsonl';archive_hash=sha(path);count=0;ambiguous=0
        for line in path.open():
            r=json.loads(line);qid=str(r['qid']);assert r['query']==queries[qid]
            ids=r['search_ids'];passages=r['search_results'];assert len(ids)==len(passages)
            if kind=='naive-fed':assert len(ids)==16
            for i,(docid,text) in enumerate(zip(ids,passages)):
                docid=str(docid);matches=[c for c in pools[qid] if c['docid']==docid]
                if kind=='naive-fed':
                    source=ARCHIVE_ORDER[i];matches=[c for c in matches if c['source']==source and c['rank']==1]
                    assert len(matches)==1,'archive source order differs from released generator'
                if len(matches)!=1:ambiguous+=1;continue
                cid=matches[0]['id'];assert isinstance(text,str) and text.strip()
                key=hashlib.sha256(text.encode()).hexdigest()
                text_variants[cid].setdefault(key,{'text':text,'provenance':{'archive':kind,'qid':qid,'position':i,'archive_sha256':archive_hash}})
                count+=1
        archive_audit[kind]={'unambiguously_mapped_occurrences':count,'ambiguous_occurrences_not_used':ambiguous}
    texts={cid:next(iter(v.values()))['text'] for cid,v in text_variants.items() if len(v)==1}
    provenance={cid:next(iter(v.values()))['provenance'] for cid,v in text_variants.items() if len(v)==1}
    conflicts=[cid for cid,v in text_variants.items() if len(v)>1]
    packets=[];missing=Counter();needed={}
    for qid in sample:
        candidates=[]
        for c in sorted(pools[qid],key=lambda c:(c['source'],c['rank'])):
            candidates.append(dict(c,text=texts.get(c['id']),text_provenance=provenance.get(c['id'])))
            if c['id'] not in texts:missing[c['source']]+=1;needed[c['id']]={'source':c['source'],'docid':c['docid']}
        packets.append({'query_id':qid,'question':queries[qid],'candidates':candidates})
    write(OUT/'packets.json',packets);write(OUT/'selected-run-lines.json',selected_runs)
    write(OUT/'missing-texts.json',list(needed.values()))
    write(OUT/'upstream-manifest.json',manifest)
    shutil.copyfile(RAW/'tree.json',OUT/'upstream-tree.json')
    qrels=defaultdict(lambda:defaultdict(set))
    for line in (RAW/'dataset/qrels/BEIR-QRELS-RM.txt').open():
        qid,_,docid,grade=line.split();qrels[qid][docid].add(int(grade))
    labels={};issues={};results=[]
    for p in packets:
        qid=p['query_id'];lab,iss=resolve_labels(p['candidates'],qrels[qid],texts);labels[qid]=lab;issues[qid]=iss
        outputs={m:merge(qid,p['candidates'],m) for m in METHODS}
        assert outputs['round_robin']==outputs['rank_reciprocal']
        for method,order in outputs.items():
            results.append({'query_id':qid,'method':method,'ranking':order,'status':'scored' if not iss else 'unresolved_labels',
                'metrics':{str(k):metrics(order,lab,k) for k in config['evaluation_k']} if not iss else None})
    write(OUT/'evaluation/labels.json',labels);write(OUT/'evaluation/issues.json',issues)
    shutil.copyfile(RAW/'dataset/qrels/BEIR-QRELS-RM.txt',OUT/'evaluation/upstream-qrels.txt')
    write(OUT/'baseline-results.json',results)
    scores={}
    for method in METHODS:
        scores[method]={str(k):macro_bounds([r['metrics'][str(k)]['ndcg'] for r in results if r['method']==method and r['status']=='scored'],80) for k in config['evaluation_k']}
    summary={'sample_cases':80,'candidate_occurrences':12800,'unique_candidate_ids':len({c['id'] for p in packets for c in p['candidates']}),
             'text_occurrences_available':sum(c['text'] is not None for p in packets for c in p['candidates']),
             'complete_text_cases':sum(all(c['text'] is not None for c in p['candidates']) for p in packets),
             'missing_text_occurrences_by_source':dict(missing),'missing_unique_texts':len(needed),'archive_text_conflicts':conflicts,
             'archive_audit':archive_audit,'run_audit':run_audit,'fully_resolved_label_cases':sum(not v for v in issues.values()),
             'label_issue_counts':dict(Counter(i['reason'] for v in issues.values() for i in v)),
             'ndcg_fixed_80_bounds':scores,'round_robin_rank_reciprocal_identical':True,
             'llm_calls':0,'answer_generation_calls':0,'strong_content_reranker_complete':False,
             'claim':'ordinary rank-only calibration; no LLM or answer-quality comparison'}
    write(OUT/'preparation-summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['run_audit','archive_text_conflicts']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
