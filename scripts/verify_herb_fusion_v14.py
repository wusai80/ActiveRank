"""Verify sealed inputs, reproducible rankings, objective metrics and prior deliveries."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from herb_fusion_v14 import RAW, ROOT, OUT, SOURCES, read, digest, write, artifact_text


def main():
    manifest=read(OUT/'manifest.json')
    for name,sha in manifest['source_files'].items():
        assert digest(RAW/name)==sha,name
    assert digest(ROOT/'docs/herb-fusion-v14-protocol.md')==manifest['protocol_sha256']
    assert digest(ROOT/'scripts/herb_fusion_v14.py')==manifest['prepare_script_sha256']
    for name,sha in read(OUT/'pre-gold-seal.json')['sha256'].items():
        assert digest(OUT/name)==sha,name
    expected=[]
    for p in sorted((RAW/'data/products').glob('*.json')):
        d=read(p)
        for s in ('documents','slack','meeting_transcripts','meeting_chats','prs','urls'):
            for occurrence,a in enumerate(d[s]):
                text=artifact_text(p.stem,s,a).split()
                aid=f"{p.stem}|{s}|{occurrence}|{a['id']}"
                for start in range(0,len(text),150):
                    if start and start+30>=len(text):break
                    expected.append((aid+f'|w{start}',' '.join(text[start:start+180])))
    corpus=read(OUT/'corpus.json')
    assert expected==[(c['id'],c['text']) for c in corpus]
    assert len({c['id'] for c in corpus})==len(corpus)
    evalrows=read(OUT/'evaluation.json')
    answers=read(OUT/'assistant-decisions.json')+read(OUT/'ordinary-answers.json')
    verified_rankings=0
    for p in sorted((OUT/'requests').glob('*.json')):
        req=read(p);cs=req['candidates'];byid={c['candidate_id']:c for c in cs};qid=req['question']['id']
        baseline=read(OUT/'baselines'/p.name); vectors=np.array([r['vector'] for r in baseline['vectors_and_chunk_audit']])
        sim=vectors[1:]@vectors[0];pair=vectors[1:]@vectors[1:].T
        methods={}
        methods['round_robin']=[c['candidate_id'] for c in sorted(cs,key=lambda c:(c['local_rank'],SOURCES.index(c['library'])))[:10]]
        methods['global_bm25']=[c['candidate_id'] for c in sorted(cs,key=lambda c:(-c['global_score'],c['id']))[:10]]
        methods['minilm']=[cs[i]['candidate_id'] for i in sorted(range(len(cs)),key=lambda i:(-sim[i],cs[i]['id']))[:10]]
        for name in ('minmax','zscore'):
            scores={}
            for s in SOURCES:
                rows=[c for c in cs if c['library']==s];x=[c['local_score'] for c in rows]
                center=min(x) if name=='minmax' else sum(x)/len(x)
                scale=max(x)-min(x) if name=='minmax' else math.sqrt(sum((z-center)**2 for z in x)/len(x))
                scores.update({c['candidate_id']:(c['local_score']-center)/scale if scale else 0 for c in rows})
            methods[name]=[c['candidate_id'] for c in sorted(cs,key=lambda c:(-scores[c['candidate_id']],c['id']))[:10]]
        picked=[]
        for _ in range(10):
            scores={i:.7*sim[i]-.3*(max(pair[i,j] for j in picked) if picked else 0) for i in range(len(cs)) if i not in picked}
            picked.append(min(scores,key=lambda i:(-scores[i],cs[i]['id'])))
        methods['minilm_mmr']=[cs[i]['candidate_id'] for i in picked]
        assert methods==baseline['methods']
        verified_rankings+=len(methods)
        own=next(a for a in answers if a['question_id']==qid and 'selected' in a)
        methods['assistant']=own['selected']
        q=req['question'];gold=read(RAW/'data/products'/f"{q['product']}.json")['answerable_questions'][q['index']]
        for result in [r for r in evalrows if r['question_id']==qid]:
            selected=[byid[c] for c in methods[result['method']]]
            assert len(selected)<=10 and sum(len(c['text'].split()) for c in selected)<=1800
            hit={c['artifact_id'] for c in selected if c['product']==q['product']}&set(gold['citations'])
            assert result['citation_recall']==len(hit)/len(set(gold['citations']))
            if 'f1' in result:
                a=next(a for a in answers if a['question_id']==qid and a.get('method','assistant')==result['method'])
                actual=set(a['employee_ids']);target=set(gold['ground_truth'])
                assert result['f1']==2*len(actual&target)/(len(actual)+len(target))
    prior=0
    for directory in ('federated-fusion-v13','federated-fusion-v13-self-diagnostic','federated-fusion-v13-answer-diagnostic'):
        seal=read(ROOT/'outputs'/directory/'delivery-seal.json')
        for name,sha in seal['artifact_files'].items():assert digest(ROOT/name)==sha,name
        prior+=len(seal['artifact_files'])
    routing=read(OUT/'routing-diagnostic.json')['rows'];assert len(routing)==100
    for condition,summary in read(OUT/'routing-summary.json').items():
        rows=[r for r in routing if r['condition']==condition]
        assert len(rows)==summary['n']==50
        assert sum(r['citation_recall'] for r in rows)/len(rows)==summary['mean_citation_recall']
    audit={'status':'passed','upstream_files':len(manifest['source_files']),'exact_raw_chunks':len(corpus),
           'recomputed_rankings':verified_rankings,'recomputed_metric_rows':len(evalrows),'actual_answers':len(answers),
           'prior_v13_artifacts_unchanged':prior,'routing_queries':50,'routing_conditions':2,'external_model_api_calls':0}
    if not (OUT/'integrity-audit.json').exists():write(OUT/'integrity-audit.json',audit)
    else:assert read(OUT/'integrity-audit.json')==audit
    if (OUT/'delivery-seal.json').exists():
        for name,sha in read(OUT/'delivery-seal.json')['artifact_files'].items():assert digest(ROOT/name)==sha,name
        audit['delivery_seal_verified']=True
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
