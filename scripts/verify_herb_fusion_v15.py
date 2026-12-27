"""Audit v15 provenance, ordinary rankings, references, metrics and frozen v14."""
import json
import math
from pathlib import Path
import numpy as np
import herb_fusion_v15 as m


def main():
    out=m.OUT
    manifest=m.read(out/'manifest.json')
    assert manifest['protocol_sha256']==m.digest(m.ROOT/'docs/herb-fusion-v15-protocol.md')
    assert manifest['prepare_script_sha256']==m.digest(m.ROOT/'scripts/herb_fusion_v15.py')
    assert manifest['v14_seal_sha256']==m.digest(m.OLD/'delivery-seal.json')
    oldseal=m.read(m.OLD/'delivery-seal.json')
    for path,sha in oldseal['artifact_files'].items():assert m.digest(m.ROOT/path)==sha,path
    for path,sha in m.read(out/'pre-gold-seal.json')['artifact_files'].items():assert m.digest(out/path)==sha,path
    parents=m.read(out/'parents.json')
    assert parents==m.build_parents(), 'parent content must reconstruct exactly from raw source fields'
    byparent={p['id']:p for p in parents}
    # Independently reconstruct interval coverage as a set of covered word positions.
    pools=m.read(out/'retrieval-pools.json');retrieval=m.read(out/'retrieval-evaluation.json')
    for pool in pools:
        q=pool['question'];gold=m.read(m.RAW/'data/products'/f'{q["product"]}.json')['answerable_questions'][q['index']]
        partial=set();full=set();covered={}
        for c in pool['candidates']:
            parent=byparent[c['parent_id']]
            assert c['text']==' '.join(parent['text'].split()[c['offset']:c['end']])
            for span in c['spans']:
                key=(c['parent_id'],span['artifact_id']);covered.setdefault(key,set()).update(range(span['start'],span['end']))
        for (pid,aid),positions in covered.items():
            span=next(s for s in byparent[pid]['spans'] if s['artifact_id']==aid)
            partial.add(aid)
            if positions==set(range(span['start'],span['end'])):full.add(aid)
        target=set(gold['citations']);result=next(r for r in retrieval if r['question_id']==q['id'])
        assert result['partial_hits']==sorted(partial&target)
        assert result['full_hits']==sorted(full&target)
    decisions=m.read(out/'assistant-decisions.json');answers=m.read(out/'answers.json');evals=m.read(out/'answer-evaluation.json')
    checked_rankings=0
    for path in sorted((out/'requests').glob('*.json')):
        req=m.read(path);q=req['question'];cs=req['candidates'];byid={c['candidate_id']:c for c in cs}
        b=m.read(out/'baselines'/path.name);mat=np.array([v['vector'] for v in b['vectors_and_chunk_audit']])
        sim=mat[1:]@mat[0];pair=mat[1:]@mat[1:].T
        bm=m.BM25(cs).scores(q['question']);assert bm==b['bm25_scores']
        methods={
          'round_robin':[c['candidate_id'] for c in sorted(cs,key=lambda c:(c['local_rank'],m.SOURCES.index(c['library'])))[:10]],
          'candidate_bm25':[c['candidate_id'] for c in sorted(cs,key=lambda c:(-bm.get(c['id'],0),c['id']))[:10]],
          'minilm':[cs[i]['candidate_id'] for i in sorted(range(len(cs)),key=lambda i:(-sim[i],cs[i]['id']))[:10]],
          'template_coverage':m.template_coverage(req)}
        for name in ['minmax','zscore']:
            scores={}
            for s in m.SOURCES:
                rows=[c for c in cs if c['library']==s];vals=[c['local_score'] for c in rows]
                center=min(vals) if name=='minmax' else sum(vals)/len(vals)
                scale=max(vals)-min(vals) if name=='minmax' else math.sqrt(sum((x-center)**2 for x in vals)/len(vals))
                scores.update({c['candidate_id']:(c['local_score']-center)/scale if scale else 0 for c in rows})
            methods[name]=[c['candidate_id'] for c in sorted(cs,key=lambda c:(-scores[c['candidate_id']],c['id']))[:10]]
        picked=[]
        for _ in range(10):
            vals={i:.7*float(sim[i])-.3*(max(float(pair[i,j]) for j in picked) if picked else 0) for i in range(len(cs)) if i not in picked}
            picked.append(min(vals,key=lambda i:(-vals[i],cs[i]['id'])))
        methods['minilm_mmr']=[cs[i]['candidate_id'] for i in picked]
        assert methods==b['methods'];checked_rankings+=len(methods)
        methods.update({d['method']:d['selected'] for d in decisions if d['question_id']==q['id']})
        target=set(m.read(m.RAW/'data/products'/f'{q["product"]}.json')['answerable_questions'][q['index']]['ground_truth'])
        for a in [a for a in answers if a['question_id']==q['id']]:
            selected=methods[a['method']];assert len(set(selected))==len(selected)<=10
            assert sum(len(byid[c]['text'].split()) for c in selected)<=1800
            assert set(a['support'])==set(a['employee_ids'])
            for eid,refs in a['support'].items():
                assert refs and set(refs)<=set(selected)
                assert any(eid in byid[c]['text'] for c in refs), (q['id'],a['method'],eid)
            pred=set(a['employee_ids']);row=next(r for r in evals if r['question_id']==q['id'] and r['method']==a['method'])
            assert row['f1']==2*len(pred&target)/(len(pred)+len(target))
    for w in m.read(out/'source-review.json')['witnesses']:
        req=m.read(out/'requests'/f'{w["question_id"]}.json')
        assert w['quote'] in next(c['text'] for c in req['candidates'] if c['candidate_id']==w['candidate_id'])
    summary=m.read(out/'summary.json')
    assert summary['mean_partial_citation_recall']==sum(r['partial_citation_recall'] for r in retrieval)/50
    assert summary['mean_full_citation_recall']==sum(r['full_citation_recall'] for r in retrieval)/50
    for method,value in summary['answer_mean_f1'].items():assert value==sum(r['f1'] for r in evals if r['method']==method)/2
    audit={'status':'passed','raw_reconstructed_parents':len(parents),'candidate_pools':len(pools),'candidate_views':sum(len(p['candidates']) for p in pools),
           'independently_checked_retrieval_intervals':50,'recomputed_ordinary_rankings':checked_rankings,
           'assistant_decisions':len(decisions),'answer_records':len(answers),'distinct_answer_texts':len({a['answer'] for a in answers}),
           'unchanged_v14_sealed_files':len(oldseal['artifact_files']),'external_model_api_calls':0}
    if not (out/'integrity-audit.json').exists():m.write(out/'integrity-audit.json',audit)
    else:assert m.read(out/'integrity-audit.json')==audit
    if (out/'delivery-seal.json').exists():
        for path,sha in m.read(out/'delivery-seal.json')['artifact_files'].items():assert m.digest(m.ROOT/path)==sha,path
        audit['delivery_seal_verified']=True
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
