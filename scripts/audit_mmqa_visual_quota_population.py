"""Broader fixed-population audit using already computed image embeddings."""
import json
from pathlib import Path
import sys
from collections import Counter

from inspect_mmqa_library_structure import records, DEV, sha
from mmqa_need_guided import save
from herb_fusion_v14 import BM25
from mmqa_visual_quota_retrieval import OUT as SOURCE, CATALOG, WEIGHTS, CLIP_SOURCE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-visual-quota-population-20261117'


def load(p):
    return json.loads(Path(p).read_text())


def main():
    assert not OUT.exists()
    save(OUT / 'protocol.json', {
        'population': 'All485 official dev questions annotated table+image; no answer-performance filtering. Previously selected8 reported separately.',
        'complex_stratum': 'At least3 distinct annotated support records; structural proxy only.',
        'retrieval': 'Reuse full844-image CLIP vectors; unchanged original-question BM25 over934 tables. Report global CLIP and top1-table entity-link stable partition, matching preceding audit.',
        'budgets': [8,16], 'baselines': ['equal table/image','fixed1-table/rest-image','any possible prefix allocation (support-label oracle audit only)'],
        'labels': 'Support IDs used after freezing rankings for diagnosis; no gold answers or intermediate-answer values used.',
        'model_calls':0, 'inputs':{str(p):sha(p) for p in [DEV, SOURCE/'image-embeddings.json', SOURCE/'image-catalog.json', CATALOG, WEIGHTS, Path(__file__)]}})
    qs = [{'qid':q['qid'],'question':q['question']} for q in records(DEV) if {s['doc_part'] for s in q['supporting_context']} == {'table','image'}]
    assert len(qs)==485
    save(OUT / 'questions.json', qs)
    sys.path.insert(0, str(CLIP_SOURCE))
    sys.path.insert(0, '/private/tmp/activerank-mmqa-v16-deps')
    import clip
    import numpy as np
    import torch
    torch.set_num_threads(2)
    model,_=clip.load(str(WEIGHTS),device='cpu',jit=False)
    model.eval()
    cached=load(SOURCE/'image-embeddings.json')
    ids=cached['image_ids']
    matrix=np.array(cached['image_embeddings'],dtype=np.float32)
    images={r['id']:r for r in load(SOURCE/'image-catalog.json')}
    tables=[r for r in load(CATALOG) if r['library']=='table']
    byid={r['id']:r for r in tables}
    index=BM25(tables)
    ranked={}
    truncated=[]
    with torch.no_grad():
        for start in range(0,len(qs),32):
            batch=qs[start:start+32]
            feat=model.encode_text(clip.tokenize([q['question'] for q in batch],truncate=True)).float()
            feat=feat/feat.norm(dim=-1,keepdim=True)
            scores=feat.cpu().numpy()@matrix.T
            for q,ss in zip(batch,scores):
                if len(clip.clip._tokenizer.encode(q['question']))+2>77: truncated.append(q['qid'])
                cs=dict(zip(ids,ss.tolist()))
                order=sorted(ids,key=lambda d:(-cs[d],d))
                ts=index.scores(q['question'])
                tt=sorted(index.ids,key=lambda d:(-ts.get(d,0),d))
                links=set(byid[tt[0]]['linked_entities'])
                linked={d for d in ids if images[d]['entity_key'] in links}
                lo=[d for d in order if d in linked]+[d for d in order if d not in linked]
                ranked[q['qid']]={'table':tt,'image_clip':order,'image_linked_clip':lo,'linked_images':len(linked)}
            if start%96==0:print(json.dumps({'ranked':min(start+32,len(qs)),'total':len(qs)}),flush=True)
    save(OUT/'rankings.json',ranked)
    save(OUT/'rankings-lock.json',{'rankings_sha256':sha(OUT/'rankings.json'),'query_truncations':truncated})
    gold={q['qid']:q for q in records(DEV) if q['qid'] in ranked}
    prior={q['qid'] for q in load(SOURCE/'questions.json')}
    rows=[]
    for q in qs:
        s={(x['doc_part'],x['doc_id']) for x in gold[q['qid']]['supporting_context']}
        r=ranked[q['qid']]
        tpos={d:i+1 for i,d in enumerate(r['table'])}
        row=dict(q,support_count=len(s),complex=len(s)>=3,previous_eight=q['qid'] in prior,type=gold[q['qid']]['metadata']['type'],views={})
        for view in ('image_clip','image_linked_clip'):
            ipos={d:i+1 for i,d in enumerate(r[view])}
            need={'table':max(tpos[d] for k,d in s if k=='table'),'image':max(ipos[d] for k,d in s if k=='image')}
            budgets={}
            for k in (8,16):
                eq=all(v<=k//2 for v in need.values())
                skew=need['table']<=1 and need['image']<=k-1
                feasible=sum(need.values())<=k
                budgets[str(k)]={'uniform':eq,'fixed_skew':skew,'any_prefix':feasible,'headroom_over_uniform':feasible and not eq,'headroom_over_fixed_skew':feasible and not skew}
            row['views'][view]={'min_prefix_depths':need,'budgets':budgets}
        rows.append(row)
    summary={'n':485,'complex_n':sum(r['complex'] for r in rows),'complex_table_rank_distribution':dict(Counter(r['views']['image_clip']['min_prefix_depths']['table'] for r in rows if r['complex'])),'views':{},'model_calls':0}
    for view in ('image_clip','image_linked_clip'):
        summary['views'][view]={}
        for group,rs in [('all',rows),('complex',[r for r in rows if r['complex']]),('previous_eight',[r for r in rows if r['previous_eight']])]:
            summary['views'][view][group]={k:{f:sum(r['views'][view]['budgets'][k][f] for r in rs) for f in ('uniform','fixed_skew','any_prefix','headroom_over_uniform','headroom_over_fixed_skew')} for k in ('8','16')}
    save(OUT/'cases.json',rows)
    save(OUT/'summary.json',summary)
    save(OUT/'opportunities-over-fixed-skew.json',[r for r in rows if any(r['views'][v]['budgets']['8']['headroom_over_fixed_skew'] for v in ('image_clip','image_linked_clip'))])
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
