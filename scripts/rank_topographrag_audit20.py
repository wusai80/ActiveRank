"""Original-query BM25 + native-pixel CLIP diagnostic, no generative calls."""
from pathlib import Path
import hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/topographrag-audit20-20261205'
sys.path.append('/tmp/activerank-spiqa-deps')
sys.path.insert(0,str(ROOT/'outputs/mmqa-aggregate30-pool-20261126/encoder-source'))
import numpy as np
import torch
from PIL import Image
from clip.model import build_model
from clip.clip import _transform,tokenize
from herb_fusion_v14 import BM25

def save(n,x): (OUT/n).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

def main():
    catalog=json.loads((OUT/'catalog.json').read_text());qs=json.loads((OUT/'questions.json').read_text())
    weights=Path('/tmp/activerank-clip-ViT-B-32.pt')
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    torch.set_num_threads(4)
    model=build_model(torch.jit.load(str(weights),map_location='cpu').state_dict()).float().eval()
    pre=_transform(model.visual.input_resolution)
    images=[r for c in catalog.values() for r in c['image']];start=time.monotonic();vectors={}
    with torch.inference_mode():
        for i in range(0,len(images),16):
            batch=images[i:i+16];ts=[]
            for r in batch:
                with Image.open(ROOT/r['file']) as im: ts.append(pre(im))
            v=model.encode_image(torch.stack(ts));v/=v.norm(dim=-1,keepdim=True)
            vectors.update({r['id']:x for r,x in zip(batch,v.numpy())})
            if i%128==0:
                status={'stage':'encoding','images':len(vectors),'total':len(images),'seconds':round(time.monotonic()-start)}
                save('status.json',status);print(json.dumps(status),flush=True)
        trunc=[]
        for q in qs:
            try: tokenize(q['question'],truncate=False)
            except RuntimeError: trunc.append(q['qid'])
        qv=model.encode_text(tokenize([q['question'] for q in qs],truncate=True));qv/=qv.norm(dim=-1,keepdim=True);qv=qv.numpy()
    np.savez_compressed(OUT/'image-vectors.npz',ids=np.array(list(vectors)),vectors=np.stack(list(vectors.values())))
    ranks={};bm={d:BM25(c['text']) for d,c in catalog.items()}
    for q,v in zip(qs,qv):
        d=str(q['doc_id']);scores=bm[d].scores(q['question']);c=catalog[d]
        ranks[q['qid']]={'text':sorted([{'id':r['id'],'score':scores.get(r['id'],0)} for r in c['text']],key=lambda r:(-r['score'],r['id'])),
                           'image':sorted([{'id':r['id'],'score':float(vectors[r['id']]@v)} for r in c['image']],key=lambda r:(-r['score'],r['id']))}
    save('rankings.json',ranks)
    # Labels are loaded only after all rankings have been computed and saved.
    gold=json.loads((OUT/'gold-evidence.json').read_text());result=[]
    for q in qs:
        rank=ranks[q['qid']];g=gold[q['qid']];depths={s:max([next(i+1 for i,r in enumerate(rank[s]) if r['id']==gid) for gid in g[s]],default=0) for s in ['text','image']}
        metrics={}
        for b in [10,20,30]:
            # Equal quotas, with unused quota returned to the other source.
            k={s:min(b//2,len(rank[s])) for s in ['text','image']}
            for s in ['text','image']: k[s]+=min(b-sum(k.values()),len(rank[s])-k[s])
            metrics[str(b)]={'equal_prefix':all(depths[s]<=k[s] for s in k),'equal_allocation':k,
                             'oracle_prefix_allocation':sum(depths.values())<=b}
        result.append({'qid':q['qid'],'gold_depths':depths,'candidate_counts':{s:len(rank[s]) for s in rank},'budgets':metrics})
    save('per-question.json',result)
    summary={'questions':len(qs),'budgets':{str(b):{m:sum(r['budgets'][str(b)][m] for r in result) for m in ['equal_prefix','oracle_prefix_allocation']} for b in [10,20,30]},
             'query_truncations':trunc,'seconds':round(time.monotonic()-start),'llm_calls':0,
             'limits':'BM25 + CLIP diagnostic, not GME or full EASE. Gold-ID coverage does not prove necessity or correct answers. Oracle is an upper bound, not an online method. Four non-gold visual regions unavailable in reused archive are omitted.'}
    save('summary.json',summary);save('status.json',{'stage':'complete',**summary});print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
