"""CPU-only MMR over existing GME vectors; no model loading or support labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert load(p)==d;return
    temp=p.with_suffix('.tmp.json');temp.write_text(json.dumps(d));temp.replace(p)

def mmr(scores,vectors,lam,cap=30):
    """Inputs sorted by candidate ID; exact ties keep lexicographically first ID."""
    chosen=[];used=np.zeros(len(scores),dtype=bool);redundancy=None
    for _ in range(min(cap,len(scores))):
        values=scores.copy() if not chosen else lam*scores-(1-lam)*redundancy
        values[used]=-np.inf;i=int(np.argmax(values));chosen.append(i);used[i]=True
        sim=vectors@vectors[i]
        redundancy=sim if redundancy is None else np.maximum(redundancy,sim)
    return chosen

def main(root,out):
    out.mkdir(exist_ok=True,parents=True);start=time.monotonic()
    protocol=load(root/'protocol.json');encoder=load(root/'encoder-summary.json')
    assert sha(root/'protocol.json')==encoder['protocol_sha256']
    for name in ['documents.json','questions.json']:assert sha(root/name)==protocol['inputs'][name]
    settings=dict(horizon=800,budget=30,lambdas=[0.5,0.75,0.9],primary_lambda=0.5,
       formula='lambda*cos(query,document)-(1-lambda)*max cos(document,selected); first choice max query score',
       similarity='Original cached unit-normalized GME vectors; no clipping, normalization, source quota, deduplication, or LLM-derived inputs.',
       ties='lexicographic candidate ID',source='https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf',
       generation_calls=0,new_encodings=0,model=protocol['model'],revision=protocol['revision'],
       script_sha256=sha(__file__),source_protocol_sha256=sha(root/'protocol.json'))
    save(out/'protocol.json',settings)
    documents=load(root/'documents.json');questions=load(root/'questions.json');vectors={};cachehashes={}
    def get(identity):
        key=hashlib.sha256(json.dumps(identity,ensure_ascii=False).encode()).hexdigest()
        fp=root/'vector-cache'/f'{key}.npy';v=np.load(fp,allow_pickle=False)
        assert v.shape==(1536,) and np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-5
        cachehashes[fp.name]=sha(fp);return v
    for key,d in documents.items():
        identity=['text',d['content'],False] if d['library']=='text' else ['image',sha(root/d['image_path'])]
        vectors[key]=get(identity)
    scores_checked=0;maxerr=0.
    for q in questions:
        sp=root/'terminal'/f"P{q['index']:03}.json";assert sha(sp)==encoder['terminal_hashes'][sp.name]
        rows=sorted(load(sp)['scores'],key=lambda r:r['id']);assert len(rows)==1600
        mat=np.stack([vectors[r['library']+':'+r['doc_id']] for r in rows]);rel=np.array([r['score'] for r in rows],dtype=np.float64)
        query=get(['text',q['question'],True]);err=float(np.max(np.abs(mat@query-rel)));assert err<2e-6,err
        scores_checked+=len(rows);maxerr=max(maxerr,err)
        original=sorted(range(len(rows)),key=lambda i:(-rel[i],rows[i]['id']))[:30]
        assert mmr(rel,mat,1.)==original
        methods={}
        for lam in settings['lambdas']:
            ids=mmr(rel,mat,lam)
            methods[str(lam)]=dict(ids=[rows[i]['id'] for i in ids],docs={s:[rows[i]['doc_id'] for i in ids if rows[i]['library']==s] for s in ['text','image']},paid=30)
        save(out/'selections'/f"P{q['index']:03}.json",dict(qid=q['qid'],index=q['index'],methods=methods))
        if q['index']%25==0:print(json.dumps(dict(stage='selecting',complete=q['index'],total=400,seconds=time.monotonic()-start)),flush=True)
    save(out/'selection-lock.json',dict(files={f.name:sha(f) for f in sorted((out/'selections').glob('*.json'))},protocol_sha256=sha(out/'protocol.json'),cached_vector_hashes=cachehashes))
    save(out/'summary.json',dict(questions=400,score_checks=scores_checked,max_query_score_error=maxerr,lambda1_top30_exact_checks=400,seconds=time.monotonic()-start,generation_calls=0,new_encodings=0))
    print(json.dumps(dict(stage='complete',seconds=time.monotonic()-start)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
