"""Encoder-only public MuSiQue baseline job; no evidence labels or LLM notes."""
import fcntl,hashlib,importlib.util,json,sys,time
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert json.loads(p.read_text())==d;return
    t=p.with_suffix('.tmp.json');t.write_text(json.dumps(d));t.replace(p)
def main(root):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from mmr import mmr
    load=lambda p:json.loads(p.read_text())
    p=load(root/'protocol.json');ph=sha(root/'protocol.json')
    for f,h in p['inputs'].items():assert sha(root/f)==h,f
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>10*1024**3
    torch.set_num_threads(4)
    model=Path(snapshot_download(p['model'],revision=p['revision'],cache_dir=p['remote_model_cache'],local_files_only=True))
    for r in load(root/'official-model-tree.json'):
        if r['path'].endswith('.safetensors'):assert sha(model/r['path'])==r['lfs']['oid']
    spec=importlib.util.spec_from_file_location('pinned_gme',root/'gme_inference.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    gme=mod.GmeQwen2VL(model_path=str(model),device='cuda',max_length=1800,local_files_only=True,trust_remote_code=False,attn_implementation='sdpa')
    docs=load(root/'documents.json');qs=load(root/'questions.json');assert len(qs)==100
    def length(text):
        return len(gme.processor.tokenizer(f'<|im_start|>system\n{gme.default_instruction}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>')['input_ids'])
    lengths={d['id']:length(d['content']) for d in docs}
    save(root/'length-audit.json',dict(max_text_tokens=max(lengths.values()),truncated_unique_texts={k:v for k,v in lengths.items() if v>1800},max_length=1800))
    assert all(length(q['question'])<=1800 for q in qs)
    cache=root/'vector-cache';cache.mkdir(exist_ok=True)
    vectors={};fresh=0;hits=0;start=time.monotonic()
    items=[(d['id'],d['content'],False) for d in docs]+[(f"Q{q['index']:03}",q['question'],True) for q in qs]
    # Same official text embedding path; batching only changes throughput.
    for offset in range(0,len(items),4):
        batch=items[offset:offset+4];missing=[]
        for key,text,query in batch:
            digest=hashlib.sha256(json.dumps(['text',text,query],ensure_ascii=False).encode()).hexdigest()
            f=cache/(digest+'.npy')
            if f.exists():vectors[key]=np.load(f,allow_pickle=False);hits+=1
            else:missing.append((key,text,query,f))
        for query in (False,True):
            group=[v for v in missing if v[2]==query]
            if not group:continue
            raw=gme.embed([v[1] for v in group],[None]*len(group),is_query=query)
            vs=torch.nn.functional.normalize(raw.detach().float().cpu(),dim=1).numpy()
            for (key,_,_,f),v in zip(group,vs):
                temp=f.with_suffix('.tmp.npy');np.save(temp,v,allow_pickle=False);temp.replace(f);vectors[key]=v;fresh+=1
        for key,_,_ in batch:
            v=vectors[key];assert v.shape==(1536,) and np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-5
        if offset%400==0:print(json.dumps(dict(stage='encoding',done=offset+len(batch),total=len(items),fresh=fresh,hits=hits,elapsed=time.monotonic()-start)),flush=True)
    for q in qs:
        dest=root/'terminal'/f"M{q['index']:03}.json"
        if dest.exists():
            old=load(dest);assert old['protocol_sha256']==ph and old['qid']==q['qid'];continue
        ids=sorted(set(v for queue in q['candidates'].values() for v in queue));assert len(ids)==2400
        mat=np.stack([vectors[d] for d in ids]);scores=(mat@vectors[f"Q{q['index']:03}"]).astype(np.float64)
        order=sorted(range(len(ids)),key=lambda i:(-scores[i],ids[i]))
        top=[ids[i] for i in order[:30]]
        assert [ids[i] for i in mmr(scores,mat,1.)]==top
        methods={'gme_top30':top}
        for lam in (.5,.75,.9):methods[f'mmr_{lam}']=[ids[i] for i in mmr(scores,mat,lam)]
        save(dest,dict(index=q['index'],qid=q['qid'],protocol_sha256=ph,methods=methods,
          scores=[dict(id=d,score=float(s)) for d,s in zip(ids,scores)]))
        print(json.dumps(dict(stage='selected',index=q['index'])),flush=True)
    save(root/'encoder-summary.json',dict(questions=len(qs),unique_documents=len(docs),fresh_encodings=fresh,cache_hits=hits,
      protocol_sha256=ph,elapsed_seconds=time.monotonic()-start,new_generation_calls=0,
      terminal_hashes={f.name:sha(f) for f in sorted((root/'terminal').glob('*.json'))}))

if __name__=='__main__':
    root=Path(sys.argv[1])
    with (root/'runner.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main(root)
