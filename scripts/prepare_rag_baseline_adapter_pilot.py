"""Four label-blind old-case adapter probes; actual CLIP, zero LLM calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/private/tmp/activerank-wide-eval-deps-20261124')
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k,query_packet
from mmqa_gpt_native_transport import sha,write

OUT=ROOT/'outputs/mmqa-rag-baseline-adapter-pilot-20261127'
SOURCE=Path('/tmp/activerank-rag-source-review-20261126')
WEIGHTS=Path('/private/tmp/activerank-clip-ViT-B-32.pt')
SPACE='OpenAI-CLIP-ViT-B-32-joint-unit-cosine-77tokens-v1'
POOLS={'original64':'mmqa-wide64-pool-20261124','confirmation37':'mmqa-confirmation37-preparation-20261125','aggregate30':'mmqa-aggregate30-pool-20261126'}
RUNS={'original64':'mmqa-wide64-dynamic-20261124','confirmation37':'mmqa-confirmation37-run-20261125','aggregate30':'mmqa-aggregate30-run-20261126'}
load=lambda p:json.loads(p.read_text())


def main():
    assert not OUT.exists()
    upstream=Upstream(SOURCE)
    source=ROOT/'outputs/mmqa-cache-reuse131-20261126/plans.json'
    old=load(source);seed='rag-original-kernel-adapter-smoke-20261127'
    cases=sorted(old,key=lambda q:hashlib.sha256((seed+':'+q['qid']).encode()).hexdigest())[:4]
    OUT.mkdir();pins={str(source):sha(source),str(WEIGHTS):sha(WEIGHTS)}
    for p in [Path(__file__),ROOT/'activeprobe/rag_baseline_adapters.py',ROOT/'outputs/mmqa-expansion-validation-20261126/questions.json']:
        pins[str(p)]=sha(p)
    for p in (ROOT/'outputs/mmqa-confirmation37-preparation-20261125/encoder-source/clip').glob('*'):
        if p.is_file():pins[str(p)]=sha(p)
    write(OUT/'protocol.json',dict(status='preparing',case_keys=[dict(qid=q['qid'],batch=q['batch'],index=q['index']) for q in cases],
        seed=seed,selection='First4 old131 by fixedhash. No support labels or outcomes used; these are development adapter probes, not new100 evaluation.',
        candidate_pool='Same eligible read records in frozenH36 timelines, union two sources; exact aliases evaluator-side only. No candidate filtering changes.',
        adaptive_k='Original single-list kernel, buffer5, tail0.1, finalcap30. Genuine common CLIP cosines; no source-specific normalization or quota allocation.',
        embedding='Existing officialCLIPViT-B/32 joint image/text space; native images, text title+body truncated to77BPEtokens. Report truncation. Input-representation adaptation, not original BGE textual benchmark reproduction.',
        lancer='Original sum default,nsubquestions2. Nativeimage transport andsharedtable are declared adaptations. Only packet preparation this command; no model calls.',
        budget='LANCER all-candidate inspection and repeat exposures counted separately from finalcap30; Adaptive-k may select less than30.',
        labels_loaded=False,new100_used_for_tuning=False,input_hashes=pins))
    sys.path.insert(0,str(ROOT/'outputs/mmqa-confirmation37-preparation-20261125/encoder-source'))
    import numpy as np
    import torch
    from PIL import Image,ImageOps
    from clip.model import build_model
    from clip.clip import tokenize,_transform
    torch.set_num_threads(2)
    checkpoint=torch.jit.load(str(WEIGHTS),map_location='cpu').eval()
    model=build_model(checkpoint.state_dict()).float().eval();del checkpoint
    preprocess=_transform(model.visual.input_resolution);resources={};summary=[];source_locks={}
    def encode(texts):
        with torch.no_grad():
            x=model.encode_text(tokenize(texts,truncate=True)).float()
            x=x/x.norm(dim=-1,keepdim=True)
            return x.cpu().numpy()
    def truncated(text):
        try:tokenize([text],truncate=False);return False
        except RuntimeError:return True
    for case_n,q in enumerate(cases,1):
        batch=q['batch'];pool=ROOT/'outputs'/POOLS[batch];run=ROOT/'outputs'/RUNS[batch]
        if batch not in resources:
            paths={n:pool/n for n in ['text-catalog.json','image-catalog.json','image-embeddings.json','image-receipts.json']}
            paths['common-tables.json']=run/'common-tables.json'
            for path in paths.values():source_locks[str(path)]=sha(path)
            r={n:load(p) for n,p in paths.items()};raw=r['image-embeddings.json']
            assert raw['checkpoint_sha256']==pins[str(WEIGHTS)]
            resources[batch]=( {d['id']:d for d in r['text-catalog.json']},dict(zip(raw['image_ids'],raw['image_embeddings'])),r['image-receipts.json']['files'],r['common-tables.json'])
        cats,vectors,receipts,tables=resources[batch]
        t=tables[q['qid']];table=dict(title=t['title'],content='\n'.join([t['title'],t['table_name'],' | '.join(t['header'])]+[' | '.join(row) for row in t['rows']]))
        records=[];texts=[];text_positions=[];image_checks=[]
        for library in ['text','image']:
            for r in q['timeline'][library]:
                if r['action']!='read':continue
                rec={k:r[k] for k in ('id','doc_id','title','rank')};rec['library']=library
                if library=='text':
                    rec['content']=cats[r['doc_id']]['text'];rec['embedding_truncated']=truncated(rec['content'])
                    text_positions.append(len(records));texts.append(rec['content'])
                else:
                    receipt=receipts[r['doc_id']];path=Path(receipt['path']);assert sha(path)==receipt['sha256']
                    source_locks[str(path)]=receipt['sha256']
                    dest=OUT/'images'/f"{r['doc_id']}.png";dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():
                        with Image.open(path) as im:
                            rgba=ImageOps.exif_transpose(im).convert('RGBA')
                            Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB').save(dest)
                    rec['image_path']=str(dest);rec['image_sha256']=sha(dest)
                    rec['_vector']=np.asarray(vectors[r['doc_id']],dtype=np.float32)
                    if len(image_checks)<2:image_checks.append((path,rec['_vector']))
                records.append(rec)
        for start in range(0,len(texts),16):
            matrix=encode(texts[start:start+16])
            for j,v in enumerate(matrix):records[text_positions[start+j]]['_vector']=v
        query=encode([q['question']])[0];errors=[]
        with torch.no_grad():
            for path,v in image_checks:
                with Image.open(path) as im:x=model.encode_image(preprocess(im).unsqueeze(0)).float()
                x=x/x.norm(dim=-1,keepdim=True)
                errors.append(float(np.abs(x.cpu().numpy()[0]-v).max()))
        assert all(e<2e-5 for e in errors)
        for r in records:
            vector=r.pop('_vector');vector=vector/np.linalg.norm(vector)
            r.update(score=float(query@vector),score_space=SPACE)
        records.sort(key=lambda r:(-r['score'],r['id']))
        packet=dict(question=q['question'],qid=q['qid'],case_n=case_n,batch=batch,index=q['index'],table=table,records=records)
        write(OUT/'packets'/f'P{case_n:02}.json',packet)
        result=adaptive_k(upstream,records,score_space=SPACE)
        write(OUT/'adaptive-k'/f'P{case_n:02}.json',result)
        prompt,data,files=query_packet(upstream,q['question'],table)
        write(OUT/'lancer-qg-ready'/f'P{case_n:02}.json',dict(prompt=prompt,payload=data,files=files))
        summary.append(dict(case_n=case_n,batch=batch,index=q['index'],candidates=len(records),
            candidate_sources=dict(Counter(r['library'] for r in records)),natural_k=result['natural_k'],selected=len(result['selected_ids']),
            selected_sources=dict(Counter(r['library'] for r in records if r['id'] in result['selected_ids'])),
            truncated_texts=sum(r.get('embedding_truncated',False) for r in records),query_truncated=truncated(q['question']),
            cached_image_max_error=max(errors,default=0),lancer_max_calls=1+2*len(records)))
        print(json.dumps(summary[-1]),flush=True)
    artifacts={str(p):sha(p) for p in OUT.rglob('*') if p.is_file()}
    write(OUT/'artifact-lock.json',dict(artifacts=artifacts,source_hashes=source_locks))
    write(OUT/'summary.json',dict(status='offline_adapters_prepared',cases=summary,real_llm_calls=0,
        support_labels_loaded=False,coverage_measured=False,new100_unchanged=True,
        limitation='CLIPtextwindow77tokens can truncate long evidence; all counts disclosed. No effectiveness conclusion from these label-blind adapter probes.'))


if __name__=='__main__':main()
