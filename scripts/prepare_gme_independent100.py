"""Original GME inputs with old native image reuse, no gold or generated needs."""
import hashlib,io,json,shutil,tarfile
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
POOL=ROOT/'outputs/ease-independent100-pool-20261205'
OUT=ROOT/'outputs/ease-independent100-gme-20261205'
OLD=ROOT/'outputs/mmqa-gme-common400-h800-20261204/payload'
REMOTE_OLD='/home/ws/ActiveRank-gme-common400-h800-20261204'
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False);f.write('\n')
def main():
    assert not OUT.exists();payload=OUT/'payload';payload.mkdir(parents=True);(payload/'images').mkdir()
    cats={s:{r['id']:r for r in load(POOL/f'{s}-catalog.json')} for s in ['text','image']}
    qs=load(POOL/'inference-questions.json');ranks=load(POOL/'rankings.json');receipts=load(POOL/'image-receipts.json')['files'];old=load(OLD/'documents.json')
    docs={};questions=[];external={};new_images=0
    for q in qs:
        candidates={s:ranks[q['qid']][key][:800] for s,key in [('text','text'),('image','image_clip')]}
        questions.append(dict(**q,candidates=candidates))
        for s,ids in candidates.items():
            for did in ids:
                key=s+':'+did
                if key in docs:continue
                r=cats[s][did];d=dict(doc_id=did,library=s,title=r['title'])
                if s=='text':d['content']=r['text']
                elif key in old:
                    oldimg=old[key];remote=REMOTE_OLD+'/'+oldimg['image_path'];d.update(image_path=remote,image_sha256=oldimg['image_sha256']);external[remote]=oldimg['image_sha256']
                else:
                    raw=Path(receipts[did]['path']);assert sha(raw)==receipts[did]['sha256']
                    with Image.open(raw) as im:
                        rgba=ImageOps.exif_transpose(im).convert('RGBA');rgb=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB')
                        dest=payload/'images'/f'{did}.png';rgb.save(dest)
                    d.update(image_path=str(dest.relative_to(payload)),image_sha256=sha(dest));new_images+=1
                docs[key]=d
    old_receipts=load(ROOT/'outputs/mmqa-validation300-pool-20261130/image-receipts.json')['files']
    for key,d in docs.items():
        if d['library']=='image' and key in old:assert receipts[d['doc_id']]['sha256']==old_receipts[d['doc_id']]['sha256']
    save(payload/'documents.json',docs);save(payload/'questions.json',questions);save(payload/'old-h36-scores.json',[])
    for n in ['gme_inference.py','official-model-tree.json']:shutil.copyfile(OLD/n,payload/n)
    shutil.copyfile(ROOT/'scripts/run_gme_independent100.py',payload/'runner.py')
    prior=load(OLD/'protocol.json')
    proto={k:prior[k] for k in ['model','revision','remote_model_cache','truncation']}
    proto.update(questions=100,budget=30,guards=[800],query='Original question only, same frozen GME default instruction',
                 inputs={**external,**{str(f.relative_to(payload)):sha(f) for f in payload.rglob('*') if f.is_file()}},
                 cache_reuse='Same model, revision, weight hashes, canonical image bytes and cache-key algorithm as old400. No training or generation.')
    save(payload/'protocol.json',proto)
    archive=OUT/'payload.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for f in sorted(payload.rglob('*')):
            if f.is_file():t.add(f,arcname=str(f.relative_to(payload)))
    summary=dict(questions=100,documents=len(docs),reused_remote_images=len(external),new_images=new_images,archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),new_llm_calls=0)
    save(OUT/'preparation-summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
