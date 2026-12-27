"""Precompute frozen GME scores for rawH36; apply needs filters only later."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from mmqa_gpt_native_transport import sha,write
POOL=ROOT/'outputs/mmqa-old100-common400-pool-20261130'
OUT=ROOT/'outputs/mmqa-old100-common400-gme-20261130'
PRIOR=ROOT/'outputs/mmqa-gme-baseline-input-pilot-20261127'
load=lambda p:json.loads(p.read_text())


def main():
    assert not OUT.exists();OUT.mkdir();payload=OUT/'payload';payload.mkdir();(payload/'images').mkdir()
    qs=load(POOL/'inference-questions.json');ranks=load(POOL/'rankings.json')
    assert len(qs)==100
    assert sha(POOL/'rankings.json')==load(POOL/'rankings-lock.json')['rankings_sha256']
    cats={s:{r['id']:r for r in load(POOL/f'{s}-catalog.json')} for s in ('text','image')}
    receipts=load(POOL/'image-receipts.json')['files'];image_hashes={};sources={};unique_texts=set()
    for q in qs:
        records=[]
        for lib,key in [('text','text'),('image','image_clip')]:
            for i,did in enumerate(ranks[q['qid']][key][:36],1):
                r=dict(id=('T' if lib=='text' else 'I')+f'{i:02}',rank=i,doc_id=did,title=cats[lib][did]['title'],library=lib)
                if lib=='text':r['content']=cats[lib][did]['text'];unique_texts.add(did)
                else:
                    if did not in image_hashes:
                        raw=Path(receipts[did]['path']);assert sha(raw)==receipts[did]['sha256']
                        sources[str(raw)]=receipts[did]['sha256'];dest=payload/'images'/f'{did}.png'
                        with Image.open(raw) as im:
                            rgba=ImageOps.exif_transpose(im).convert('RGBA')
                            Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB').save(dest)
                        image_hashes[did]=sha(dest)
                    r.update(image_path=f'images/{did}.png',image_sha256=image_hashes[did])
                records.append(r)
        write(payload/'packets'/f"P{q['index']:03}.json",dict(case_n=q['index'],qid=q['qid'],question=q['question'],records=records))
        if q['index']%25==0:print(json.dumps(dict(prepared=q['index'],images=len(image_hashes))),flush=True)
    for name in ('gme_inference.py','official-model-tree.json'):shutil.copyfile(PRIOR/name,payload/name)
    shutil.copyfile(ROOT/'scripts/run_gme_validation100.py',payload/'runner.py')
    frontend=load(PRIOR/'frontend-contract.json')
    write(payload/'protocol.json',dict(model=frontend['encoder'],revision=frontend['revision'],questions=100,
        remote_model_cache='/home/ws/ActiveRank-gme-pilot-20261127/hf-cache',
        scope='Precomputequestion-only scores for originalrawH36; NOTfinalselections. Filter tosamefinaleligiblepool afterfrozenLLMneeds pass; never usegold.',
        vector_cache_reuse='Sameofficialmodel/code/settings as verified131run. Copypriorvectorcache intoisolateddirectory; no modeltraining or generatedfeedback.',
        inputs={str(p.relative_to(payload)):sha(p) for p in payload.rglob('*') if p.is_file()}))
    write(OUT/'source-lock.json',dict(hashes={str(p):sha(p) for p in [POOL/'rankings.json',POOL/'inference-questions.json',POOL/'image-receipts.json',PRIOR/'frontend-contract.json',Path(__file__)]},original_image_hashes=sources))
    archive=Path('/tmp/activerank-old100-common400-gme-20261130.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(payload.rglob('*')):
            if p.is_file():tar.add(p,arcname=str(p.relative_to(payload)))
    write(OUT/'preparation-summary.json',dict(questions=100,raw_candidate_appearances=7200,unique_text_ids=len(unique_texts),unique_images=len(image_hashes),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),labels_used=False,model_generation_calls=0))
    print(json.dumps(load(OUT/'preparation-summary.json')),flush=True)


if __name__=='__main__':main()
