"""Frozen question-only GME baseline: same400 queries, raw top800/source."""
import hashlib,io,json,shutil,tarfile
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mmqa-gme-common400-h800-20261204'
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
POOL=ROOT/'outputs/mmqa-validation300-pool-20261130'
PRIOR=ROOT/'outputs/mmqa-gme-baseline-input-pilot-20261127'
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x') as f:json.dump(d,f,ensure_ascii=False);f.write('\n')

def main():
 assert not OUT.exists();payload=OUT/'payload';payload.mkdir(parents=True);(payload/'images').mkdir()
 plans=[load(f) for f in sorted((RUN/'plans').glob('*.json'))];plans.sort(key=lambda x:x['index']);assert len(plans)==400
 ranks={stem:load(ROOT/f'outputs/mmqa-{stem}-pool-20261130/rankings.json') for stem in ['old100-common400','validation300']}
 cats={s:{r['id']:r for r in load(POOL/f'{s}-catalog.json')} for s in ['text','image']};receipts=load(POOL/'image-receipts.json')['files']
 known_hashes=load(ROOT/'outputs/mmqa-streaming-scan-limits400-20261204/canonical-image-hashes.json')
 docs={};questions=[];old_scores=[];pins={};originals={}
 for p in plans:
  ranked=ranks[p['cohort']][p['qid']];candidates={}
  for s,key in [('text','text'),('image','image_clip')]:
   candidates[s]=ranked[key][:800];assert len(candidates[s])==800
   for did in candidates[s]:
    doc_key=s+':'+did
    if doc_key in docs:continue
    doc=cats[s][did];d=dict(doc_id=did,library=s,title=doc['title'])
    if s=='text':d['content']=doc['text']
    else:
     dest=payload/'images'/f'{did}.png'
     existing=[ROOT/f'outputs/mmqa-{stem}-gme-20261130/payload/images/{did}.png' for stem in ['validation300','old100-common400']]
     src=next((f for f in existing if f.exists()),None)
     if src is not None:shutil.copyfile(src,dest)
     else:
      raw=Path(receipts[did]['path']);assert sha(raw)==receipts[did]['sha256'];originals[str(raw)]=receipts[did]['sha256']
      with Image.open(raw) as im:
       rgba=ImageOps.exif_transpose(im).convert('RGBA');Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB').save(dest)
     digest=sha(dest)
     if did in known_hashes:assert digest==known_hashes[did]
     d.update(image_path=f'images/{did}.png',image_sha256=digest)
    docs[doc_key]=d
  questions.append(dict(qid=p['qid'],index=p['index'],question=p['question'],candidates=candidates))
  oldpath=ROOT/f"outputs/mmqa-{p['cohort']}-gme-20261130/remote-results/terminal/P{p['source_index']:03}.json"
  old=load(oldpath);assert old['qid']==p['qid'];pins[str(oldpath)]=sha(oldpath);old_scores.append(dict(qid=p['qid'],index=p['index'],scores=old['scores']))
  if len(questions)%100==0:print(json.dumps(dict(prepared=len(questions),unique_documents=len(docs))),flush=True)
 save(payload/'documents.json',docs);save(payload/'questions.json',questions);save(payload/'old-h36-scores.json',old_scores)
 for name in ['gme_inference.py','official-model-tree.json']:shutil.copyfile(PRIOR/name,payload/name)
 shutil.copyfile(ROOT/'scripts/run_gme_common400_h800.py',payload/'runner.py')
 frontend=load(PRIOR/'frontend-contract.json')
 save(payload/'protocol.json',dict(model=frontend['encoder'],revision=frontend['revision'],questions=400,guards=[36,200,400,800],budget=30,
  remote_model_cache='/home/ws/ActiveRank-gme-pilot-20261127/hf-cache',
  query='Original question only, pinned default instruction, same encoder settings as old GME. No LLM requirements or shared table supplied to the encoder.',
  selection='Global raw unit-cosine Top30 total across both sources; no source normalization, quota, filtering or answer labels.',
  truncation='Keep official max_length1800/truncation=True. Report any new longer texts; never exclude candidates. HistoricalH36 should reproduce without truncation.',
  checks='Verify all input/weight hashes and cached vectors; check every oldH36 score within1e-5 and identical selected sets before final evaluation.',
  inputs={str(p.relative_to(payload)):sha(p) for p in payload.rglob('*') if p.is_file()}))
 for stem in ranks:
  f=ROOT/f'outputs/mmqa-{stem}-pool-20261130/rankings.json';pins[str(f)]=sha(f)
 pins.update({str(f):sha(f) for f in [Path(__file__),PRIOR/'frontend-contract.json',POOL/'text-catalog.json',POOL/'image-catalog.json',POOL/'image-receipts.json']})
 save(OUT/'source-lock.json',dict(hashes=pins,original_images=originals))
 archive=Path('/private/tmp/activerank-gme-common400-h800-20261204.tar.gz')
 with tarfile.open(archive,'w:gz') as tar:
  for f in sorted(payload.rglob('*')):
   if f.is_file():tar.add(f,arcname=str(f.relative_to(payload)))
 summary=dict(questions=400,candidate_appearances=640000,unique_texts=sum(d['library']=='text' for d in docs.values()),unique_images=sum(d['library']=='image' for d in docs.values()),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),new_generation_calls=0)
 save(OUT/'preparation-summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
