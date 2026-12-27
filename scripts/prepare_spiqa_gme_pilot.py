"""Reuse the official pinned GME encoder on the five public SPIQA pilot pools."""
from pathlib import Path
import json,hashlib,shutil,tarfile
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/spiqa-ease-pilot5-20261129'
OUT=ROOT/'outputs/spiqa-gme-pilot5-20261129'
PRIOR=ROOT/'outputs/mmqa-gme-baseline-input-pilot-20261127'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False);payload=OUT/'payload';payload.mkdir();(payload/'packets').mkdir();(payload/'images').mkdir()
 proto=load(RUN/'protocol.json');ranks=load(RUN/'pool/rankings.json');receipts=load(RUN/'pool/image-receipts.json')['files']
 cats={s:{r['id']:r for r in load(RUN/f'pool/{s}-catalog.json')} for s in ['text','image']}
 for q in proto['questions']:
  rows=[]
  for s,key in [('text','text'),('image','image_clip')]:
   for i,did in enumerate(ranks[q['qid']][key],1):
    r=dict(id=('T' if s=='text' else 'I')+f'{i:02d}',doc_id=did,library=s,rank=i,title=cats[s][did]['title'])
    if s=='text':r['content']=cats[s][did]['text']
    else:
     src=Path(receipts[did]['path']);assert sha(src)==receipts[did]['sha256'];dest=payload/'images'/f'{did}.png'
     if not dest.exists():shutil.copyfile(src,dest)
     r.update(image_path=str(dest.relative_to(payload)),image_sha256=sha(dest))
    rows.append(r)
  (payload/'packets'/f"P{q['index']:03}.json").write_text(json.dumps(dict(case_n=q['index'],qid=q['qid'],question=q['question'],records=rows)))
 for name in ['gme_inference.py','official-model-tree.json']:shutil.copyfile(PRIOR/name,payload/name)
 original=ROOT/'scripts/run_gme_validation100.py';s=original.read_text();assert s.count('assert len(packets)==100')==1
 (payload/'runner.py').write_text(s.replace('assert len(packets)==100',"assert len(packets)==protocol['questions']"))
 front=load(PRIOR/'frontend-contract.json')
 protocol=dict(model=front['encoder'],revision=front['revision'],questions=5,remote_model_cache='/home/ws/ActiveRank-gme-pilot-20261127/hf-cache',
  adaptation='Only change fixed packet-count assertion to protocol.questions. Official encoder, default instruction, native pixels, cosine, max_length1800, no text truncation unchanged.',
  original_runner_sha256=sha(original),inputs={str(p.relative_to(payload)):sha(p) for p in payload.rglob('*') if p.is_file()})
 (payload/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 with tarfile.open('/tmp/activerank-spiqa-gme-pilot5-20261129.tar.gz','w:gz') as tar:
  for p in payload.rglob('*'):
   if p.is_file():tar.add(p,arcname=str(p.relative_to(payload)))
 print('Prepared five label-free GME packets.')
if __name__=='__main__':main()
