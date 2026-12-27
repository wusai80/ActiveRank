"""Frozen BM25 text + original native CLIP ViT-B/32 image ranking for SPIQA-C."""
from pathlib import Path
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.append('/tmp/activerank-spiqa-deps')
sys.path.insert(0,str(ROOT/'outputs/mmqa-aggregate30-pool-20261126/encoder-source'))
import numpy as np
import torch
from PIL import Image
from clip.model import build_model
from clip.clip import _transform,tokenize
BASE=ROOT/'outputs/spiqa-testc-preflight-20261129'
OUT=ROOT/'outputs/spiqa-testc-native-20261129'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
def main():
 OUT.mkdir(exist_ok=False)
 papers=json.loads((BASE/'paper-catalog.json').read_text());qs=json.loads((BASE/'inference-questions.json').read_text())
 images=[r for p in papers.values() for r in p['image']]
 weights=Path('/tmp/activerank-clip-ViT-B-32.pt');assert sha(weights)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
 save('protocol.json',dict(checkpoint_sha256=sha(weights),model='Official CLIP ViT-B/32',device='cpu',dtype='float32',
  questions=493,image_count=len(images),per_source_horizon=36,scope='within question-given paper',
  text='Reuse locked original-query BM25 rankings',image='Native pixels, official preprocessing; no caption embedding',
  gold_read_for_ranking=False,llm_calls=0,script_sha256=sha(Path(__file__))))
 torch.set_num_threads(4)
 model=build_model(torch.jit.load(str(weights),map_location='cpu').state_dict()).float().eval();pre=_transform(model.visual.input_resolution)
 vectors={};start=time.monotonic()
 with torch.inference_mode():
  for i in range(0,len(images),16):
   batch=images[i:i+16];tensors=[]
   for r in batch:
    ip=ROOT/r['file'];assert sha(ip)==r['sha256']
    with Image.open(ip) as im:tensors.append(pre(im))
   v=model.encode_image(torch.stack(tensors));v/=v.norm(dim=-1,keepdim=True)
   vectors.update({r['id']:x.tolist() for r,x in zip(batch,v.numpy())})
   if i%160==0:
    progress=dict(images_encoded=len(vectors),total=len(images),seconds=round(time.monotonic()-start,2));save('status.json',progress);print(json.dumps(progress),flush=True)
  qv={};truncated=[]
  for i in range(0,len(qs),16):
   batch=qs[i:i+16]
   for q in batch:
    try:tokenize(q['question'],truncate=False)
    except RuntimeError:truncated.append(q['qid'])
   v=model.encode_text(tokenize([q['question'] for q in batch],truncate=True));v/=v.norm(dim=-1,keepdim=True)
   qv.update({q['qid']:x for q,x in zip(batch,v.numpy())})
 ranks=json.loads((BASE/'lexical-rankings.json').read_text())
 for q in qs:
  rows=papers[q['paper_id']]['image']
  scored=[dict(id=r['id'],score=float(np.array(vectors[r['id']])@qv[q['qid']])) for r in rows]
  ranks[q['qid']]['image']=sorted(scored,key=lambda r:(-r['score'],r['id']))[:36]
 save('rankings.json',ranks);save('image-embeddings.json',dict(image_ids=list(vectors),image_embeddings=list(vectors.values()),checkpoint_sha256=sha(weights)))
 save('rankings-lock.json',{n:sha(OUT/n) for n in ['rankings.json','image-embeddings.json','protocol.json']})
 save('status.json',dict(stage='complete',images_encoded=len(images),questions_ranked=len(qs),truncated_queries=truncated,seconds=time.monotonic()-start,llm_calls=0))
 print(json.dumps(json.loads((OUT/'status.json').read_text())),flush=True)
if __name__=='__main__':main()
