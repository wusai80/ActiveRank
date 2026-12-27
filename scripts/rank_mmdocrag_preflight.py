"""Local native-pixel CLIP + BM25 full-document preflight; no generative model."""
from pathlib import Path
import json,hashlib,sys,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/mmdocrag-preflight-20261129'
sys.path.append('/tmp/activerank-spiqa-deps')
sys.path.insert(0,str(ROOT/'outputs/mmqa-aggregate30-pool-20261126/encoder-source'))
import numpy as np
import torch
from PIL import Image
from clip.model import build_model
from clip.clip import _transform,tokenize
from herb_fusion_v14 import BM25

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 assert (OUT/'audit20-lock.json').exists(),'Seal source audit before computing rankings'
 assert not (OUT/'rankings-lock.json').exists(),'Rankings already sealed'
 for n,h in json.loads((OUT/'candidate-lock.json').read_text()).items():assert sha(OUT/n)==h
 catalog=json.loads((OUT/'catalog.json').read_text());qs=json.loads((OUT/'inference-questions.json').read_text())
 weights=Path('/tmp/activerank-clip-ViT-B-32.pt');assert sha(weights)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
 save('ranking-protocol.json',{'text':'Existing BM25 k1=1.2,b=.75; original query, raw text only','image':'Official CLIP ViT-B/32 native pixels; original query, no OCR/caption/description embeddings','scope':'Full released layouts of the question-given document; no added distractors','gold_used_for_ranking':False,'source_lists':'All ranks retained for diagnostics; evaluate budgets10/20/30','no_training':True,'external_llm_calls':0,'checkpoint_sha256':sha(weights),'script_sha256':sha(Path(__file__))})
 torch.set_num_threads(4);model=build_model(torch.jit.load(str(weights),map_location='cpu').state_dict()).float().eval();pre=_transform(model.visual.input_resolution)
 images=[r for c in catalog.values() for r in c['image']];vectors={};start=time.monotonic()
 with torch.inference_mode():
  for i in range(0,len(images),16):
   batch=images[i:i+16];ts=[]
   for r in batch:
    p=ROOT/r['file'];assert sha(p)==r['sha256']
    with Image.open(p) as im:ts.append(pre(im))
   v=model.encode_image(torch.stack(ts));v/=v.norm(dim=-1,keepdim=True)
   vectors.update({r['id']:x for r,x in zip(batch,v.numpy())})
   if i%512==0:
    stat={'stage':'encoding_images','images':len(vectors),'total':len(images),'seconds':round(time.monotonic()-start,1)};save('status.json',stat);print(json.dumps(stat),flush=True)
  qv={};trunc=[]
  for i in range(0,len(qs),16):
   batch=qs[i:i+16]
   for q in batch:
    try:tokenize(q['question'],truncate=False)
    except RuntimeError:trunc.append(q['qid'])
   v=model.encode_text(tokenize([q['question'] for q in batch],truncate=True));v/=v.norm(dim=-1,keepdim=True)
   qv.update({q['qid']:x for q,x in zip(batch,v.numpy())})
 np.savez_compressed(OUT/'image-vectors.npz',ids=np.array(list(vectors)),vectors=np.stack(list(vectors.values())))
 models={d:BM25(c['text']) for d,c in catalog.items()};ranks={}
 for q in qs:
  c=catalog[q['doc_name']];scores=models[q['doc_name']].scores(q['question'])
  ranks[q['qid']]={'text':sorted([{'id':r['id'],'score':scores.get(r['id'],0)} for r in c['text']],key=lambda r:(-r['score'],r['id'])),
   'image':sorted([{'id':r['id'],'score':float(vectors[r['id']]@qv[q['qid']])} for r in c['image']],key=lambda r:(-r['score'],r['id']))}
 save('rankings.json',ranks);save('rankings-lock.json',{n:sha(OUT/n) for n in ['rankings.json','ranking-protocol.json','candidate-lock.json','audit20-lock.json']})
 save('status.json',{'stage':'complete','images_encoded':len(images),'questions_ranked':len(qs),'truncated_queries':trunc,'seconds':round(time.monotonic()-start,1),'external_llm_calls':0})
 print((OUT/'status.json').read_text(),flush=True)
if __name__=='__main__':main()
