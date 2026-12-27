"""Independent100 encoder-only adapter; pinned GME and native images. Counts parameterized; prior-score checks run when supplied."""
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
 tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d));tmp.replace(p)

def main(root):
 import numpy as np
 import torch,transformers
 from PIL import Image
 from huggingface_hub import snapshot_download
 load=lambda p:json.loads(p.read_text());proto=load(root/'protocol.json');ph=sha(root/'protocol.json')
 for name,h in proto['inputs'].items():assert sha(root/name)==h,name
 assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>10*1024**3
 torch.set_num_threads(4)
 model=Path(snapshot_download(proto['model'],revision=proto['revision'],cache_dir=proto['remote_model_cache'],local_files_only=True))
 weights={r['path']:r['lfs']['oid'] for r in load(root/'official-model-tree.json') if r['path'].endswith('.safetensors')}
 for name,h in weights.items():assert sha(model/name)==h
 spec=importlib.util.spec_from_file_location('pinned_gme',root/'gme_inference.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 gme=module.GmeQwen2VL(model_path=str(model),device='cuda',max_length=1800,local_files_only=True,trust_remote_code=False,attn_implementation='sdpa')
 docs=load(root/'documents.json');qs=load(root/'questions.json');assert len(qs)==proto['questions']
 long=[];max_tokens=0
 def length(text):
  return len(gme.processor.tokenizer(f'<|im_start|>system\n{gme.default_instruction}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>')['input_ids'])
 for key,d in docs.items():
  if d['library']=='text':
   n=length(d['content']);max_tokens=max(max_tokens,n)
   if n>1800:long.append(dict(document_key=key,tokens=n))
 for q in qs:assert length(q['question'])<=1800
 save(root/'length-audit.json',dict(max_text_tokens=max_tokens,truncated_unique_texts=long,max_length=1800))
 print(json.dumps(dict(stage='length_audit',max_tokens=max_tokens,truncated_texts=len(long))),flush=True)
 cache={};fresh=0;hits=0;start=time.monotonic();(root/'vector-cache').mkdir(exist_ok=True)
 def encode(text=None,image=None,query=False):
  nonlocal fresh,hits
  identity=['image',sha(image)] if image else ['text',text,query];key=hashlib.sha256(json.dumps(identity,ensure_ascii=False).encode()).hexdigest()
  if key in cache:return cache[key]
  f=root/'vector-cache'/f'{key}.npy'
  if f.exists():v=torch.from_numpy(np.load(f,allow_pickle=False));hits+=1
  else:
   if image:
    with Image.open(image) as im:v=gme.embed([None],[im.convert('RGB')],is_query=query)
   else:v=gme.embed([text],[None],is_query=query)
   v=torch.nn.functional.normalize(v.detach().float().cpu()[0],dim=0);tmp=f.with_suffix('.tmp.npy');np.save(tmp,v.numpy(),allow_pickle=False);tmp.replace(f);fresh+=1
  assert v.shape==(1536,) and torch.isfinite(v).all() and abs(float(v.norm())-1)<1e-5
  cache[key]=v;return v
 vectors={}
 for key,d in docs.items():
  vectors[key]=encode(text=d['content']) if d['library']=='text' else encode(image=root/d['image_path'])
  if len(vectors)%500==0:print(json.dumps(dict(stage='encoding',done=len(vectors),total=len(docs),fresh=fresh,cache_hits=hits,elapsed_seconds=time.monotonic()-start)),flush=True)
 old={q['qid']:q for q in load(root/'old-h36-scores.json')};max_error=0.;checks=0
 for q in qs:
  f=root/'terminal'/f"P{q['index']:03}.json"
  if f.exists():
   d=load(f);assert d['protocol_sha256']==ph and d['qid']==q['qid'];continue
  v=encode(text=q['question'],query=True);rows=[]
  for s,ids in q['candidates'].items():
   for i,did in enumerate(ids,1):rows.append(dict(id=('T' if s=='text' else 'I')+f'{i:02}',rank=i,doc_id=did,library=s,score=float(v@vectors[s+':'+did])))
  lookup={r['id']:r for r in rows};previous=old.get(q['qid'],{'scores':[]})['scores']
  for r in previous:
   assert lookup[r['id']]['doc_id']==r['doc_id'];err=abs(lookup[r['id']]['score']-r['score']);max_error=max(max_error,err);assert err<1e-5;checks+=1
  a={r['id'] for r in sorted(previous,key=lambda r:(-r['score'],r['id']))[:30]}
  b={r['id'] for r in sorted([r for r in rows if r['rank']<=36],key=lambda r:(-r['score'],r['id']))[:30]};assert not previous or a==b
  save(f,dict(qid=q['qid'],index=q['index'],scores=rows,protocol_sha256=ph))
  if q['index']%25==0:print(json.dumps(dict(stage='question_scored',index=q['index'],fresh=fresh)),flush=True)
 summary=dict(status='complete',questions=len(qs),documents=len(docs),new_unique_encodings=fresh,disk_cache_hits=hits,encoder_and_score_seconds=time.monotonic()-start,
  prior_h36_score_checks=checks,prior_h36_max_error=max_error,truncated_unique_texts=len(long),max_text_tokens=max_tokens,
  generation_calls=0,model=proto['model'],revision=proto['revision'],versions=dict(torch=torch.__version__,transformers=transformers.__version__),
  protocol_sha256=ph,runner_sha256=sha(Path(__file__)),terminal_hashes={f.name:sha(f) for f in (root/'terminal').glob('*.json')})
 save(root/'encoder-summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
 root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
 with (root/'runner.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main(root)
