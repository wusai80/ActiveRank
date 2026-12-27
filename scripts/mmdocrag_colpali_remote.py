"""Frozen native-crop ColPali retrieval. Only public images and queries are inputs."""
from pathlib import Path
import os,json,hashlib,importlib.util,importlib.metadata,time
ROOT=Path('/home/ws/ActiveRank-mmdocrag-check-20261129');ASSET=Path('/home/ws/ActiveRank-m3doc-20261116')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from PIL import Image

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(n,x):
 p=ROOT/n;p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def main():
 torch.set_num_threads(4)
 if torch.cuda.mem_get_info()[0]<19*1024**3:raise RuntimeError('Insufficient free GPU memory; do not disturb other jobs')
 spec=importlib.util.spec_from_file_location('frozen',ASSET/'upstream/colpali.py');up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up)
 inputs=json.loads((ROOT/'image-inputs.json').read_text());qs=json.loads((ROOT/'questions.json').read_text())
 config={'upstream_sha256':sha(ASSET/'upstream/colpali.py'),'backbone_revision':'30ab955d073de4a91dc5a288e8c97226647e3e5a','adapter_revision':'6e6cf48566f6fbb8eb429a4bf90f39006d703317','input_sha256':sha(ROOT/'image-inputs.json'),'questions_sha256':sha(ROOT/'questions.json'),'script_sha256':sha(Path(__file__)),'batch_size':4,'dtype':'bf16','images':'Released native crops, official ColPali preprocessing; no OCR/captions','gold_present':False,'training':False,'paid_calls':0,'gpu':torch.cuda.get_device_name(0),'packages':{n:importlib.metadata.version(n) for n in ['torch','transformers','colpali-engine','peft','Pillow']}}
 save('configuration.json',config);start=time.monotonic()
 model=up.ColPaliRetrievalModel(str(ASSET/'assets/backbone'),str(ASSET/'assets/adapter'),dtype=torch.bfloat16);model.model.to('cuda:0')
 qemb={}
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  # One query at a time avoids batch-dependent padded-query lengths.
  for q in qs:qemb[q['qid']]=model.encode_queries([q['question']],batch_size=1,to_cpu=False)[0]
  completed=0
  for d,rows in inputs.items():
   dqs=[q for q in qs if q['doc_name']==d];path=ROOT/'per-document'/f'{d}.json'
   if path.exists():
    old=json.loads(path.read_text());assert old['config']==config;completed+=len(rows);continue
   scores={q['qid']:[] for q in dqs}
   for i in range(0,len(rows),4):
    batch=rows[i:i+4];ims=[]
    for r in batch:
     p=ROOT/'images'/r['file'];assert sha(p)==r['sha256']
     with Image.open(p) as im:ims.append(im.convert('RGB'))
    dv=model.encode_images(ims,batch_size=4,to_cpu=False)
    sv=model.processor.score_multi_vector([qemb[q['qid']] for q in dqs],dv).float().cpu()
    assert torch.isfinite(sv).all()
    for qi,q in enumerate(dqs):scores[q['qid']].extend({'id':r['id'],'score':float(v)} for r,v in zip(batch,sv[qi]))
    for im in ims:im.close()
   result={q:sorted(v,key=lambda x:(-x['score'],x['id'])) for q,v in scores.items()}
   save('per-document/'+d+'.json',{'config':config,'rankings':result});completed+=len(rows)
   stat={'stage':'ranking','images_done':completed,'images_total':sum(len(v) for v in inputs.values()),'seconds':round(time.monotonic()-start,1),'last_document':d};save('status.json',stat);print(json.dumps(stat),flush=True)
  allr={}
  for d in inputs:allr.update(json.loads((ROOT/'per-document'/f'{d}.json').read_text())['rankings'])
  save('image-rankings.json',allr);save('completion.json',{'stage':'complete','images':completed,'questions':len(allr),'seconds':round(time.monotonic()-start,1),'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'rankings_sha256':sha(ROOT/'image-rankings.json'),'paid_llm_calls':0})
if __name__=='__main__':main()
