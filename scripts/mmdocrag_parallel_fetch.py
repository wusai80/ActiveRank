from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests,time,json,hashlib
R=Path('/home/ws/ActiveRank-mmdocrag-check-20261129');C=R/'archive-parts';C.mkdir(exist_ok=True)
N=2232606409;STEP=64*1024*1024
BASE='https://hf-mirror.com/datasets/MMDocIR/MMDocRAG/resolve/04b58dbc5c6c4955291124eed411b09114728061/images.zip'
def one(start):
 end=min(start+STEP,N)-1;p=C/str(start)
 if p.exists() and p.stat().st_size==end-start+1:return start
 for attempt in range(3):
  try:
   with requests.get(BASE+'?download=true&part='+str(start),headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,90)) as r:
    r.raise_for_status();assert r.status_code==206,(r.status_code,dict(r.headers));assert r.headers.get('Content-Range')==f'bytes {start}-{end}/{N}',r.headers.get('Content-Range')
    with p.with_suffix('.partial').open('wb') as f:
     for b in r.iter_content(1048576):f.write(b)
   assert p.with_suffix('.partial').stat().st_size==end-start+1;p.with_suffix('.partial').replace(p);return start
  except Exception as e:
   print('retry',start,attempt,str(e)[:160],flush=True)
   if attempt==2:raise
   time.sleep(2)
start=time.monotonic();done=0
with ThreadPoolExecutor(max_workers=6) as ex:
 for f in as_completed([ex.submit(one,s) for s in range(0,N,STEP)]):
  s=f.result();done+=min(STEP,N-s);print(json.dumps({'stage':'download','bytes_done':done,'bytes_total':N,'seconds':round(time.monotonic()-start)}),flush=True)
p=R/'verified-images.zip';h=hashlib.sha256()
with p.open('wb') as out:
 for s in range(0,N,STEP):
  with (C/str(s)).open('rb') as f:
   for b in iter(lambda:f.read(8388608),b''):out.write(b);h.update(b)
assert h.hexdigest()=='1485c3de5bf6b6ecf21d747db700a3e5f290215f7b70ffe8557e01bd71d883d6';print('Verified archive',h.hexdigest(),flush=True)
