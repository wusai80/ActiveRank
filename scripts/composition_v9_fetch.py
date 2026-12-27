#!/usr/bin/env python3
"""Bounded curl transport for the same pinned official ZIP image members."""
from concurrent.futures import ThreadPoolExecutor
import json,re,subprocess,tempfile,zipfile,zlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.fetch_images import RemoteZip
from activeprobe.data import sha256,image_path
from activeprobe.utility_measurement import write_new
OUT=ROOT/'outputs/composition-structure-v9-assets'
class CurlZip(RemoteZip):
 def read(self,size=-1):
  if size<0:size=self.size-self.position
  size=min(size,self.size-self.position)
  if not size:return b''
  start=self.position
  cache=getattr(self,'range_cache',None)
  if cache is not None and cache[0]<=start and start+size<=cache[0]+len(cache[1]):
   self.position+=size;return cache[1][start-cache[0]:start-cache[0]+size]
  fetch_size=min(max(size,65536),self.size-start);end=start+fetch_size-1
  if self.downloaded+fetch_size>self.max_bytes:raise ValueError('transfer cap')
  with tempfile.TemporaryDirectory(prefix='activerank-v9-http-') as folder:
   h=Path(folder)/'headers';b=Path(folder)/'body'
   result=subprocess.run(['curl','--location','--fail','--silent','--show-error','--retry','2','--retry-all-errors','--retry-delay','1','--connect-timeout','10','--max-time','30','--range',f'{start}-{end}','--dump-header',str(h),'--output',str(b),self.url+f'?range={start}-{end}'],capture_output=True,timeout=100)
   if result.returncode:raise RuntimeError('curl transfer failed, code '+str(result.returncode))
   headers=h.read_text();ranges=re.findall(r'(?im)^content-range:\s*(.*?)\s*$',headers)
   if not ranges or ranges[-1]!=f'bytes {start}-{end}/{self.size}':raise ValueError('invalid range response')
   data=b.read_bytes()
   if len(data)!=fetch_size:raise ValueError('incomplete range')
  self.position+=size;self.downloaded+=fetch_size;self.range_cache=(start,data);return data[:size]

def main():
 required=json.loads((OUT/'required-images.json').read_text());old=json.loads((ROOT/'outputs/evidence-sets-v8-assets/images.manifest.json').read_text())
 assert required['revision']==old['revision'];archive=old['archive'];revision=required['revision']
 assert sha256(ROOT/'outputs/composition-structure-v9/online-examples.json')==required['source_sha256']
 url=f'https://huggingface.co/datasets/MMDocIR/MMDocRAG/resolve/{revision}/images.zip'
 def worker(group):
  remote=CurlZip(url,archive['size'],max_bytes=32*1024*1024);files=[]
  with zipfile.ZipFile(remote) as z:
   for name in group:
    info=z.getinfo(name);assert info.file_size<=32*1024*1024
    p=image_path(ROOT/'data/mmdocrag',name);cached=p.exists();data=p.read_bytes() if cached else z.read(info)
    assert len(data)==info.file_size and zlib.crc32(data)==info.CRC
    if not cached:
     p.parent.mkdir(exist_ok=True,parents=True)
     with p.open('xb') as f:f.write(data)
    files.append({'path':name,'bytes':len(data),'crc32':info.CRC,'sha256':sha256(p),'cached':cached});print('verified',name,flush=True)
  return files,remote.downloaded
 with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(worker,[required['paths'][i::4] for i in range(4)]))
 files=sorted([f for rows,_ in results for f in rows],key=lambda f:f['path'])
 write_new(OUT/'images.manifest.json',{'revision':revision,'archive':archive,'archive_metadata_source':'outputs/evidence-sets-v8-assets/images.manifest.json','archive_metadata_source_sha256':sha256(ROOT/'outputs/evidence-sets-v8-assets/images.manifest.json'),'files':files,'transferred_bytes':sum(n for _,n in results),'source_sha256':required['source_sha256'],'fetch_source_sha256':sha256(Path(__file__)),'initial_transport':'urllib attempt terminated without images; initial curl attempt stopped on TLS error after 18 verified images; final transport uses 64KiB lookahead and up to 2 retries per range, 100s subprocess deadline; transferred_bytes excludes prior attempts/retry partial bytes','new_answer_model_calls':0})
 print('Verified',len(files),'images',flush=True)
if __name__=='__main__':main()
