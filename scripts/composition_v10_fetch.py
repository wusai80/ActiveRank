#!/usr/bin/env python3
"""Fetch every frozen v10 image from the pinned official ZIP; verify CRC and SHA."""
from concurrent.futures import ThreadPoolExecutor
import json,sys,zipfile,zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.data import sha256
from activeprobe.utility_measurement import write_new
from scripts.composition_v9_fetch import CurlZip
OUT=ROOT/'outputs/composition-prevalence-v10'
ASSETS=ROOT/'outputs/composition-prevalence-v10-assets'
def main():
 for p,h in json.loads((OUT/'preparation-lock.json').read_text()).items():assert sha256(OUT/p)==h,p
 cases=json.loads((OUT/'cases.json').read_text());paths=sorted({s['img_path'] for c in cases for s in c['sources'] if 'img_path' in s})
 oldpath=ROOT/'outputs/evidence-sets-v8-assets/images.manifest.json';old=json.loads(oldpath.read_text());revision=old['revision'];size=old['archive']['size']
 ASSETS.mkdir(exist_ok=True);url=f'https://huggingface.co/datasets/MMDocIR/MMDocRAG/resolve/{revision}/images.zip'
 def worker(group):
  remote=CurlZip(url,size,max_bytes=64*1024*1024);files=[]
  with zipfile.ZipFile(remote) as z:
   for name in group:
    info=z.getinfo(name);assert info.file_size<32*1024*1024
    p=ASSETS/name;p.parent.mkdir(exist_ok=True,parents=True);blob=p.read_bytes() if p.exists() else z.read(info)
    assert len(blob)==info.file_size and zlib.crc32(blob)==info.CRC,name
    if not p.exists():p.write_bytes(blob)
    files.append({'path':name,'bytes':len(blob),'crc32':info.CRC,'sha256':sha256(p)})
  return files,remote.downloaded
 with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(worker,[paths[i::4] for i in range(4)]))
 write_new(ASSETS/'images.manifest.json',{'revision':revision,'archive':old['archive'],'archive_metadata_source_sha256':sha256(oldpath),'cases_sha256':sha256(OUT/'cases.json'),'files':sorted([f for rows,_ in results for f in rows],key=lambda f:f['path']),'transferred_bytes':sum(n for _,n in results),'fetch_script_sha256':sha256(Path(__file__))})
 print('Verified',len(paths),'original images')
if __name__=='__main__':main()
