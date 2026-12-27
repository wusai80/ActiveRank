#!/usr/bin/env python3
"""Fetch public pinned artifacts into temporary storage, verify Git blob hashes."""
from concurrent.futures import ThreadPoolExecutor
import base64,hashlib,json,subprocess,time
from pathlib import Path
BASE=Path('/private/tmp/activerank-feb4rag-v13-upstream')
REV='b0fe9e19eddac3586fd54d30aebbb5d3d0d72118'

def fetch(entry):
    name=entry['path'];p=BASE/name;p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        part=p.with_suffix(p.suffix+'.partial');start=time.monotonic()
        with part.open('wb') as f:
            r=subprocess.run(['gh','api',f'repos/ielab/FeB4RAG/contents/{name}?ref={REV}',
                '-H','Accept: application/vnd.github.raw+json'],stdout=f,stderr=subprocess.PIPE,timeout=240)
        if r.returncode:raise RuntimeError(name+': '+r.stderr.decode()[:200])
        part.rename(p)
    h=hashlib.sha1(('blob '+str(entry['size'])+'\0').encode());sha=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b);sha.update(b)
    if p.stat().st_size!=entry['size'] or h.hexdigest()!=entry['sha']:
        # The contents raw endpoint can return transformed UTF-8. Obtain exact
        # Git object bytes instead; retain the discrepant transport for audit.
        bad=p.with_suffix(p.suffix+'.unexpected');p.rename(bad)
        result=subprocess.run(['gh','api',f"repos/ielab/FeB4RAG/git/blobs/{entry['sha']}"],capture_output=True,check=True,timeout=240)
        blob=json.loads(result.stdout);assert blob['encoding']=='base64'
        content=base64.b64decode(blob['content']);p.write_bytes(content)
        h=hashlib.sha1(('blob '+str(len(content))+'\0').encode()+content);sha=hashlib.sha256(content)
    assert p.stat().st_size==entry['size'] and h.hexdigest()==entry['sha'],name+' release hash mismatch'
    print('verified',name,p.stat().st_size,flush=True)
    return {'path':name,'bytes':p.stat().st_size,'git_blob_sha1':h.hexdigest(),'sha256':sha.hexdigest(),'commit':REV}

def main():
    tree=json.loads((BASE/'tree.json').read_text())
    extra={'dataset/qrels/BEIR-QRELS-RM.txt','dataset/qrels/BEIR-QRELS-RS.txt',
           'dataset/response_generated/naive-fed/gpt4.jsonl','dataset/response_generated/best-fed/gpt4.jsonl'}
    entries=[x for x in tree['tree'] if x['type']=='blob' and
             (x['path'] in extra or x['path'].startswith('dataset/search_results/') and x['path'].endswith('.txt'))]
    with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,entries))
    (BASE/'download-manifest.json').write_text(json.dumps(records,indent=2))
    print('All',len(records),'pinned artifacts downloaded and verified.',flush=True)
if __name__=='__main__':main()
