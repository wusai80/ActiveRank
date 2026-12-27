#!/usr/bin/env python3
"""Recover exact public corpus text without changing frozen candidate identities."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,re,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.federated_fusion_v13_prepare import OUT,RAW,write,sha
SOURCES=['nfcorpus','arguana','scifact','fiqa','scidocs','trec-covid']
DEST=OUT/'public-text-recovery'

def fetch(source):
    line=next(x for x in (RAW/'beir-readme.md').read_text().splitlines() if '``'+source+'``' in x and '.zip)' in x)
    expected=re.findall(r'``([a-f0-9]{32})``',line)[0]
    url=re.search(r'\[Link\]\((https://[^)]+\.zip)\)',line).group(1)
    p=RAW/(source+'.zip')
    if not p.exists():
        partial=p.with_suffix('.zip.partial')
        r=subprocess.run(['curl','--fail','--location','--silent','--show-error','--connect-timeout','10','--max-time','180',url,'-o',str(partial)],capture_output=True)
        if r.returncode:return source,{'status':'failed','error':r.stderr.decode()[:300],'url':url},{}
        partial.rename(p)
    md5=hashlib.md5(p.read_bytes()).hexdigest()
    if md5!=expected:raise ValueError('official corpus checksum mismatch: '+source)
    packets=json.loads((OUT/'packets.json').read_text())
    wanted={c['docid'] for r in packets for c in r['candidates'] if c['source']==source};docs={}
    with zipfile.ZipFile(p) as z:
        with z.open(source+'/corpus.jsonl') as f:
            for line in f:
                r=json.loads(line);docid=str(r['_id'])
                if docid in wanted:
                    text=f"Title: {r['title']}\nText:{r['text']}\n" if 'title' in r else r['text']
                    docs[source+'::'+docid]=text
    print(source,'verified',len(docs),'/',len(wanted),'candidate texts',flush=True)
    return source,{'status':'ok','url':url,'bytes':p.stat().st_size,'md5':md5,'sha256':sha(p),'wanted':len(wanted),'found':len(docs)},docs

def main():
    DEST.mkdir(exist_ok=False)
    write(DEST/'config.json',{'sources':SOURCES,'selection_basis':'six directly downloadable corpora <=171k documents; no grade-based source selection',
        'candidate_pool_changed':False,'remaining_sources_retained':True,'readme_sha256':sha(RAW/'beir-readme.md')})
    shutil=__import__('shutil');shutil.copyfile(RAW/'beir-readme.md',DEST/'beir-readme.md')
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(fetch,SOURCES))
    metadata={};texts={}
    for source,meta,docs in results:metadata[source]=meta;texts.update(docs)
    packets=json.loads((OUT/'packets.json').read_text());mismatch=[];missing=[];count=0
    for p in packets:
        for c in p['candidates']:
            cid=c['id']
            if cid in texts:
                if c['text'] is not None and c['text']!=texts[cid]:
                    mismatch.append({'id':cid,'query_id':p['query_id'],'archive_sha256':hashlib.sha256(c['text'].encode()).hexdigest(),
                                     'corpus_sha256':hashlib.sha256(texts[cid].encode()).hexdigest()})
                    c['text']=None;c['text_provenance']={'status':'archive_corpus_disagreement'}
                else:
                    c['text']=texts[cid];c['text_provenance']={'source':'official_BEIR_corpus','zip_sha256':metadata[c['source']]['sha256']}
            if c['text'] is None:missing.append({'source':c['source'],'docid':c['docid'],'query_id':p['query_id']})
            else:count+=1
    write(DEST/'fetch-manifest.json',metadata);write(DEST/'packets.json',packets);write(DEST/'missing.json',missing)
    summary={'candidate_occurrences':12800,'available_text_occurrences':count,'complete_cases':sum(all(c['text'] is not None for c in p['candidates']) for p in packets),
      'archive_corpus_mismatches':mismatch,'remaining_by_source':dict(__import__('collections').Counter(c['source'] for c in missing)),
      'llm_ready':not missing,'llm_calls':0}
    write(DEST/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
