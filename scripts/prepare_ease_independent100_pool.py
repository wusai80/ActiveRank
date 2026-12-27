"""Adapt the frozen metadata-only corpus assembly to the sealed 100 questions."""
import json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from prepare_mmqa_offline256 import records,entity_key
from mmqa_gpt_native_transport import sha,write
SAMPLE=ROOT/'outputs/ease-independent100-freeze-20261205'
BASE=ROOT/'outputs/mmqa-validation300-pool-20261130'
OUT=ROOT/'outputs/ease-independent100-pool-20261205'
load=lambda p:json.loads(p.read_text())

def main():
    assert not OUT.exists()
    lock=load(SAMPLE/'sample-lock.json')
    for name,h in lock['files'].items():assert sha(SAMPLE/name)==h
    frozen=load(SAMPLE/'implementation-freeze.json')
    for path,h in frozen['files'].items():assert sha(ROOT/path)==h, path
    qs=load(SAMPLE/'sampling-metadata.json');assert len(qs)==100
    OUT.mkdir();write(OUT/'questions.json',qs)
    for n in ['sample-lock.json','inference-questions.json']:shutil.copy2(SAMPLE/n,OUT/n)
    cats={s:{r['id']:r for r in load(BASE/f'{s}-catalog.json')} for s in ['text','image']}
    old={s:set(c) for s,c in cats.items()}
    need={s:{i for q in qs for i in q['metadata'][s+'_doc_ids']} for s in cats}
    for d in records(ROOT/'data/mmqa/MMQA_texts.jsonl.gz'):
        if d['id'] in need['text'] and d['id'] not in cats['text']:
            cats['text'][d['id']]=dict(d,library='text',text=d['title']+'\n'+d['text'],entity_key=entity_key(d['title'],d['url']))
    for d in records(ROOT/'data/mmqa/MMQA_images.jsonl.gz'):
        if d['id'] in need['image']:cats['image'].setdefault(d['id'],d)
    for s,c in cats.items():
        assert need[s]<=c.keys();write(OUT/f'{s}-catalog.json',[c[k] for k in sorted(c)])
    tids={q['metadata']['table_id'] for q in qs}
    tables=[t for t in records(ROOT/'data/mmqa/MMQA_tables.jsonl.gz') if t['id'] in tids]
    assert {t['id'] for t in tables}==tids;write(OUT/'common-tables.json',tables)
    index=load(BASE/'zip-index.json');receipts=load(BASE/'image-receipts.json')['files']
    entries={v['filename'].split('/',1)[-1]:v for v in index['entries'].values()}
    plan={};unavailable={};cached=0
    for d in cats['image'].values():
        matches=[v for v in index['entries'].values() if v['filename'].endswith('/'+d['path'])];assert len(matches)==1
        if matches[0]['size']==0:
            unavailable[d['id']]=dict(reason='Official ZIP member is zero bytes',archive_member=matches[0]);continue
        existing=receipts.get(d['id']);dest=Path(existing['path']) if existing else OUT/'original-images'/(d['id']+Path(d['path']).suffix)
        cached+=dest.exists();plan[d['id']]=dict(path=d['path'],output_path=str(dest))
    write(OUT/'image-download-plan.json',plan);write(OUT/'zip-index.json',index)
    write(OUT/'asset-quality.json',dict(unavailable=unavailable,policy='Same original zero-byte assets excluded from all queues; retain all100 sampled questions'))
    write(OUT/'protocol.json',dict(questions=100,budget=30,horizon=800,llm_metadata_horizon=36,max_controller_calls=300,
        max_reader_calls=0,training=False,parameter_tuning=False,support_labels_used=False,
        authorization='User approved starting the frozen independent100 validation on20261205; coverage-only, shared initialization and one checkpoint feedback, no answer generation',
        setup='Same frozen metadata-corpus expansion procedure as fresh30; baseline shared corpus plus native metadata candidates of all100'))
    names=['questions.json','text-catalog.json','image-catalog.json','common-tables.json','image-download-plan.json','asset-quality.json']
    write(OUT/'corpus-lock.json',dict(questions=100,text_count=len(cats['text']),image_count=len(cats['image']),hashes={n:sha(OUT/n) for n in names},support_labels_used=False))
    write(OUT/'preparation-lock.json',dict(hashes={p.name:sha(p) for p in OUT.glob('*.json')},script_sha256=sha(__file__)))
    summary=dict(questions=100,total_texts=len(cats['text']),total_images=len(cats['image']),tables=len(tables),
                 new_texts=len(cats['text'].keys()-old['text']),new_images=len(cats['image'].keys()-old['image']),
                 cached_images=cached,images_to_fetch=len(plan)-cached,unavailable_images=len(unavailable),new_llm_calls=0)
    write(OUT/'preparation-summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
