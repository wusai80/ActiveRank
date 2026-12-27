"""Restore original assets and rank the frozen37-query confirmation corpus."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
OUT=ROOT/'outputs/mmqa-confirmation37-preparation-20261125'
BASE=ROOT/'outputs/mmqa-offline256-pool-20261125'


def load(p):return json.loads(p.read_text())
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def prepare():
    from prepare_mmqa_offline256 import sha
    for n,h in load(OUT/'preparation-lock.json')['hashes'].items():assert sha(OUT/n)==h
    index=load(BASE/'zip-index.json');receipts=load(BASE/'image-receipts.json')['files']
    plan={};unavailable={}
    for d in load(OUT/'image-catalog.json'):
        matches=[e for e in index['entries'].values() if e['filename'].endswith('/'+d['path'])]
        assert len(matches)==1
        if matches[0]['size']==0:
            unavailable[d['id']]=dict(reason='Official ZIP member is zero bytes',archive_member=matches[0]);continue
        dest=Path(receipts[d['id']]['path']) if d['id'] in receipts else OUT/'original-images'/(d['id']+Path(d['path']).suffix)
        plan[d['id']]=dict(path=d['path'],output_path=str(dest))
    write('image-download-plan.json',plan);write('zip-index.json',index)
    write('asset-quality.json',dict(unavailable=unavailable,policy='Same original empty image excluded from all queues. Keep every selected question; no substitutions.'))
    names=['questions.json','text-catalog.json','image-catalog.json','common-tables.json','image-download-plan.json','asset-quality.json']
    write('corpus-lock.json',dict(questions=37,text_count=len(load(OUT/'text-catalog.json')),image_count=len(load(OUT/'image-catalog.json')),
        hashes={n:sha(OUT/n) for n in names},support_labels_used=False,script_sha256=sha(Path(__file__))))
    print(json.dumps(dict(images=len(plan),cached=len(receipts),new=len(plan)-len(receipts))))


def fetch():
    import mmqa_fusion_v16 as m
    m.OUT=OUT
    m.fetch_images()


def rank():
    # Identical frozen scoring/encoder; only output/cache paths are changed.
    import rank_mmqa_confirmation37 as m
    m.OUT=OUT
    m.main()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fetch','rank']);a=p.parse_args()
    globals()[a.action]()
