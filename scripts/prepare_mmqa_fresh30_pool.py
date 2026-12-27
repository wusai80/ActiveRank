"""Assemble the already locked300 questions without inspecting support labels."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_mmqa_offline256 import records,entity_key
from mmqa_gpt_native_transport import sha,write

SAMPLE=ROOT/'outputs/mmqa-fresh30-sample-20261203'
BASE=ROOT/'outputs/mmqa-validation300-pool-20261130'
OUT=ROOT/'outputs/mmqa-fresh30-pool-20261203'
load=lambda p:json.loads(p.read_text())


def main():
    assert not OUT.exists()
    sample=load(SAMPLE/'sample-lock.json');qs=load(SAMPLE/'questions.json')
    assert sha(SAMPLE/'questions.json')==sample['questions_sha256']
    assert len(qs)==30 and [q['qid'] for q in qs]==sample['qids']
    frozen=load(ROOT/'outputs/mmqa-eight-gain-mechanisms-20261126/frozen-method-manifest.json')
    for p,h in frozen['hashes'].items():assert sha(ROOT/p)==h
    OUT.mkdir()
    for name in ('questions.json','inference-questions.json','sample-lock.json'):shutil.copyfile(SAMPLE/name,OUT/name)
    text={r['id']:r for r in load(BASE/'text-catalog.json')};image={r['id']:r for r in load(BASE/'image-catalog.json')}
    old_t,old_i=set(text),set(image)
    need_t={i for q in qs for i in q['metadata']['text_doc_ids']};need_i={i for q in qs for i in q['metadata']['image_doc_ids']}
    for d in records(ROOT/'data/mmqa/MMQA_texts.jsonl.gz'):
        if d['id'] in need_t and d['id'] not in text:
            text[d['id']]=dict(d,library='text',text=d['title']+'\n'+d['text'],entity_key=entity_key(d['title'],d['url']))
    for d in records(ROOT/'data/mmqa/MMQA_images.jsonl.gz'):
        if d['id'] in need_i:image.setdefault(d['id'],d)
    assert need_t<=text.keys() and need_i<=image.keys()
    write(OUT/'text-catalog.json',[text[i] for i in sorted(text)])
    write(OUT/'image-catalog.json',[image[i] for i in sorted(image)])
    tids={q['metadata']['table_id'] for q in qs}
    tables=[r for r in records(ROOT/'data/mmqa/MMQA_tables.jsonl.gz') if r['id'] in tids]
    assert {t['id'] for t in tables}==tids;write(OUT/'common-tables.json',tables)
    write(OUT/'protocol.json',dict(questions=30,budget=30,horizon=36,max_model_calls=210,max_attempts=210,
        initialization='Two fresh same-model initial calls on2+2; fixed-quota candidate feedback after8; four matched reader arms.',
        backend='GPT6astra/high, up to90 controller+120 reader calls; exact-only image dedup; no semantic retries.',
        failure='Keep all30. Original shared initial/static fallback; transport failure pauses; no semantic retries.',
        comparison='Candidate-feedback+stop with fixed initial quotas, equal15+15, initial fixed prefixes, raw GME Top30. B30/H36; same reader.',
        authorization='User approved fresh30 four-method selection+answer evaluation on20261203; at most210 fresh calls including readers.',
        training=False,parameter_tuning=False,new_support_labels_read=False))
    write(OUT/'preparation-lock.json',dict(hashes={p.name:sha(p) for p in OUT.glob('*.json')},
        source_sample_sha256=sha(SAMPLE/'sample-lock.json'),script_sha256=sha(Path(__file__)),support_labels_used=False))
    index=load(BASE/'zip-index.json');receipts=load(BASE/'image-receipts.json')['files'];plan={};unavailable={}
    for d in image.values():
        matches=[r for r in index['entries'].values() if r['filename'].endswith('/'+d['path'])]
        assert len(matches)==1
        if matches[0]['size']==0:
            unavailable[d['id']]=dict(reason='Official ZIP member is zero bytes',archive_member=matches[0]);continue
        dest=Path(receipts[d['id']]['path']) if d['id'] in receipts else OUT/'original-images'/(d['id']+Path(d['path']).suffix)
        plan[d['id']]=dict(path=d['path'],output_path=str(dest))
    write(OUT/'image-download-plan.json',plan);write(OUT/'zip-index.json',index)
    write(OUT/'asset-quality.json',dict(unavailable=unavailable,policy='Same original zero-byte assets excluded from every queue; no question replacements.'))
    names=['questions.json','text-catalog.json','image-catalog.json','common-tables.json','image-download-plan.json','asset-quality.json']
    write(OUT/'corpus-lock.json',dict(questions=30,text_count=len(text),image_count=len(image),hashes={n:sha(OUT/n) for n in names},support_labels_used=False))
    write(OUT/'preparation-summary.json',dict(questions=30,new_texts=len(text.keys()-old_t),new_images=len(image.keys()-old_i),
        total_texts=len(text),total_images=len(image),tables=len(tables),model_calls=0))
    print(json.dumps(load(OUT/'preparation-summary.json')))


if __name__=='__main__':main()
