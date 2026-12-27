"""Two targeted official-support-only reader diagnostics; no selector changes."""
import argparse
import hashlib
import json
from pathlib import Path
import mmqa_single_probe as e

OUT=e.ROOT/'outputs/mmqa-gold-support-reader-20261118'
WORK=Path('/private/tmp/activerank-mmqa-gold-support-reader-20261118')
PARENT=e.ROOT/'outputs/mmqa-need-signal-selector-20261117'
LABELS=e.ROOT/'outputs/mmqa-fusion-v16'
QIDS=['7adcb26fda18602af51a8b9f2061f94f','90acd780afb2f818d93001d0bbd39951']


def bind():e.OUT=OUT;e.WORK=WORK;e.transport.OUT=OUT


def prepare():
    assert not OUT.exists();bind()
    seal=e.load(LABELS/'delivery-seal.json')['artifact_files']
    parent_seal=e.load(PARENT/'delivery-manifest.json')
    for name in ['protocol.json','evaluation/results.json']:
        assert e.sha(PARENT/name)==parent_seal[name]
    previous=e.load(PARENT/'evaluation/results.json')
    questions={q['qid']:q['question'] for q in e.load(PARENT/'protocol.json')['questions']}
    texts={d['id']:d for d in e.load(e.CATALOG) if d['library']=='text'}
    images={d['id']:d for d in e.load(e.ASSETS/'image-catalog.json')}
    receipts=e.load(e.ASSETS/'image-receipts.json')['files']
    jobs=[];audit=[];input_files=[PARENT/'delivery-manifest.json',LABELS/'delivery-seal.json',e.CATALOG,e.ASSETS/'image-catalog.json',e.ASSETS/'image-receipts.json']
    for qid in QIDS:
        lp=LABELS/'labels'/f'{qid}.json';assert e.sha(lp)==seal[str(lp.relative_to(e.ROOT))]
        input_files.append(lp);label=e.load(lp)
        assert label['raw_support_entries']==len(label['support_ids'])==2
        ds=sorted(label['support_ids'],key=lambda s:(s.split(':')[0]!='text',s))
        payload={'question':questions[qid],'documents':[],'images':[]};files={}
        prior=next(r for r in previous if r['qid']==qid and r['arm']=='notes_plus_matches')
        assert {s.split(':')[1] for s in ds}<=set(prior['selected_doc_ids'])
        old=e.load(PARENT/'inputs'/f"{prior['reader_call']}.json")
        for i,s in enumerate(ds,1):
            lib,did=s.split(':');local=f'E{i:02d}'
            if lib=='text':
                d=texts[did];payload['documents'].append({'id':local,'library':lib,'title':d['title'],'content':d['text']})
                assert any(d['text']==o['content'] and d['title']==o['title'] for o in old['documents'])
            else:
                d=images[did];r=receipts[did];assert e.sha(r['path'])==r['sha256']
                files[local+'.png']=r['path'];input_files.append(Path(r['path']))
                payload['images'].append({'id':local,'library':lib,'title':d['title'],'file':local+'.png'})
        job=hashlib.sha256(('official-support-reader-v1:'+qid).encode()).hexdigest()[:20]
        e.packet(job,payload,files)
        jobs.append({'qid':qid,'job_id':job})
        audit.append({'qid':qid,'support_ids':ds,'answers_audit_only':label['answers'],
            'previous_reader_call':prior['reader_call'],'previous_answers':prior['answers'],
            'previous_raw_reader_records':prior['reader_records'],'new_reader_records':2})
    e.save(OUT/'jobs.json',jobs);e.save(OUT/'labels-audit-only.json',audit)
    protocol={'model':e.transport.MODEL,'reader_prompt':e.READER,'questions':[{'qid':q,'question':questions[q]} for q in QIDS],
        'scope':'Only two exposed near-paraphrases whose annotation coverage improved without answer improvement. One connected support group; targeted diagnostic, not a new efficacy benchmark.',
        'intervention':'Exactly all official support records, one native text and one original image per query. Same frozen reader prompt/model, new isolated session. No notes, scores, answer, gold/support labels or selection rationale in model packets.',
        'selection':'Offline official support IDs used to select records; this is an oracle diagnostic, not a deployable retrieval policy. Source metadata titles remain as in the prior reader.',
        'comparison':'Both complete support sets were already subsets of prior8-record matched-signal contexts. Removes distractors/duplicate text; does NOT add missing support records.',
        'data_recovery':'Original temporary DEV gzip is unavailable. Verify exact persisted support IDs and answers against the existing mmqa-fusion-v16 delivery seal; use existing full-text catalog and hash-verified image originals. Do not reconstruct from conversation memory.',
        'max_new_calls':2,'repeats':1,'retry':'No automatic retry or repeated inference. Stop on any failed call.','limits':['Two near-paraphrases, one group.','If both fail, gold-only context is insufficient for this model/prompt measurement; this alone does not distinguish semantic incompleteness, reader conservatism, model error or dataset error.','No altered prompt, query simplification, answer aliases or repaired evidence.'],
        'inputs':{str(p):e.sha(p) for p in input_files},
        'code':{str(p):e.sha(p) for p in [Path(__file__).resolve(),Path(e.__file__),Path(e.transport.__file__),e.ROOT/'scripts/m3doc_grok_evaluate.py']}}
    e.save(OUT/'protocol.json',protocol)
    e.save(OUT/'prepared-manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared':True,'new_calls':2,'records_per_query':2}),flush=True)


def run():
    bind();e.verify();jobs=e.load(OUT/'jobs.json')
    def call(j):
        e.verify_workspace(j['job_id'])
        e.transport.call(j['job_id'],WORK/j['job_id'],e.READER,reader=True)
        e.verify_workspace(j['job_id'])
    e.batch(jobs,call);e.verify()
    labels=e.load(OUT/'labels-audit-only.json');refs={q['qid']:[[str(x['answer']) for x in q['answers_audit_only']]] for q in labels}
    receipts={j['qid']:e.load(OUT/'calls'/j['job_id']/'validated.json') for j in jobs}
    predictions={q:r['response']['answers'] for q,r in receipts.items()}
    aggregate,scores=e.metric_functions()['evaluate_predictions'](predictions,refs)
    result={'n':2,'independent_support_groups':1,'new_calls':2,'reader_records_per_query':2,
        'metrics':{k:float(v) for k,v in aggregate.items()},
        'rows':[{'qid':j['qid'],'job_id':j['job_id'],'response':receipts[j['qid']]['response'],
                 'scores':{k:float(v) for k,v in scores[j['qid']].items()}} for j in jobs]}
    e.save(OUT/'results.json',result)
    for j in jobs:
        path=OUT/'calls'/j['job_id']/'stdout.jsonl';lines=set();total=None
        for line in path.read_text().splitlines():
            ev=json.loads(line)
            if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
            read=ev['tool_call'].get('readToolCall',{})
            if read.get('args',{}).get('path','').endswith('input.json'):
                s=read['result']['success'];total=s['totalLines'];rr=s['readRange'];lines.update(range(rr['startLine'],rr['endLine']+1))
        assert total and set(range(1,total+1))<=lines
        assert e.transport.validate_trace(path,WORK/j['job_id'],True)['response']==receipts[j['qid']]['response']
    e.save(OUT/'execution-audit.json',{'new_calls':2,'full_input_reads_verified':2,'all_images_opened':True,'frozen_reader_prompt_unchanged':True,'no_answer_or_support_labels_in_payload':True})
    e.save(OUT/'manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);globals()[p.parse_args().command]()
