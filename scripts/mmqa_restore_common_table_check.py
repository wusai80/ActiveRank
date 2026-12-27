"""Targeted diagnostic: restore omitted native common table, change nothing else."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import mmqa_shared_signal_baseline as shared
e=shared.e
ROOT=e.ROOT
OUT=ROOT/'outputs/mmqa-common-table-diagnostic-20261118'
WORK=Path('/private/tmp/activerank-mmqa-common-table-diagnostic-20261118')
BASE=ROOT/'outputs/mmqa-budget6-other-groups-20261118'
BASE_WORK=Path('/private/tmp/activerank-mmqa-budget6-other-groups-20261118')
GOLD=ROOT/'outputs/mmqa-gold-support-reader-20261118'
GOLD_WORK=Path('/private/tmp/activerank-mmqa-gold-support-reader-20261118')
ORIGINAL=ROOT/'outputs/mmqa-fusion-v16'
QIDS=['a017d0e2dd795d857d74f4117e725b4c','bba1f5d985e572e8b28fa89ce4eba0bd','f7739df52f119fe84b28397227f758b7','c74dd894346bf5f67c12380dbfe635ea','7adcb26fda18602af51a8b9f2061f94f']
save=shared.save


def bind():
    e.OUT=OUT;e.WORK=WORK;e.save=save;e.transport.OUT=OUT
    sys.path.insert(0,str(shared.WHEEL))


def table_record(t):
    content='\n'.join([t['title'],t['table_name'],' | '.join(t['header'])]+[' | '.join(row) for row in t['rows']])
    return {'id':'C01','library':'table','title':t['title'],'content':content}


def prepare():
    assert not OUT.exists();bind();seal=e.load(ORIGINAL/'delivery-seal.json')['artifact_files']
    rows=e.load(BASE/'evaluation/results.json');gold=e.load(GOLD/'results.json')['rows'];jobs=[];labels={};inputs=[]
    for qid in QIDS:
        if qid==QIDS[-1]:
            r=next(r for r in gold if r['qid']==qid);old_root=GOLD;old_work=GOLD_WORK;old_job=r['job_id']
        else:
            r=next(r for r in rows if r['qid']==qid and r['arm']=='llm_with_prior');old_root=BASE;old_work=BASE_WORK;old_job=r['reader_call']
        old_receipt=e.load(old_root/'calls'/old_job/'validated.json');assert old_receipt['response']['answers']==[]
        old_payload_path=old_root/'inputs'/f'{old_job}.json'
        old_payload=e.load(old_payload_path);payload=copy.deepcopy(old_payload)
        request_path=ORIGINAL/'requests'/f'{qid}.json';label_path=ORIGINAL/'labels'/f'{qid}.json'
        for p in [request_path,label_path]:assert e.sha(p)==seal[str(p.relative_to(ROOT))]
        original=e.load(request_path);assert original['question']==payload['question']
        table=original['common_table'];payload['documents'].append(table_record(table))
        assert all(d['id']!='C01' for d in old_payload['documents']+old_payload['images'])
        files={im['file']:str(old_work/old_job/im['file']) for im in payload['images']}
        job=hashlib.sha256(('restore-common-table-v1:'+qid).encode()).hexdigest()[:20]
        e.packet(job,payload,files)
        assert all(e.sha(WORK/job/name)==e.sha(path) for name,path in files.items())
        labels[qid]=e.load(label_path)
        jobs.append({'qid':qid,'job_id':job,'old_root':str(old_root),'old_work':str(old_work),'old_call':old_job,
            'common_table_id':table['id'],'original_selected_records':len(old_payload['documents'])+len(old_payload['images']),
            'new_total_records':len(payload['documents'])+len(payload['images'])})
        inputs.extend([request_path,label_path,old_payload_path,old_root/'calls'/old_job/'validated.json'])
    save(OUT/'jobs.json',jobs);save(OUT/'labels-audit-only.json',labels)
    protocol={'model':e.transport.MODEL,'reader_prompt':e.READER,'max_new_calls':5,
        'scope':'Five purpose-selected exposed failure cases used to diagnose an omitted task input. Not an unbiased efficacy estimate or a valid continuation of the old budget comparison.',
        'intervention':'Copy exact earlier failed reader payload and PNGs. Append only the native common table from the sealed original request, serialized without edits or selected rows as C01. Question, old document IDs/order/content, PNGs, model and reader prompt unchanged.',
        'data_provenance':'Original mmqa_fusion_v16.py uses metadata.table_id to supply common_table independently of supporting_context. Supporting-context ID coverage did not check this required common input.',
        'cases':'Four B6 other-group LLM failures with support coverage, plus one of the earlier gold-support-only tram cases. All previous answers empty. No replacement or retries based on outcomes.',
        'budget':'Explicit diagnostic adds one shared background table to unchanged candidate context (6->7 records for four cases,2->3 for one). No claim of improvement at unchanged total input size; no source quotas modified.',
        'limits':['A single new reader per altered context cannot eliminate stochastic effects.','Restoring common task input is not evidence that the LLM allocator wins.','Old selector forecasts and need notes also omitted this table and may need regeneration before fair reruns.','No answer labels, support tags, explanatory hints, patched questions or model outputs supplied.'],
        'inputs':{str(p):e.sha(p) for p in inputs+[ORIGINAL/'delivery-seal.json',shared.WHEEL]},
        'code':{str(p):e.sha(p) for p in [Path(__file__).resolve(),Path(e.__file__),Path(e.transport.__file__),ROOT/'scripts/mmqa_fusion_v16.py']}}
    save(OUT/'protocol.json',protocol);save(OUT/'prepared-manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'prepared':True,'calls':5,'changed_field':'appended original common table only'}),flush=True)


def run():
    bind();e.verify();jobs=e.load(OUT/'jobs.json')
    def call(j):
        e.verify_workspace(j['job_id']);e.transport.call(j['job_id'],WORK/j['job_id'],e.READER,True);e.verify_workspace(j['job_id'])
    e.batch(jobs,call);e.verify()
    labels=e.load(OUT/'labels-audit-only.json');refs={q:[[str(a['answer']) for a in l['answers']]] for q,l in labels.items()}
    pred={j['qid']:e.load(OUT/'calls'/j['job_id']/'validated.json')['response']['answers'] for j in jobs}
    aggregate,scores=e.metric_functions()['evaluate_predictions'](pred,refs)
    result={'new_calls':5,'before_abstentions':5,'after_exact_correct':int(sum(s['list_em']==1 for s in scores.values())),
        'metrics':aggregate,'rows':[dict(j,answers=pred[j['qid']],scores=scores[j['qid']]) for j in jobs]}
    save(OUT/'results.json',result)
    for j in jobs:
        payload=e.load(WORK/j['job_id']/'input.json');old=e.load(Path(j['old_root'])/'inputs'/f"{j['old_call']}.json")
        assert payload['documents'][-1]==table_record(e.load(ORIGINAL/'requests'/f"{j['qid']}.json")['common_table'])
        payload['documents'].pop();assert payload==old
        path=OUT/'calls'/j['job_id']/'stdout.jsonl';lines=set();total=None
        for line in path.read_text().splitlines():
            ev=json.loads(line)
            if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
            r=ev['tool_call'].get('readToolCall',{})
            if r.get('args',{}).get('path','').endswith('input.json'):
                s=r['result']['success'];total=s['totalLines'];rr=s['readRange'];lines.update(range(rr['startLine'],rr['endLine']+1))
        assert total and set(range(1,total+1))<=lines
    save(OUT/'execution-audit.json',{'cases':5,'only_native_table_added':True,'all_prior_records_and_pixels_unchanged':True,
        'same_reader_prompt':True,'full_input_reads_verified':5,'no_answer_labels_or_explanatory_hints_in_payload':True})
    save(OUT/'manifest.json',{str(p.relative_to(OUT)):e.sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(shared.parent.native(result)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);globals()[p.parse_args().command]()
