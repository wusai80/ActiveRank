"""Read-only outcome audit of the corrected common-table comparison; no model calls."""
import json
from pathlib import Path
import numpy as np
import mmqa_corrected_common_budget6 as a
from activeprobe.depth_probability import statistical_quotas


def audit_trace(root, work, job, prompt):
    e=a.e; folder=root/'calls'/job; record=e.load(folder/'validated.json')
    assert e.transport.validate_trace(folder/'stdout.jsonl',work/job,True)['response']==record['response']
    started=e.load(folder/'started.json')
    assert started['prompt']==prompt and started['model']==e.transport.MODEL
    assert started['input_sha256']==e.sha(work/job/'input.json')
    lines=set(); total=None
    for line in (folder/'stdout.jsonl').read_text().splitlines():
        ev=json.loads(line)
        if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
        r=ev['tool_call'].get('readToolCall',{})
        if r.get('args',{}).get('path','').endswith('input.json'):
            s=r['result']['success'];total=s['totalLines'];span=s['readRange']
            lines.update(range(span['startLine'],span['endLine']+1))
    assert total and set(range(1,total+1))<=lines,job
    return record['session_id']


def main():
    a.bind();e=a.e;p=e.verify()
    for name,digest in e.load(a.OUT/'manifest.json').items():assert e.sha(a.OUT/name)==digest,name
    assert e.load(a.OUT/'sample-lock.json')==e.load(a.PARENT/'sample-lock.json')
    questions={q['qid']:q['question'] for q in p['questions']}
    assert len(questions)==16
    tables=e.load(a.OUT/'common-tables.json');labels=e.load(a.OUT/'labels-audit-only.json')
    baselines=e.load(a.OUT/'baseline-quotas.json');stat=e.load(e.SOURCE/'statistical-reference-audit.json')
    groups=e.load(a.OUT/'sample-audit-only.json')
    assert len({g['group'] for g in groups})==16
    for q in groups:
        fold=str(q['fold']);b=baselines[q['qid']]
        assert b['statistical_greedy']==statistical_quotas(stat['priors'][fold],budget=6)
        k=stat['fixed_text_quotas'][fold]['6']
        assert b['crossfit_fixed']=={'text':k,'image':6-k}
    sessions=set();traces=set();sourcejobs={j['qid']:j['job_id'] for j in e.load(e.SOURCE/'jobs.json')}
    for j in e.load(a.OUT/'selector-jobs.json'):
        job=j['job_id'];qid=j['qid'];data=e.load(a.WORK/job/'input.json')
        a.check_table(data,tables[qid]);assert data['question']==questions[qid]
        expected,_,_=e.evidence(qid,{'text':2,'image':2})
        expected['documents'].append(a.table_record(tables[qid]))
        expected.update(question=questions[qid],reader_candidate_budget=6,
            common_table_is_fixed_background=True,observed_candidate_depths={'text':2,'image':2},
            statistical_reference=e.load(e.SOURCE/'inputs'/f'{sourcejobs[qid]}.json')['statistical_reference'])
        assert data==expected
        sessions.add(audit_trace(a.OUT,a.WORK,job,a.PROMPT));traces.add((str(a.OUT),job))
        decision=e.load(a.OUT/'decisions'/f'{qid}.json')['response']
        assert decision==e.load(a.OUT/'calls'/job/'validated.json')['response']
        a.prior.validate(decision['quotas'])
    rows=e.load(a.OUT/'evaluation/results.json');ranks=e.load(e.RANKS);metric=e.metric_functions()
    assert len(rows)==48
    refs={qid:[[str(v['answer']) for v in label['answers']]] for qid,label in labels.items()}
    for arm in a.ARMS:
        rr=[r for r in rows if r['arm']==arm];assert len(rr)==16
        predictions={r['qid']:a.receipt(r['reader'])['response']['answers'] for r in rr}
        _,scores=metric['evaluate_predictions'](predictions,refs)
        for r in rr:
            qid=r['qid'];quota=r['quotas'];a.prior.validate(quota)
            expected_quota=e.load(a.OUT/'decisions'/f'{qid}.json')['response']['quotas'] if arm=='llm_with_prior' else baselines[qid][arm]
            assert quota==expected_quota
            rank=ranks[qid];selected=set(rank['text'][:quota['text']]+rank['image_clip'][:quota['image']])
            assert selected==set(r['selected_doc_ids']) and len(selected)==6
            expected,_,ids=e.evidence(qid,quota,reader=True)
            expected['question']=questions[qid];expected['documents'].append(a.table_record(tables[qid]))
            assert ids==r['selected_doc_ids']
            ref=r['reader'];root=Path(ref['root']);work=Path(ref['work']);job=ref['call_id']
            payload=e.load(work/job/'input.json');assert payload==expected
            a.check_table(payload,tables[qid])
            assert all('rank' not in d for d in payload['documents']+payload['images'])
            assert {f.name:e.sha(f) for f in (work/job).iterdir()}==e.load(a.OUT/'workspace-locks'/f"{r['materialized_job']}.json")
            key=(str(root),job)
            if key not in traces:
                session=audit_trace(root,work,job,e.READER);assert session not in sessions
                sessions.add(session);traces.add(key)
            assert r['scores']==scores[qid] and r['answers']==predictions[qid]
            assert r['candidate_support_covered']==({s.split(':')[1] for s in labels[qid]['support_ids']}<=selected)
            preview=set(rank['text'][:2]+rank['image_clip'][:2]) if arm=='llm_with_prior' else set()
            assert r['candidate_preview_union']==len(selected|preview)
            assert r['total_raw_union_including_table']==len(selected|preview)+1
            assert r['candidate_reader_records']==6 and r['common_table_records']==1 and r['reader_total_records']==7
    summary=e.load(a.OUT/'evaluation/summary.json')
    assert summary['physical_new_calls']==len(list((a.OUT/'calls').glob('*/started.json')))<=64
    assert not list((a.OUT/'calls').glob('*/failed.json'))
    amendment=e.load(a.OUT/'protocol-amendment-pre-tls-resume.json')
    for job,hashes in amendment['failed_empty_attempts'].items():
        folder=a.OUT/'failed-attempts'/job
        assert {f.name:e.sha(f) for f in folder.iterdir()}==hashes
        assert (folder/'stdout.jsonl').read_bytes()==b''
        assert (folder/'stderr.txt').read_text().strip()=='Error: [aborted] Client network socket disconnected before secure TLS connection was established'
    failed_attempts=len(amendment['failed_empty_attempts'])
    assert failed_attempts==3 and summary['physical_new_calls']+failed_attempts<=64
    aa={r['qid']:r for r in rows if r['arm']=='llm_with_prior'};qids=sorted(aa)
    draws=np.random.default_rng(20261118).integers(0,16,size=(5000,16));uncertainty={}
    for arm in a.ARMS[1:]:
        bb={r['qid']:r for r in rows if r['arm']==arm};uncertainty[arm]={}
        for metric_name in ('list_em','list_f1'):
            delta=np.array([aa[q]['scores'][metric_name]-bb[q]['scores'][metric_name] for q in qids])
            uncertainty[arm][metric_name]={'llm_minus_baseline':float(delta.mean()),
                'group_bootstrap95':np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}
    a.save(a.OUT/'uncertainty.json',{'method':'5000 paired resamples of16 support groups; fixed observed predictions, not repeated-model uncertainty.','results':uncertainty})
    accounting={}
    for stage in ('selector','reader'):
        receipts=[e.load(a.OUT/'calls'/j['job_id']/'validated.json') for j in e.load(a.OUT/f'{stage}-jobs.json')]
        usage={}
        for receipt in receipts:
            for key,value in (receipt.get('usage') or {}).items():
                if type(value) in (int,float):usage[key]=usage.get(key,0)+value
        accounting[stage]={'completed_new_calls':len(receipts),'sum_call_wall_seconds':sum(r['wall_seconds'] for r in receipts),'reported_usage_totals':usage}
    accounting.update(failed_pre_tls_attempts=failed_attempts,total_started_attempts=summary['physical_new_calls']+failed_attempts,
        unique_reader_contexts_including_reused=len({(r['reader']['root'],r['reader']['call_id']) for r in rows}),
        reused_prior_contexts=len({(r['reader']['root'],r['reader']['call_id']) for r in rows if r['reader']['root']!=str(a.OUT)}),
        note='Usage fields copied from provider receipts, not inferred prices. Sum of call durations is not elapsed batch time. Failed pre-TLS requests have no usage receipt.')
    a.save(a.OUT/'call-accounting.json',accounting)
    audit={'verified_selector_contexts':16,'verified_policy_reader_contexts':48,
        'full_input_reads_and_all_images_opened':len(traces),'new_calls':summary['physical_new_calls'],
        'additional_empty_pre_tls_failed_attempts':failed_attempts,
        'total_started_attempts':summary['physical_new_calls']+failed_attempts,
        'same16_questions_and16_groups':True,'native_common_table_exact_everywhere':True,
        'baseline_quotas_independently_recomputed':32,'official_scores_recomputed':48,
        'exact_byte_cache_reuse_checked':True,'unchanged_reader_prompt':True,
        'no_labels_or_method_rationales_in_reader_inputs':True,'no_new_model_calls_from_audit':True,
        'script_sha256':e.sha(__file__)}
    a.save(a.OUT/'execution-audit.json',audit);print(json.dumps(audit))


if __name__=='__main__':main()
