"""Audit budget8 contexts, complete reads, blind scores and matched budget comparison."""
import json
import numpy as np
import mmqa_corrected_common_budget8 as a
from audit_mmqa_corrected_common_budget6 import audit_trace
from activeprobe.depth_probability import statistical_quotas


def main():
    a.bind();e=a.e;p=e.verify()
    for name,digest in e.load(a.OUT/'manifest.json').items():assert e.sha(a.OUT/name)==digest,name
    assert e.load(a.OUT/'sample-lock.json')==e.load(a.PARENT/'sample-lock.json')
    questions={q['qid']:q['question'] for q in p['questions']};assert len(questions)==16
    tables=e.load(a.OUT/'common-tables.json');labels=e.load(a.OUT/'labels-audit-only.json');baselines=e.load(a.OUT/'baseline-quotas.json')
    groups=e.load(a.OUT/'sample-audit-only.json');assert len({q['group'] for q in groups})==16
    stats=e.load(e.SOURCE/'statistical-reference-audit.json')
    for q in groups:
        fold=str(q['fold']);bb=baselines[q['qid']];k=stats['fixed_text_quotas'][fold]['8']
        assert bb['statistical_greedy']==statistical_quotas(stats['priors'][fold],8)
        assert bb['crossfit_fixed']=={'text':k,'image':8-k}
        assert bb['uniform_4_4']=={'text':4,'image':4}
    oldjobs={j['qid']:j['job_id'] for j in e.load(a.PARENT/'selector-jobs.json')};sessions=set()
    for j in e.load(a.OUT/'selector-jobs.json'):
        job=j['job_id'];qid=j['qid'];data=e.load(a.WORK/job/'input.json')
        oldjob=oldjobs[qid];expected=e.load(a.PARENT/'inputs'/f'{oldjob}.json');expected['reader_candidate_budget']=8
        assert data==expected;assert data['question']==questions[qid];a.check_table(data,tables[qid])
        hashes=e.load(a.OUT/'workspace-locks'/f'{job}.json');oldhashes=e.load(a.PARENT/'workspace-locks'/f'{oldjob}.json')
        assert {k:v for k,v in hashes.items() if k.endswith('.png')}=={k:v for k,v in oldhashes.items() if k.endswith('.png')}
        session=audit_trace(a.OUT,a.WORK,job,a.PROMPT);assert session not in sessions;sessions.add(session)
        d=e.load(a.OUT/'decisions'/f'{qid}.json')['response'];a.validate(d['quotas'])
        assert d==e.load(a.OUT/'calls'/job/'validated.json')['response']
    rows=e.load(a.OUT/'evaluation/results.json');assert len(rows)==64
    refs={q:[[str(v['answer']) for v in l['answers']]] for q,l in labels.items()};metric=e.metric_functions();ranks=e.load(e.RANKS)
    readers=set();summary=e.load(a.OUT/'evaluation/summary.json')
    for arm in a.ARMS:
        rr=[r for r in rows if r['arm']==arm];assert len(rr)==16
        predictions={r['qid']:a.receipt(r['reader'])['response']['answers'] for r in rr}
        aggregate,scores=metric['evaluate_predictions'](predictions,refs)
        for k,v in aggregate.items():assert summary['arms'][arm][k]==v
        for r in rr:
            qid=r['qid'];quota=r['quotas'];a.validate(quota)
            expected_quota=e.load(a.OUT/'decisions'/f'{qid}.json')['response']['quotas'] if arm=='llm_with_prior' else baselines[qid][arm]
            assert quota==expected_quota
            rank=ranks[qid];selected=set(rank['text'][:quota['text']]+rank['image_clip'][:quota['image']])
            assert selected==set(r['selected_doc_ids']) and len(selected)==8
            expected,_,ids=e.evidence(qid,quota,reader=True)
            expected['question']=questions[qid];expected['documents'].append(a.table_record(tables[qid]));assert ids==r['selected_doc_ids']
            ref=r['reader'];job=ref['call_id'];assert ref['root']==str(a.OUT) and ref['work']==str(a.WORK) and job==r['materialized_job']
            payload=e.load(a.WORK/job/'input.json');assert payload==expected;a.check_table(payload,tables[qid])
            assert all('rank' not in d for d in payload['documents']+payload['images'])
            if job not in readers:
                session=audit_trace(a.OUT,a.WORK,job,e.READER);assert session not in sessions;sessions.add(session);readers.add(job)
            assert r['scores']==scores[qid] and r['answers']==predictions[qid]
            assert r['candidate_support_covered']==({s.split(':')[1] for s in labels[qid]['support_ids']}<=selected)
            preview=set(rank['text'][:2]+rank['image_clip'][:2]) if arm=='llm_with_prior' else set()
            assert r['candidate_preview_union']==len(selected|preview) and r['total_raw_union_including_table']==len(selected|preview)+1
            assert r['candidate_reader_records']==8 and r['common_table_records']==1 and r['reader_total_records']==9
    assert len(readers)==summary['new_readers']
    failed=list((a.OUT/'failed-attempts').glob('*/started.json'))
    assert len(failed)==summary['empty_pre_tls_failures']<=3
    for started in failed:
        folder=started.parent;receipt=e.load(a.OUT/'retry-receipts'/f'{folder.name}.json')
        assert {f.name:e.sha(f) for f in folder.iterdir()}==receipt['hashes']
        assert (folder/'stdout.jsonl').read_bytes()==b'' and (folder/'stderr.txt').read_text().strip()==a.TLS_ERROR
    assert not list((a.OUT/'calls').glob('*/failed.json'))
    admission=list((a.OUT/'failed-admission').glob('*/started.json'))
    assert len(admission)==1
    amendment=e.load(a.OUT/'protocol-amendment-model-admission.json')
    availability=e.load(a.OUT/'model-availability.json')
    assert availability['available'] and availability['returncode']==0 and availability['same_model']==e.transport.MODEL
    assert e.sha(a.OUT/'model-availability.stdout.txt')==availability['stdout_sha256']
    assert any(line.startswith(e.transport.MODEL+' - ') for line in (a.OUT/'model-availability.stdout.txt').read_text().splitlines())
    for started in admission:
        folder=started.parent;assert folder.name==amendment['job_id']
        assert {f.name:e.sha(f) for f in folder.iterdir()}==amendment['failed_artifact_hashes']
        assert (folder/'stdout.jsonl').read_bytes()==b''
        assert (folder/'stderr.txt').read_text().strip()==f'Cannot use this model: {e.transport.MODEL}. Available models:'
        before=e.load(started);after=e.load(a.OUT/'calls'/folder.name/'started.json')
        assert all(before[k]==after[k] for k in ('model','prompt','input_sha256'))
    completed=len(list((a.OUT/'calls').glob('*/started.json')))
    assert completed==summary['completed_new_calls']==16+len(readers)
    assert completed+len(failed)+len(admission)==summary['total_started_attempts']<=80
    source={r['qid']:r for r in e.load(e.SOURCE/'evaluation/results.json')};old=e.load(a.PARENT/'evaluation/results.json');matrix=[]
    for qid,question in questions.items():
        rr={r['arm']:r for r in rows if r['qid']==qid};before={r['arm']:r for r in old if r['qid']==qid}
        matrix.append({'qid':qid,'question':question,'official_answers_audit_only':[v['answer'] for v in labels[qid]['answers']],
            'annotated_candidate_support_depths':source[qid]['depths'],
            'B8':{arm:{k:r[k] for k in ('quotas','answers','scores','candidate_support_covered')} for arm,r in rr.items()},
            'B6':{arm:{k:r[k] for k in ('quotas','answers','scores','candidate_support_covered')} for arm,r in before.items()},
            'candidate_superset_of_B6':{arm:set(before[arm]['selected_doc_ids'])<=set(rr[arm]['selected_doc_ids']) for arm in before}})
    a.save(a.OUT/'case-analysis-audit-only.json',matrix)
    draws=np.random.default_rng(20261118).integers(0,16,size=(5000,16));uncertainty={};qids=sorted(questions)
    aa={r['qid']:r for r in rows if r['arm']=='llm_with_prior'}
    for arm in a.ARMS[1:]:
        bb={r['qid']:r for r in rows if r['arm']==arm};uncertainty[arm]={}
        for key in ('list_em','list_f1'):
            delta=np.array([aa[q]['scores'][key]-bb[q]['scores'][key] for q in qids]);uncertainty[arm][key]={'difference':float(delta.mean()),'group_bootstrap95':np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}
    a.save(a.OUT/'uncertainty.json',{'method':'5000 paired support-group resamples of fixed predictions; no model-repeat uncertainty.','B8_llm_minus_baseline':uncertainty})
    accounting={}
    for stage in ('selector','reader'):
        receipts=[e.load(a.OUT/'calls'/j['job_id']/'validated.json') for j in e.load(a.OUT/f'{stage}-jobs.json')];usage={}
        for receipt in receipts:
            for k,v in (receipt.get('usage') or {}).items():
                if type(v) in (int,float):usage[k]=usage.get(k,0)+v
        accounting[stage]={'completed_new_calls':len(receipts),'sum_call_wall_seconds':sum(r['wall_seconds'] for r in receipts),'provider_reported_usage':usage}
    accounting.update(empty_pre_tls_failures=len(failed),empty_model_admission_failures=len(admission),total_started_attempts=completed+len(failed)+len(admission),policy_reader_contexts=64,unique_reader_contexts=len(readers),note='Provider usage fields are not inferred prices. Sum call duration is not batch elapsed time.')
    a.save(a.OUT/'call-accounting.json',accounting)
    audit={'verified_selector_contexts':16,'verified_reader_policy_contexts':64,'verified_official_scores':64,
        'full_reads_and_images_verified':len(sessions),'same_B6_questions_previews_priors_table_and_reader':True,
        'ordinary_B8_allocations_recomputed':48,'reader_budget8_plus_same_fixed_table':True,'no_labels_in_model_inputs':True,
        'new_successful_calls':completed,'empty_pre_tls_failed_attempts':len(failed),'empty_model_admission_failures':len(admission),'no_outcome_retries':True,'script_sha256':e.sha(__file__)}
    a.save(a.OUT/'execution-audit.json',audit);print(json.dumps(audit))


if __name__=='__main__':main()
