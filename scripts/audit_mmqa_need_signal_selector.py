"""Post-run trace, paired-input, budget, scoring and uncertainty audit."""
import json
import numpy as np
import mmqa_need_signal_selector as a


def main():
    a.bind();e=a.e;p=e.verify()
    for name,digest in e.load(a.OUT/'manifest.json').items():assert e.sha(a.OUT/name)==digest,name
    jobs=e.load(a.OUT/'selector-jobs.json');readers=e.load(a.OUT/'reader-jobs.json')
    expected={j['job_id'] for j in jobs+readers};traces=list((a.OUT/'calls').glob('*/validated.json'))
    assert {t.parent.name for t in traces}==expected
    all_read=0
    for path in traces:
        job=path.parent.name;receipt=e.load(path)
        checked=e.transport.validate_trace(path.parent/'stdout.jsonl',a.WORK/job,reader=True)
        assert checked['response']==receipt['response']
        prompt=a.PROMPT if job in {j['job_id'] for j in jobs} else e.READER
        assert e.load(path.parent/'started.json')['prompt']==prompt
        lines=set();total=None
        for line in (path.parent/'stdout.jsonl').read_text().splitlines():
            ev=json.loads(line)
            if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
            r=ev['tool_call'].get('readToolCall',{})
            if r.get('args',{}).get('path','').endswith('input.json'):
                success=r['result']['success'];total=success['totalLines'];span=success['readRange']
                lines.update(range(span['startLine'],span['endLine']+1))
        assert total and set(range(1,total+1))<=lines,job
        all_read+=1
    source={q['qid']:q for q in e.load(e.SOURCE/'evaluation/results.json')}
    signals={q['qid']:q for q in e.load(a.SIGNALS/'profiles-no-gold.json')}
    for q in p['questions']:
        pair={j['arm']:j for j in jobs if j['qid']==q['qid']}
        left=e.load(a.WORK/pair[a.ARMS[0]]['job_id']/'input.json')
        right=e.load(a.WORK/pair[a.ARMS[1]]['job_id']/'input.json')
        assert left['critical_match_summaries'] is None and right['critical_match_summaries'] is not None
        assert right['existing_notes']==signals[q['qid']]['existing_notes']
        for n in right['existing_notes']:
            assert n['text']==source[q['qid']]['response']['sources'][n['source_annotation']][n['field']]
            assert n['critical'] is True and n['weight']==1
        for lib in e.LIBS:
            for b,original in zip(right['critical_match_summaries'][lib],signals[q['qid']]['sources'][lib]['blocks']):
                assert b['ranks']==original['ranks'] and b['note_increment_vector']==original['note_increment_vector']
                assert b['new_grounded_anchors']==original['new_grounded_anchors']
        left.pop('critical_match_summaries');right.pop('critical_match_summaries');assert left==right
        hashes=[]
        for j in pair.values():
            hashes.append({f.name:e.sha(f) for f in (a.WORK/j['job_id']).glob('*.png')})
            assert e.load(a.OUT/'decisions'/f"{j['job_id']}.json")['response']==a.receipt(j['job_id'])['response']
        assert hashes[0]==hashes[1]
    rows=e.load(a.OUT/'evaluation/results.json');ranks=e.load(e.RANKS)
    ids={q['qid'] for q in p['questions']};gold={q['qid']:q for q in e.records(e.DEV) if q['qid'] in ids}
    refs={q:[[str(x['answer']) for x in gold[q]['answers']]] for q in ids};metric=e.metric_functions()
    context_to_job={}
    for arm in a.ARMS:
        rr=[r for r in rows if r['arm']==arm];assert len(rr)==16
        predictions={r['qid']:a.receipt(r['reader_call'])['response']['answers'] for r in rr}
        _,scores=metric['evaluate_predictions'](predictions,refs)
        for r in rr:
            rank=ranks[r['qid']];quota=r['quotas'];e.validate_quota(quota,a.VISIBLE)
            assert quota==a.receipt(r['job_id'])['response']['quotas']
            selected=set(rank['text'][:quota['text']]+rank['image_clip'][:quota['image']])
            visible=set(rank['text'][:2]+rank['image_clip'][:2])
            index=set(rank['text'][:8]+rank['image_clip'][:8])
            assert selected==set(r['selected_doc_ids']) and len(selected)==r['reader_records']
            assert len(selected|visible)==r['raw_unique_exposure']<=8
            assert selected|visible<=index and len(index)==r['index_metadata_records']==16
            assert r['all_support']==({x['doc_id'] for x in gold[r['qid']]['supporting_context']}<=selected)
            assert r['answers']==predictions[r['qid']] and r['scores']==scores[r['qid']]
            sig=(r['qid'],tuple(r['selected_doc_ids']))
            if sig in context_to_job:assert context_to_job[sig]==r['reader_call']
            context_to_job[sig]=r['reader_call']
            payload=e.load(a.WORK/r['reader_call']/'input.json')
            assert set(payload)=={'question','documents','images'}
            assert all('rank' not in d for d in payload['documents']+payload['images'])
    assert len(context_to_job)==len(readers)
    meta={q['qid']:q for q in e.load(a.OUT/'sample-audit-only.json')}
    aa={r['qid']:r for r in rows if r['arm']==a.ARMS[0]};bb={r['qid']:r for r in rows if r['arm']==a.ARMS[1]}
    groups=sorted({m['group'] for m in meta.values()});counts=np.array([sum(m['group']==g for m in meta.values()) for g in groups])
    draws=np.random.default_rng(20261117).integers(0,len(groups),size=(5000,len(groups)))
    uncertainty={}
    for metric_name in ('list_em','list_f1'):
        sums=np.array([sum(bb[q]['scores'][metric_name]-aa[q]['scores'][metric_name] for q,m in meta.items() if m['group']==g) for g in groups])
        dist=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
        uncertainty[metric_name]={'paired_difference':float(sums.sum()/16),'group_bootstrap95':np.quantile(dist,[.025,.975]).tolist()}
    a.save(a.OUT/'uncertainty.json',{'method':'5000 group resamples of fixed paired outcomes; exposed enriched pilot, not repeated inference.','results':uncertainty})
    cost={}
    for arm in a.ARMS:
        rr=[r for r in rows if r['arm']==arm];keys=sorted({k for r in rr for k in r['attributed_usage_with_old_note']})
        cost[arm]={k:sum(r['attributed_usage_with_old_note'].get(k,0) for r in rr) for k in keys}
    a.save(a.OUT/'usage-accounting.json',{'per_arm_including_reused_note_generation':cost,'actual_new_calls':len(traces),'dollar_cost':None})
    audit={'raw_traces_and_full_reads_verified':all_read,'paired_inputs_verified':16,'unchanged_note_fields':64,
        'budget_and_official_score_checks':32,'raw_evidence_cap':8,'separate_index_metadata_records_per_query':16,
        'reader_contexts_fresh_and_deduplicated':len(readers),'model_quotas_unmodified':True,
        'no_new_calls_during_audit':True,'audit_script_sha256':e.sha(__file__)}
    a.save(a.OUT/'independent-audit.json',audit)
    print(json.dumps(audit))


if __name__=='__main__':main()
