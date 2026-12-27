"""Independently check exposure accounting, actual read traces, and official scores."""
import json
from collections import Counter
import mmqa_single_probe as e


def main():
    protocol=e.verify();results=e.load(e.OUT/'evaluation/results.json')
    mappings=e.load(e.OUT/'reader-mappings.json');ranks=e.load(e.RANKS)
    gold={q['qid']:q for q in e.records(e.DEV)}
    calls={p.parent.name:e.load(p) for p in (e.OUT/'calls').glob('*/validated.json')}
    for name,digest in e.load(e.OUT/'manifest.json').items():assert e.sha(e.OUT/name)==digest,name
    input_read_checks=0
    for job,receipt in calls.items():
        trace=e.OUT/'calls'/job/'stdout.jsonl'
        replay=e.transport.validate_trace(trace,e.WORK/job,reader=True)
        assert replay['response']==receipt['response']
        line_union=set();total=None
        for line in trace.read_text().splitlines():
            event=json.loads(line)
            if event.get('type')!='tool_call' or event.get('subtype')!='completed':continue
            r=event['tool_call'].get('readToolCall',{})
            if r.get('args',{}).get('path','').endswith('input.json'):
                success=r['result']['success'];total=success['totalLines'];rr=success['readRange']
                line_union.update(range(rr['startLine'],rr['endLine']+1))
        assert total is not None and set(range(1,total+1))<=line_union
        input_read_checks+=1
    decisions={(r['qid'],r['arm']):r for r in e.load(e.OUT/'policy-decisions.json')}
    qids={q['qid'] for q in protocol['questions']}
    for qid in qids:
        plan=e.load(e.OUT/'plans'/f'{qid}.json')
        assert plan['response']==calls[plan['job_id']]['response']
        probe=plan['response']['probe_source']
        for arm in ['head_only','rethink','one_probe']:
            d=decisions[qid,arm]
            if arm=='head_only' or probe=='none':
                assert d['quotas']==plan['response']['quotas'] and len(d['selector_calls'])==1
            else:
                job=d['selector_calls'][1];payload=e.load(e.WORK/job/'input.json')
                assert payload['previous_decision']==plan['response']
                assert d['quotas']==calls[job]['response']['quotas']
                assert len(payload['new_observations'])==(2 if arm=='one_probe' else 0)
                counts={'text':len(payload['documents']),'image':len(payload['images'])}
                assert counts==d['visible']
                assert counts[probe]==(4 if arm=='one_probe' else 2)
                assert counts[next(s for s in e.LIBS if s!=probe)]==2
    metric=e.metric_functions();refs={q:[[str(a['answer']) for a in gold[q]['answers']]] for q in qids}
    for arm in e.ARMS:
        rr=[r for r in results if r['arm']==arm]
        assert len(rr)==8
        preds={r['qid']:calls[r['reader_call']]['response']['answers'] for r in rr}
        _,scores=metric['evaluate_predictions'](preds,refs)
        for row in rr:
            qid=row['qid'];rank=ranks[qid]
            selected=set(rank['text'][:row['quotas']['text']]+rank['image_clip'][:row['quotas']['image']])
            observed=set(rank['text'][:row['visible']['text']]+rank['image_clip'][:row['visible']['image']])
            assert selected==set(row['selected_doc_ids'])
            assert len(observed|selected)==row['unique_exposed_records']<=8
            supports={s['doc_id'] for s in gold[qid]['supporting_context']}
            assert (supports<=selected)==row['all_support']
            assert scores[qid]==row['scores'] and preds[qid]==row['answers']
            assert row['attributed_calls']==len(row['selector_calls'])+1
            payload=e.load(e.WORK/row['reader_call']/'input.json')
            assert set(payload)=={'question','documents','images'}
            assert all('rank' not in d for d in payload['documents']+payload['images'])
    canonical={}
    for m in mappings:
        signature=(m['qid'],tuple(m['selected_doc_ids']))
        if signature in canonical:assert canonical[signature]==m['reader_call']
        canonical[signature]=m['reader_call']
    unchanged=sum(decisions[q,'head_only']['quotas']==decisions[q,'one_probe']['quotas'] for q in qids)
    usage_keys={k for c in calls.values() for k in (c.get('usage') or {})}
    audit={'all_validated_calls':len(calls),'full_input_read_checks':input_read_checks,
        'all_raw_responses_revalidated_and_unmodified':True,'policy_cost_and_coverage_checks':len(results),
        'official_answer_scores_recomputed':True,'reader_inputs_have_no_arm_or_rank_or_rationale':True,
        'same_contexts_reuse_same_reader':True,'probe_vs_head_identical_final_quotas':unchanged,
        'physical_usage':{k:sum((c.get('usage') or {}).get(k,0) for c in calls.values()) for k in usage_keys},
        'physical_summed_call_wall_seconds':sum(c['wall_seconds'] for c in calls.values()),
        'note':'Summed call seconds are not elapsed runtime; cached token fields are not converted into an invented monetary cost.',
        'audit_code_sha256':e.sha(__file__)}
    e.save(e.OUT/'independent-audit.json',audit)
    e.save(e.OUT/'audit-manifest.json',{str(p.relative_to(e.OUT)):e.sha(p) for p in e.OUT.rglob('*') if p.is_file()})
    print(json.dumps(audit))


if __name__=='__main__':main()
