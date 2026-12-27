"""Audit original B6 choices, disjoint groups, full reads and official scores."""
import json
import numpy as np
import mmqa_budget6_other_groups as a


def main():
    a.bind();e=a.e;e.verify()
    for name,digest in e.load(a.OUT/'manifest.json').items():assert e.sha(a.OUT/name)==digest,name
    jobs=e.load(a.OUT/'reader-jobs.json');sessions=set()
    for j in jobs:
        folder=a.OUT/'calls'/j['job_id'];record=e.load(folder/'validated.json')
        assert e.transport.validate_trace(folder/'stdout.jsonl',a.WORK/j['job_id'],True)['response']==record['response']
        assert e.load(folder/'started.json')['prompt']==e.READER
        sessions.add(record['session_id']);lines=set();total=None
        for line in (folder/'stdout.jsonl').read_text().splitlines():
            ev=json.loads(line)
            if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
            r=ev['tool_call'].get('readToolCall',{})
            if r.get('args',{}).get('path','').endswith('input.json'):
                s=r['result']['success'];total=s['totalLines'];span=s['readRange'];lines.update(range(span['startLine'],span['endLine']+1))
        assert total and set(range(1,total+1))<=lines
    assert len(sessions)==len(jobs)
    labels=e.load(a.OUT/'labels-audit-only.json');old=e.load(a.OLD/'sample-lock.json')['qids']
    old_support=set().union(*(set(e.load(a.LABELS/'labels'/f'{qid}.json')['support_ids']) for qid in old))
    new_support=set().union(*(set(r['support_ids']) for r in labels.values()))
    assert not old_support&new_support
    assert e.sha(a.OUT/'allocations.json')==e.load(a.OUT/'allocation-lock.json')['sha256']
    choices={r['qid']:r for r in e.load(a.OUT/'allocations.json')}
    for q,r in choices.items():
        original=e.load(a.SOURCE/'decisions'/f'{q}.json')['response']['allocations']['6']['quotas']
        assert original==r['quotas']['llm_with_prior']
    rows=e.load(a.OUT/'evaluation/results.json');ranks=e.load(e.RANKS);metric=e.metric_functions()
    refs={q:[[str(v['answer']) for v in label['answers']]] for q,label in labels.items()}
    for arm in a.ARMS:
        rr=[r for r in rows if r['arm']==arm];assert len(rr)==16
        predictions={r['qid']:e.load(a.OUT/'calls'/r['reader_call']/'validated.json')['response']['answers'] for r in rr}
        _,scores=metric['evaluate_predictions'](predictions,refs)
        for r in rr:
            q=r['quotas'];a.validate(q);assert q==choices[r['qid']]['quotas'][arm]
            rank=ranks[r['qid']];selected=set(rank['text'][:q['text']]+rank['image_clip'][:q['image']])
            assert selected==set(r['selected_doc_ids']) and len(selected)==r['reader_records']==6
            preview=set(rank['text'][:2]+rank['image_clip'][:2]) if arm=='llm_with_prior' else set()
            assert len(selected|preview)==r['raw_record_union']
            assert r['all_support']==({s.split(':')[1] for s in labels[r['qid']]['support_ids']}<=selected)
            assert r['scores']==scores[r['qid']] and r['answers']==predictions[r['qid']]
            payload=e.load(a.WORK/r['reader_call']/'input.json')
            assert set(payload)=={'question','documents','images'}
            assert all('rank' not in d for d in payload['documents']+payload['images'])
    aa={r['qid']:r for r in rows if r['arm']=='llm_with_prior'};qids=sorted(aa)
    draws=np.random.default_rng(20261118).integers(0,16,size=(5000,16));uncertainty={}
    for arm in a.ARMS[1:]:
        bb={r['qid']:r for r in rows if r['arm']==arm};uncertainty[arm]={}
        for metric_name in ('list_em','list_f1'):
            delta=np.array([aa[q]['scores'][metric_name]-bb[q]['scores'][metric_name] for q in qids])
            uncertainty[arm][metric_name]={'llm_minus_baseline':float(delta.mean()),'group_bootstrap95':np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}
    a.save(a.OUT/'uncertainty.json',{'method':'5000 resamples of the16 selected independent support groups; fixed observed predictions only, not repeated-reader uncertainty.','results':uncertainty})
    audit={'new_traces_and_full_reads_verified':len(jobs),'policy_budget_and_scores_verified':48,
        'original_B6_allocations_preserved':16,'no_shared_support_with_previous16':True,
        'same_reader_prompt':True,'answer_labels_and_method_information_absent':True,
        'reader_budget6_and_preview_cost_separate':True,'audit_new_model_calls':0,'audit_script_sha256':e.sha(__file__)}
    a.save(a.OUT/'independent-audit.json',audit);print(json.dumps(audit))


if __name__=='__main__':main()
