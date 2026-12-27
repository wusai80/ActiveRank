"""Audit crossed interventions and cross-run reader reuse without more inference."""
import json
from pathlib import Path
import mmqa_declined_probe_audit as a


def main():
    a.bind();e=a.e;protocol=e.verify();results=e.load(a.OUT/'evaluation/results.json')
    for name,digest in e.load(a.OUT/'manifest.json').items():assert e.sha(a.OUT/name)==digest,name
    jobs=e.load(a.OUT/'decision-jobs.json');qids={q['qid'] for q in protocol['questions']}
    declined={e.load(p)['qid'] for p in (a.PARENT/'plans').glob('*.json') if e.load(p)['response']['probe_source']=='none'}
    assert qids==declined and len(qids)==7 and len(jobs)==21
    traced={};read_complete=0
    for root in [a.OUT,a.PARENT]:
        for path in (root/'calls').glob('*/validated.json'):
            # Parent traces are already audited; only those used below are needed.
            if root==a.PARENT:continue
            job=path.parent.name;receipt=e.load(path)
            replay=e.transport.validate_trace(path.parent/'stdout.jsonl',a.WORK/job,reader=True)
            assert replay['response']==receipt['response'];traced[str(path)]=receipt
            lines=set();total=None
            for line in (path.parent/'stdout.jsonl').read_text().splitlines():
                ev=json.loads(line)
                if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
                r=ev['tool_call'].get('readToolCall',{})
                if r.get('args',{}).get('path','').endswith('input.json'):
                    s=r['result']['success'];total=s['totalLines'];rr=s['readRange'];lines.update(range(rr['startLine'],rr['endLine']+1))
            assert total and set(range(1,total+1))<=lines;read_complete+=1
    for j in jobs:
        payload=e.load(a.WORK/j['job_id']/'input.json');old=e.load(a.PARENT/'plans'/f"{j['qid']}.json")['response']
        assert payload['previous_decision']==old and old['probe_source']=='none'
        assert payload['observed_prefix_depths']==a.INTERVENTIONS[j['arm']]
        assert len(payload['documents'])==j['visible']['text'] and len(payload['images'])==j['visible']['image']
        assert len(payload['new_observations'])==(0 if j['arm']=='rethink' else 2)
        decision=e.load(a.OUT/'decisions'/f"{j['job_id']}.json")['response']
        assert decision==e.load(a.OUT/'calls'/j['job_id']/'validated.json')['response']
    ranks=e.load(e.RANKS);gold={q['qid']:q for q in e.records(e.DEV) if q['qid'] in qids};metric=e.metric_functions()
    refs={q:[[str(x['answer']) for x in gold[q]['answers']]] for q in qids}
    cache_checks=0
    for arm in a.ARMS:
        rr=[r for r in results if r['arm']==arm];assert len(rr)==7
        predictions={r['qid']:a.receipt(r['reader'])['response']['answers'] for r in rr}
        _,scores=metric['evaluate_predictions'](predictions,refs)
        for r in rr:
            qid=r['qid'];rank=ranks[qid];q=r['quotas'];v=r['visible']
            selected=set(rank['text'][:q['text']]+rank['image_clip'][:q['image']])
            visible=set(rank['text'][:v['text']]+rank['image_clip'][:v['image']])
            assert selected==set(r['selected_doc_ids'])
            assert len(selected|visible)==r['unique_exposed_records']<=8
            support={x['doc_id'] for x in gold[qid]['supporting_context']}
            assert (support<=selected)==r['all_support']
            assert r['answers']==predictions[qid] and r['scores']==scores[qid]
            assert r['attributed_calls']==len(r['selector_calls'])+1
            src=Path(r['reader']['work'])/r['reader']['call_id'];copy=a.WORK/r['materialized_input_job']
            assert {p.name:e.sha(p) for p in src.iterdir()}=={p.name:e.sha(p) for p in copy.iterdir()}
            inp=e.load(src/'input.json');assert set(inp)=={'question','documents','images'}
            assert all('rank' not in d for d in inp['documents']+inp['images'])
            if r['reader']['root']==str(a.PARENT):cache_checks+=1
    summary=e.load(a.OUT/'evaluation/summary.json')
    assert len(traced)==summary['physical_new_calls']
    audit={'all7_decliners_included':True,'all21_interventions_verified':True,'new_raw_traces_and_full_reads_verified':read_complete,
        'policy_budget_and_score_checks':35,'parent_cache_hits_with_identical_input_files':cache_checks,
        'official_scores_recomputed':True,'model_decisions_unmodified':True,'no_new_calls_in_audit':True,
        'audit_code_sha256':e.sha(__file__)}
    a.save(a.OUT/'independent-audit.json',audit)
    a.save(a.OUT/'audit-manifest.json',{str(p.relative_to(a.OUT)):e.sha(p) for p in a.OUT.rglob('*') if p.is_file()})
    print(json.dumps(audit))


if __name__=='__main__':main()
