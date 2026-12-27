"""Audit the shared-signal allocator comparison without new inference."""
import json
from pathlib import Path
import numpy as np
import mmqa_shared_signal_baseline as a


def main():
    a.bind();e=a.e;e.verify()
    for name,digest in e.load(a.OUT/'manifest.json').items():assert e.sha(a.OUT/name)==digest,name
    assert e.sha(a.OUT/'allocations-no-labels.json')==e.load(a.OUT/'allocation-lock.json')['sha256']
    jobs={j['qid']:j for j in e.load(a.PARENT/'selector-jobs.json') if j['arm']=='notes_plus_matches'}
    for r in e.load(a.OUT/'allocations-no-labels.json'):
        inp=e.load(a.PARENT/'inputs'/f"{jobs[r['qid']]['job_id']}.json")
        assert a.parent.native(a.allocate(inp))==r['ordinary']
    traced=0
    for j in e.load(a.OUT/'reader-jobs.json'):
        directory=a.OUT/'calls'/j['job_id'];receipt=e.load(directory/'validated.json')
        assert e.transport.validate_trace(directory/'stdout.jsonl',a.WORK/j['job_id'],True)['response']==receipt['response']
        assert e.load(directory/'started.json')['prompt']==e.READER
        lines=set();total=None
        for line in (directory/'stdout.jsonl').read_text().splitlines():
            ev=json.loads(line)
            if ev.get('type')!='tool_call' or ev.get('subtype')!='completed':continue
            r=ev['tool_call'].get('readToolCall',{})
            if r.get('args',{}).get('path','').endswith('input.json'):
                s=r['result']['success'];total=s['totalLines'];span=s['readRange'];lines.update(range(span['startLine'],span['endLine']+1))
        assert total and set(range(1,total+1))<=lines
        traced+=1
    rows=e.load(a.OUT/'evaluation/results.json');labels=e.load(a.OUT/'labels-audit-only.json');ranks=e.load(e.RANKS)
    refs={q:[[str(v['answer']) for v in l['answers']]] for q,l in labels.items()};metric=e.metric_functions()
    reused=0
    for arm in a.ARMS:
        rr=[r for r in rows if r['arm']==arm];assert len(rr)==16
        pred={r['qid']:a.receipt(r['reader'])['response']['answers'] for r in rr}
        _,scores=metric['evaluate_predictions'](pred,refs)
        for r in rr:
            q=r['quotas'];rank=ranks[r['qid']]
            selected=set(rank['text'][:q['text']]+rank['image_clip'][:q['image']])
            preview=set(rank['text'][:2]+rank['image_clip'][:2]);index=set(rank['text'][:8]+rank['image_clip'][:8])
            assert selected==set(r['selected_doc_ids']) and len(selected)==r['reader_records']
            assert len(selected|preview)==r['raw_unique_records']<=8
            assert selected|preview<=index and len(index)==r['index_metadata_records']==16
            assert r['all_support']==({s.split(':')[1] for s in labels[r['qid']]['support_ids']}<=selected)
            assert r['answers']==pred[r['qid']] and r['scores']==scores[r['qid']]
            origin=Path(r['reader']['work'])/r['reader']['call_id'];copy=a.WORK/r['materialized_job']
            assert {f.name:e.sha(f) for f in origin.iterdir()}=={f.name:e.sha(f) for f in copy.iterdir()}
            x=e.load(origin/'input.json');assert set(x)=={'question','documents','images'}
            assert all('rank' not in d for d in x['documents']+x['images'])
            reused+=int(r['reader']['root']==str(a.PARENT))
    pairs={arm:{r['qid']:r for r in rows if r['arm']==arm} for arm in a.ARMS}
    groups=sorted({r['group'] for r in pairs['llm'].values()});counts=np.array([sum(r['group']==g for r in pairs['llm'].values()) for g in groups])
    draws=np.random.default_rng(20261118).integers(0,len(groups),size=(5000,len(groups)));uncertainty={}
    for comparison in ('need_greedy','fixed_3_5'):
        uncertainty[comparison]={}
        for name in ('list_em','list_f1','all_support'):
            def score(r):return float(r['all_support']) if name=='all_support' else r['scores'][name]
            sums=np.array([sum(score(r)-score(pairs[comparison][q]) for q,r in pairs['llm'].items() if r['group']==g) for g in groups])
            values=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
            uncertainty[comparison][name]={'llm_minus_comparator':float(sums.sum()/16),'group_bootstrap95':np.quantile(values,[.025,.975]).tolist()}
    a.save(a.OUT/'uncertainty.json',{'method':'5000 connected-group resamples of fixed observed paired outcomes; no fresh-data or repeated-inference uncertainty.','results':uncertainty})
    audit={'ordinary_decisions_recomputed_unchanged':16,'policy_budget_and_score_checks':48,'new_raw_traces_and_full_reads_verified':traced,
        'parent_reader_reuse_rows_verified_byte_identical':reused,'same_frozen_reader_prompt':True,'no_labels_or_notes_in_reader_inputs':True,
        'all16_denominator_preserved':True,'no_new_calls_during_audit':True,'audit_script_sha256':e.sha(__file__)}
    a.save(a.OUT/'independent-audit.json',audit)
    print(json.dumps(audit))


if __name__=='__main__':main()
