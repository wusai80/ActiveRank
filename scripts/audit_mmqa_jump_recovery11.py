"""Independent packet, ledger, and paired-ablation audit after inference seal."""
import json
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_jump_recovery11 as run
from activeprobe.aggregate_once import validate


def main():
    out=run.OUT;load=run.load;proto=load(out/'protocol.json')
    assert load(out/'status.json')['status']=='complete'
    run.verify(proto)
    assert load(out/'inference-lock.json')=={p.name:run.native.sha(p) for p in (out/'terminal').glob('*.json')}
    forbidden={'answers','supporting_context','intermediate_answers','pseudo_language_question','wiki_entities_in_answers',
               'gold','gold_ranks','ideal_quotas','minimum_with_existing_reads'}
    def check(value):
        if isinstance(value,dict):
            assert not forbidden&value.keys()
            for v in value.values():check(v)
        elif isinstance(value,list):
            for v in value:check(v)
    pairs={};record_exposures=0;image_exposures=0;semantic_failures=[]
    usage=Counter();changes=[]
    for j in proto['jobs']:
        job=j['job'];data=load(out/'inputs'/job/'input.json');check(data)
        rec=load(out/'calls'/job/'validated.json');request=load(out/'calls'/job/'request.json')
        assert rec['tools_used']==0 and rec['opened_images']==len(data['images'])
        assert request['core_prompt']==(out/'prompt.txt').read_text()
        assert request['input_text']==(out/'inputs'/job/'input.json').read_text()
        assert rec['trace_sha256']==run.native.sha(out/'calls'/job/'stdout.jsonl')
        assert request['input_sha256']==run.native.sha(out/'inputs'/job/'input.json')
        assert request['attachment_order']==[r['file'] for r in data['images']]
        for name,h in request['image_hashes'].items():assert run.native.sha(out/'inputs'/job/name)==h
        ids={r['id'] for r in data['documents']+data['images'] if r['id']!='C01'}
        assert len(ids)==sum(data['already_paid_counts'].values())
        for rows in data['remaining_metadata'].values():
            assert not ids&{r['id'] for r in rows}
            assert all(set(r)<={'id','title','rank','scope_match','question_match','cross_source_match'} for r in rows)
        record_exposures+=len(ids);image_exposures+=len(data['images']);usage.update(rec['usage'])
        stripped={k:v for k,v in data.items() if k not in ('total_paid_budget','remaining_budget')}
        if j['qid'] in pairs:assert pairs[j['qid']]==stripped
        else:pairs[j['qid']]=stripped
        t=load(out/'terminal'/f'{job}.json');spec=load(out/'prepared'/f'{job}.json')
        try:validate(rec['response'],data)
        except Exception:
            assert t['failure'];semantic_failures.append(job)
        else:assert not t['failure']
        methods=t['methods']
        assert methods['static_jump']==spec['control']
        assert methods['candidate_only']['paid_counts']==methods['static_jump']['paid_counts']
        for method,selection in methods.items():
            assert sum(selection['paid_counts'].values())<=j['budget']
            assert all(set(spec['paid'][s])<=set(selection['details'][s]['read_ids']) for s in spec['paid'])
        if t['failure']:assert all(v==spec['control'] for v in methods.values())
        elif t['stop']:
            assert methods['candidate_stop']==methods['joint_dynamic']
            assert methods['joint_dynamic']['paid_counts']==data['already_paid_counts']
        else:assert methods['candidate_stop']==methods['candidate_only']
        changes.append(dict(job=job,quota_changed=methods['joint_dynamic']['paid_counts']!=methods['candidate_stop']['paid_counts']))
    assert len(pairs)==11
    assert len(list((out/'calls').glob('*/started.json')))==len(list((out/'calls').glob('*/validated.json')))==22
    summary=load(out/'summary.json');results=load(out/'results.json')
    analysis=dict(input_and_terminal_hashes_verified=True,paired_evidence_identical=True,packet_allowlists_verified=True,
        new_calls=22,semantic_failures=semantic_failures,raw_record_exposures=record_exposures,
        image_exposures=image_exposures,usage=dict(usage),quota_changes=changes,by_budget={})
    for b in (40,50):
        rr=[r for r in results if r['budget']==b];comparisons={}
        for name,left,right in [('candidate_priority','static_jump','candidate_only'),('stop','candidate_only','candidate_stop'),
            ('source_quota','candidate_stop','joint_dynamic'),('total','static_jump','joint_dynamic')]:
            comparisons[name]=dict(wins=[r['job'] for r in rr if not r['outcomes'][left]['covered'] and r['outcomes'][right]['covered']],
                losses=[r['job'] for r in rr if r['outcomes'][left]['covered'] and not r['outcomes'][right]['covered']])
        analysis['by_budget'][str(b)]=dict(comparisons=comparisons,
            stopped_without_complete_annotation=[r['job'] for r in rr if r['stop'] and not r['outcomes']['joint_dynamic']['covered']],
            covered=[dict(batch=r['batch'],index=r['index']) for r in rr if r['outcomes']['joint_dynamic']['covered']],
            missed=[dict(batch=r['batch'],index=r['index'],job=r['job'],stop=r['stop'],missing=r['outcomes']['joint_dynamic']['missing'])
                    for r in rr if not r['outcomes']['joint_dynamic']['covered']])
    assert dict(usage)==summary['usage']
    run.write(out/'completion-audit.json',analysis)
    print(json.dumps(analysis,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
