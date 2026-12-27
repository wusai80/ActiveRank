"""Independently verify131 exact coverage scores and19 actual feedback packets."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import mmqa_cached19_completion as run
from activeprobe.aggregate_once import pack,validate


def main():
    out=run.OUT;load=run.load;proto=load(out/'protocol.json')
    assert load(out/'status.json')['status']=='complete';run.verify(proto)
    assert load(out/'inference-lock.json')=={p.name:run.native.sha(p) for p in (out/'terminal').glob('*.json')}
    sourceproto=load(run.SOURCE/'protocol.json')
    assert all(run.native.sha(p)==h for p,h in sourceproto['input_hashes'].items())
    assert run.native.sha(run.SOURCE/'plans.json')==load(run.SOURCE/'selection-lock.json')['plans_sha256']
    cases=load(run.SOURCE/'plans.json');prior={r['qid']:r for r in load(run.SOURCE/'results.json')}
    results={r['qid']:r for r in load(out/'results131.json')};new={r['qid']:r for r in load(out/'results19.json')}
    ids=set(results)
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    usage=Counter();exposures=0;images=0;proofs=Counter();individual=[];check_count=0
    forbidden={'answers','supporting_context','intermediate_answers','pseudo_language_question','wiki_entities_in_answers',
        'gold','ideal_quotas','covered','classification','proof'}
    def recursive(value):
        if isinstance(value,dict):
            assert not forbidden&value.keys()
            for v in value.values():recursive(v)
        elif isinstance(value,list):
            for v in value:recursive(v)
    for j in proto['jobs']:
        job=j['job'];folder=out/'inputs'/job;d=load(folder/'input.json');recursive(d)
        request=load(out/'calls'/job/'request.json');rec=load(out/'calls'/job/'validated.json')
        assert request['core_prompt']==run.PROMPT.read_text()
        assert request['input_text']==(folder/'input.json').read_text()
        assert request['input_sha256']==run.native.sha(folder/'input.json')
        assert rec['trace_sha256']==run.native.sha(out/'calls'/job/'stdout.jsonl')
        assert rec['tools_used']==0 and rec['opened_images']==len(d['images'])
        assert request['attachment_order']==[x['file'] for x in d['images']]
        for n,h in request['image_hashes'].items():assert run.native.sha(folder/n)==h
        paid={x['id'] for x in d['documents']+d['images'] if x['id']!='C01'}
        assert len(paid)==sum(d['already_paid_counts'].values())==8
        assert d['total_paid_budget']==30 and d['remaining_budget']==22 and d['metadata_horizon']==36
        spec=load(out/'prepared'/f'{job}.json')
        assert paid==set(spec['checkpoint']['text'])|set(spec['checkpoint']['image'])
        for s,rows in d['remaining_metadata'].items():
            assert not paid&{r['id'] for r in rows}
            assert all(set(r)<={'id','title','rank','scope_match','question_match','cross_source_match'} for r in rows)
        t=load(out/'terminal'/f'{job}.json')
        try:validate(rec['response'],d)
        except Exception:assert t['failure']
        else:assert not t['failure']
        assert t['methods']['static_jump']==spec['baseline']
        assert t['methods']['candidate_only']['paid_counts']==spec['baseline']['paid_counts']
        if t['stop']:assert t['methods']['candidate_stop']==t['methods']['joint_dynamic']
        elif not t['failure']:assert t['methods']['candidate_stop']==t['methods']['candidate_only']
        if t['failure']:assert all(v==spec['baseline'] for v in t['methods'].values())
        exposures+=8;images+=len(d['images']);usage.update(rec['usage'])
    assert len(list((out/'calls').glob('*/started.json')))==len(list((out/'calls').glob('*/validated.json')))==19
    for p in cases:
        qid=p['qid'];r=prior[qid];g={s:{e['doc_id'] for e in gold[qid] if e['doc_part']==s} for s in ('text','image')}
        def covers(selection):return all(w<=set(selection['selected_doc_ids'][s]) for s,w in g.items())
        kind=r['current_B30']['classification'];proofs[kind]+=1
        if kind=='actual_current_method_cache':score=covers(p['current_cache'])
        elif kind=='initial_failure_fallback':
            assert p['initial_failure'];score=covers(p['baselines']['30']['equal_fixed_prefix'])
        elif kind=='initial_short_stop_no_feedback':
            assert sum(p['baseline_paid'].values())<8
            score=covers(pack(p['timeline'],p['checkpoint']))
        elif kind=='guaranteed_checkpoint_coverage':
            assert sum(map(len,p['checkpoint'].values()))==8
            assert covers(pack(p['timeline'],p['checkpoint']));score=True
        elif kind=='fixed_eligibility_impossible':
            all_ids={s:[x['id'] for x in rows if x['action']=='read'] for s,rows in p['timeline'].items()}
            assert not covers(pack(p['timeline'],all_ids));score=False
        else:
            assert kind=='unresolved';t=load(out/'terminal'/f"{new[qid]['job']}.json")
            score=covers(t['methods']['joint_dynamic'])
            assert score==new[qid]['outcomes']['joint_dynamic']['covered']
            individual.append(dict(batch=p['batch'],index=p['index'],job=t['job'],stop=t['stop'],covered=score,
                missing={s:sorted(w-set(t['methods']['joint_dynamic']['selected_doc_ids'][s])) for s,w in g.items()}))
        assert score==results[qid]['outcomes']['ours_dynamic_jump'];check_count+=1
        for m,sel in p['baselines']['30'].items():
            assert covers(sel)==results[qid]['outcomes'][m];check_count+=1
    summary=load(out/'summary.json');assert dict(usage)==summary['new_usage']
    paired={}
    for name,left,right in [('candidate_priority','static_jump','candidate_only'),('stop','candidate_only','candidate_stop'),
                          ('source_quota','candidate_stop','joint_dynamic'),('total','static_jump','joint_dynamic')]:
        rr=list(new.values())
        paired[name]=dict(wins=[r['job'] for r in rr if r['outcomes'][right]['covered'] and not r['outcomes'][left]['covered']],
            losses=[r['job'] for r in rr if not r['outcomes'][right]['covered'] and r['outcomes'][left]['covered']])
    audit=dict(input_and_terminal_hashes_verified=True,source_proof_inputs_hash_verified=True,
        original_prompt_verified=True,packet_allowlists_verified=True,calls=19,retries=0,
        raw_record_exposures=exposures,image_exposures=images,new_usage=dict(usage),
        independent_coverage_checks=check_count,score_provenance_verified=dict(proofs),
        ablation_new19=paired,cases19=individual)
    run.write(out/'completion-audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
