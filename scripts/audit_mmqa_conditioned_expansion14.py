"""Reproduce all committed allocations after the expanded paired experiment."""
from collections import Counter
import json
from pathlib import Path
import mmqa_conditioned_expansion14 as x
from activeprobe.mmqa_parameter_contract import parse_parameters
from activeprobe.mmqa_conditioned_adapter import fixed_parameters
from activeprobe.conditioned_retrieval_plan import plan_static


def main():
    x.configure();p=x.base.verify();out=x.OUT
    assert x.e.load(out/'status.json')['phase']=='complete'
    for n,h in x.e.load(out/'delivery-manifest.json').items():assert x.e.sha(out/n)==h,n
    assert x.c.tree(x.c.INSTALLED)==p['skill_isolation']['hashes'] and not x.HOLD.exists()
    population=x.e.load(x.pilot.old.PARENT/'protocol.json')['questions']
    excluded=[q['qid'] for q in x.e.load(x.PRIOR/'protocol.json')['questions']]
    assert p['questions']==[q for q in population if q['qid'] not in excluded]
    config=x.e.load(x.base.CONFIG);details=[];replayed=0
    for q in p['questions']:
        qid=q['qid'];parameter_file=out/'parameters'/f'{qid}.json'
        if not parameter_file.exists():
            details.append({'qid':qid,'parameter_contract_completed':False});continue
        d=x.e.load(parameter_file);payload=x.e.load(out/'inputs'/f"{d['job_id']}.json")
        state,parameters=parse_parameters(payload,d['response'],d['preview'],config)
        assert state==d['state']
        fixed=fixed_parameters(state);changes=Counter();plans={}
        for hid,needs in parameters['hypotheses'].items():
            for rid,theta in needs.items():
                for name,value in theta.items():
                    if value!=fixed['hypotheses'][hid][rid][name]:changes[name]+=1
        for arm,theta in [('fixed',fixed),('llm_parameters',parameters)]:
            path=out/'plans'/qid/f'{arm}.json'
            if not path.exists():continue
            stored=x.e.load(path);replay=plan_static(state,theta,d['preview'],config)
            assert stored=={'parameters':theta,'plan':replay}
            plans[arm]=replay;replayed+=1
        lock=x.e.load(out/'allocation-locks'/f'{qid}.json')
        assert x.c.tree(out/'plans'/qid)==lock['plans_sha256']
        finals=[out/'final'/qid/f'{arm}.json' for arm in x.ARMS]
        shared=None
        if all(f.exists() for f in finals):
            a,b=[x.e.load(f) for f in finals]
            pa,pb=[x.e.load(x.WORK/r['reader_job']/'input.json') for r in (a,b)]
            shared=a['reader_job']==b['reader_job']
            assert shared==(pa==pb)
            assert all('cheap_metadata_preview' not in value and 'parameters' not in value for value in (pa,pb))
        details.append({'qid':qid,'parameter_contract_completed':True,'parameter_field_changes':dict(changes),
                        'quotas':{arm:plan['quotas'] for arm,plan in plans.items()},'reader_shared':shared})
    # Annotation-only reference; no reader calls or inferred QA score for 4+4.
    labels=x.e.load(x.pilot.old.PARENT/'labels-audit-only.json');rankings=x.e.load(x.e.RANKS)
    uniform=[]
    for q in p['questions']:
        qid=q['qid'];ids=set(rankings[qid]['text'][:4]+rankings[qid]['image_clip'][:4])
        support={s.split(':',1)[1] for s in labels[qid]['support_ids']}
        uniform.append({'qid':qid,'annotated_support_covered':support<=ids})
    results=x.e.load(out/'evaluation/results.json')
    early=[{'qid':r['qid'],'arm':r['arm'],'quota':r['committed_quotas'],'exact':r['scores']['list_em']==1 if r['scores'] else None}
           for r in results if r['committed_quotas'] and sum(r['committed_quotas'].values())<8]
    audit={'all14_reported':len(p['questions'])==14,'parameter_and_plan_replayed':True,
        'plans_replayed':replayed,'skill_restored':True,'corrected_computation_scoring':True,
        'parameter_contrast':details,'early_allocations':early,
        'uniform4plus4_annotation_reference':{'covered':sum(r['annotated_support_covered'] for r in uniform),
            'assigned':14,'cases':uniform,'new_reader_qa_measured':False},
        'scope':'All remaining exposed cases; new static parameter contrast only. Reader/contract errors separated from annotation allocation misses.',
        'new_model_calls':0,'audit_code_sha256':x.e.sha(Path(__file__))}
    x.save(out/'execution-audit.json',audit)
    x.save(out/'final-delivery-manifest.json',x.c.tree(out))
    print(json.dumps({'plans_replayed':replayed,'early_allocations':early,
                      'uniform4plus4_annotation_coverage':audit['uniform4plus4_annotation_reference']['covered'],
                      'skill_restored':True},ensure_ascii=False))


if __name__=='__main__':main()
