"""Replay the frozen expansion and report every assigned case, without inference."""
import json
from collections import Counter
from pathlib import Path
import mmqa_metadata_expansion14 as x


def main():
    x.bind(); p=x.verify(); out=x.OUT
    assert x.e.load(out/'status.json')['phase'] in ('complete','partial_shared_failure')
    for directory, manifest in [(out,'delivery-manifest.json'),(x.PILOT,'final-delivery-manifest.json'),
        (x.pilot.METADATA,'delivery-manifest.json'),(x.pilot.old.PARENT,'delivery-manifest.json'),
        (x.pilot.old.ACTIVE,'delivery-manifest.json')]:
        for name,digest in x.e.load(directory/manifest).items():
            assert x.e.sha(directory/name)==digest, (str(directory),name)
    assert x.c.tree(x.c.INSTALLED)==p['skill_isolation']['hashes'] and not x.HOLD.exists()
    frozen_population=x.e.load(x.pilot.old.PARENT/'protocol.json')['questions']
    prior_qids=[q['qid'] for q in x.e.load(x.PILOT/'protocol.json')['questions']]
    assert p['questions']==x.select_remaining(frozen_population,prior_qids)
    results=x.e.load(out/'evaluation/results.json')
    assert [r['qid'] for r in results]==[q['qid'] for q in p['questions']]
    labels=x.e.load(x.pilot.old.PARENT/'labels-audit-only.json')
    ranks=x.e.load(x.e.RANKS)
    diagnostics=[]; replayed=0
    for row in results:
        qid=row['qid']; previous=None; expected_depths={'text':2,'image':2}; decisions=[]
        for f in sorted((out/'steps'/qid).glob('*.json')):
            step=x.e.load(f); job=step['job_id']; data=x.e.load(x.WORK/job/'input.json')
            assert data['observed_prefix_depths']==expected_depths
            expected,_,_=x.pilot.make_payload(qid,row['question'],expected_depths,data['frozen_requirements'])
            if previous:
                source=previous['controller']['source']
                expected.update(previous_decision=previous['response'],
                    new_observation_ids=[('T' if source=='text' else 'I')+f'{expected_depths[source]:02d}'])
            assert expected==data, (qid,job,'selector materialization')
            receipt=x.e.load(out/'calls'/job/'validated.json')
            assert receipt['response']==step['response']
            control=x.next_action(step['response'],data)
            assert control==step['controller']; replayed+=1
            decisions.append({'observed':dict(expected_depths),'action':control['action'],
                'next_source':control.get('source'),'target_need_ids':control.get('target_requirement_ids',[]),
                'allocation_reason':step['response'].get('allocation_reason'),
                'new_observation_feedback':step['response'].get('feedback',[])})
            if control['action']=='read_one':expected_depths=control['next_observed_prefix_depths']
            previous=step
        if row['pipeline_status']=='completed':
            assert row['quotas']==expected_depths
            assert row['response']==x.e.load(out/'calls'/row['reader_job']/'validated.json')['response']
            assert len(decisions)<=4 and sum(expected_depths.values())<=8
        support={s.split(':',1)[1] for s in labels[qid]['support_ids']}
        minimum={}; unranked=set(support)
        for source,key in [('text','text'),('image','image_clip')]:
            positions={doc:i+1 for i,doc in enumerate(ranks[qid][key])}
            own=support & positions.keys(); unranked-=own
            minimum[source]=max([2]+[positions[d] for d in own])
        feasible=not unranked and sum(minimum.values())<=8
        if row['scores'] is None:category='pipeline_incomplete'
        elif row['scores']['list_em']==1:category='exact_correct'
        elif row['support_covered']:
            category='annotated_support_covered_but_abstained' if not row['answers'] else 'annotated_support_covered_but_not_exact'
        elif feasible:category='missed_annotated_support_despite_feasible_prefix'
        else:category='annotated_support_unreachable_with_initial2plus2_and_cap8'
        route=[d['next_source'] for d in decisions if d['next_source'] is not None]
        switches=sum(a!=b for a,b in zip(route,route[1:]))
        diagnostics.append({'qid':qid,'question':row['question'],'category':category,
            'pipeline_status':row['pipeline_status'],'final_quotas':row.get('quotas'),
            'answers':row['answers'],'scores':row['scores'],
            'annotated_support_covered':row['support_covered'],
            'uniform4plus4_annotated_support_covered':row['uniform4plus4_annotated_support_covered'],
            'minimum_prefix_depths_for_annotated_support':minimum,
            'unranked_annotated_support_ids':sorted(unranked),
            'annotated_support_feasible_under_committed_initial_prefix':feasible,
            'routing_source_sequence':route,'routing_source_switches':switches,'decisions':decisions})
    complete=[r for r in diagnostics if r['pipeline_status']=='completed']
    gains=[r['qid'] for r in complete if r['annotated_support_covered'] and not r['uniform4plus4_annotated_support_covered']]
    losses=[r['qid'] for r in complete if not r['annotated_support_covered'] and r['uniform4plus4_annotated_support_covered']]
    audit={'all_assigned_cases_reported':len(diagnostics),'accepted_selector_decisions_replayed':replayed,
        'case_categories':dict(Counter(r['category'] for r in diagnostics)),
        'completed_quota_distribution':dict(Counter(f"{r['final_quotas']['text']}+{r['final_quotas']['image']}" for r in complete)),
        'completed_cases_with_expansion':sum(bool(r['routing_source_sequence']) for r in complete),
        'completed_cases_with_source_switch':sum(r['routing_source_switches']>0 for r in complete),
        'support_coverage_gains_vs_uniform4plus4':gains,'support_coverage_losses_vs_uniform4plus4':losses,
        'skill_restored':True,'frozen_inputs_and_code_verified':True,
        'interpretation_limits':['These14 cases were previously exposed development questions.',
            'Prior2 pilot cases must be reported separately.',
            'Coverage and minimum prefix depths use annotations only after inference was sealed; they are diagnostics, not deployed features.',
            'Annotated supports need not be the only valid evidence; an unreachable label does not prove the question unanswerable.',
            'Uniform4+4 support coverage is not a fresh QA baseline.',
            'Without a matched no-metadata run on these14 or an ordinary metadata-aware controller, neither metadata causal benefit nor LLM superiority is established.',
            'Native titles consume no raw slots but have separately measured token/exposure costs.'],
        'new_model_calls':0}
    x.save(out/'case-diagnostics.json',diagnostics)
    x.save(out/'execution-audit.json',audit)
    x.save(out/'interpretation.json',{'summary':x.e.load(out/'evaluation/summary.json'),
        'audit':audit,'audit_code_sha256':x.e.sha(Path(__file__))})
    x.save(out/'final-delivery-manifest.json',x.c.tree(out))
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':main()
