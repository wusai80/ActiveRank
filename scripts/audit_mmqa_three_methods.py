"""Restore the requested two baselines; do not relabel recovery heuristics.

B30 aggregation cohorts: main archived comparison. B40/B50 recovery11:
reference baselines from initial2+2, explicitly different from recovery path.
No inference, refitting, or changes to existing experiment artifacts.
"""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.need_conditioned_online import plan
from activeprobe.aggregate_once import pack
from activeprobe.metadata_jump_probe import select
from activeprobe.conditional_acquisition import state_hash

OUT=ROOT/'outputs/mmqa-three-methods-corrected-20261126'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
SOURCES=('text','image')


def baseline_plans(initial,timeline,cfg,budget):
    state=deepcopy(initial['state']);state['total_candidate_budget']=budget
    priorities=deepcopy(initial.get('priorities'))
    assert initial.get('acquisition') is None, 'Initial baseline must not inherit online acquisition judgments'
    if priorities is not None:
        assert priorities['checkpoint_hash']==state_hash(initial['state'],initial['parameters'])
        # Explicit offline budget-only counterfactual, not a new model annotation.
        # Preserve all semantic fields and priority values; record changed provenance.
        priorities['checkpoint_hash']=state_hash(state,initial['parameters'])
        if budget!=initial['state']['total_candidate_budget']:
            priorities['provenance']='offline_budget_only_rebase_of_verified_initial_priority_values'
    initial_plan=plan(state,initial['parameters'],timeline,cfg,
        None,priorities)
    # The original controller determines source quotas once; no online evidence updates.
    quotas=initial_plan['paid_counts']
    equal={s:min(budget//2,sum(r['action']=='read' for r in rows)) for s,rows in timeline.items()}
    result={}
    for name,counts in [('equal_fixed',equal),('llm_initial_fixed',quotas)]:
        ids={s:[r['id'] for r in timeline[s] if r['action']=='read'][:counts[s]] for s in SOURCES}
        result[name+'_prefix']=pack(timeline,ids)
        jump=select(timeline,counts,cfg)
        result[name+'_jump']=pack(timeline,{s:jump[s]['read_ids'] for s in SOURCES})
    return result,initial_plan


def main():
    assert not OUT.exists();OUT.mkdir()
    pins={Path(__file__)};rows=[]
    def read(p):pins.add(p);return load(p)
    def write(name,obj):
        with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')
    new=ROOT/'outputs/mmqa-aggregate30-run-20261126'
    prior=ROOT/'outputs/mmqa-confirmation37-run-20261125'
    pilot=ROOT/'outputs/mmqa-aggregate-once8-20261126'
    np=read(new/'protocol.json');pp=read(pilot/'protocol.json')
    for cohort,entries,run,cfg in [
        ('fresh30',np['questions'],new,np['config']),
        ('exposed_pilot8',read(pilot/'prepared-plans.json'),prior,pp['config'])]:
        for q in entries:
            qid=q['qid'];initial=read(run/'initial'/f'{qid}.json')
            timeline=read(run/'timelines'/f'{qid}.json')
            terminal=read(new/'terminal'/f'{qid}.json') if cohort=='fresh30' else read(pilot/'terminal'/f"{q['job']}.json")
            controls,initial_plan=baseline_plans(initial,timeline,cfg,30)
            # Replaying the original initial head must reproduce archived B30 quotas.
            assert initial_plan['paid_counts']==terminal['methods']['static_jump']['paid_counts']
            assert all(set(controls['llm_initial_fixed_jump']['selected_doc_ids'][s])==
                       set(terminal['methods']['static_jump']['selected_doc_ids'][s]) for s in SOURCES)
            controls['ours_dynamic_jump']=terminal['methods']['joint_dynamic']
            rows.append(dict(cohort=cohort,budget=30,index=q['index'],qid=qid,question=q['question'],
                timeline=timeline,methods=controls,initial_reason=initial_plan['reason']))
    recovery=ROOT/'outputs/mmqa-jump-recovery11-20261126'
    rp=read(recovery/'protocol.json')
    for j in rp['jobs']:
        run=ROOT/'outputs'/('mmqa-wide64-dynamic-20261124' if j['batch']=='original64' else 'mmqa-aggregate30-run-20261126')
        qid=j['qid'];initial=read(run/'initial'/f'{qid}.json');cfg=read(run/'protocol.json')['config']
        timeline=read(run/'timelines'/f'{qid}.json');t=read(recovery/'terminal'/f"{j['job']}.json")
        controls,initial_plan=baseline_plans(initial,timeline,cfg,j['budget'])
        controls['ours_dynamic_jump']=t['methods']['joint_dynamic']
        # Selection eligibility unchanged by previous feedback; routing cues may differ.
        spec=read(recovery/'prepared'/f"{j['job']}.json")
        for s in SOURCES:
            assert [{k:r.get(k) for k in ('id','doc_id','action','representative')} for r in timeline[s]]==[
                {k:r.get(k) for k in ('id','doc_id','action','representative')} for r in spec['timeline'][s]]
        rows.append(dict(cohort='recovery11_reference',budget=j['budget'],index=j['index'],batch=j['batch'],
            qid=qid,question=j['question'],timeline=timeline,methods=controls,initial_reason=initial_plan['reason']))
    pins.update(ROOT/'activeprobe'/n for n in ('need_conditioned_online.py','aggregate_once.py','metadata_jump_probe.py'))
    write('protocol.json',dict(new_model_calls=0,training=False,metadata_horizon=36,
        main_methods=['equal_fixed_prefix','llm_initial_fixed_prefix','ours_dynamic_jump'],
        matched_jump_controls=['equal_fixed_jump','llm_initial_fixed_jump'],
        equal_definition='B/2 retained-record slots per source, no transfer of unused capacity; common frozen filters and exact-alias identity.',
        initial_definition='Original frozen v4 head using archived initial LLM needs/parameters/priorities, one allocation at requested total budget; no feedback or proportional quota extrapolation. Initial sufficiently-supported early stops retained.',
        ours_definition='Archived actual single-LLM aggregation, candidate priorities, stop and source-quota updates; no fresh calls in this audit.',
        budget_rebase='B40/B50 initial controls reuse cached initial judgments and re-evaluate the existing head with the requested budget. Verify original priority checkpoint hash, copy unchanged values and explicitly rebind hash/provenance to the budget-only counterfactual. No acquisition or semantic field changes; no claim of newly elicited B40/B50 initial judgments.',
        B30_scope='38 unique questions: exposed pilot8 and question-new30 reported separately. Same initial2+2 state, rankings, filters and B30 ceiling. Main baseline controls follow retained native order; supplementary controls share the cheap jump selector.',
        recovery_scope='11 label-selected cases, each atB40/B50. Controls start at initial2+2, while ours resumes its historical B30-selected state and now observes all selected records. These reference rows are not a fresh common-start policy trial and must not replace the matched-recovery ablation result.',
        alias_contract='Exact aliases anywhere inH36 count only when their representative is selected, equally for all controls. This may differ from older raw-prefix scan-local alias bookkeeping.',
        costs='Selected candidate records only; existing LLM inference costs not erased or equated across methods.',
        input_hashes={str(p):sha(p) for p in sorted(pins)}))
    write('plans.json',rows);write('selection-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))
    ids={r['qid'] for r in rows}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    results=[];checks=0
    for r in rows:
        support={s:{e['doc_id'] for e in gold[r['qid']] if e['doc_part']==s} for s in SOURCES}
        outcomes={}
        for m,selection in r['methods'].items():
            assert sum(selection['paid_counts'].values())<=r['budget']
            for s in SOURCES:
                byid={x['id']:x for x in r['timeline'][s]};chosen=selection['details'][s]['read_ids']
                assert len(chosen)==len(set(chosen))==selection['paid_counts'][s]
                assert set(x['id'] for x in r['timeline'][s][:2])<=set(chosen)
                assert all(byid[x]['action']=='read' for x in chosen)
                docs={byid[x]['doc_id'] for x in chosen}
                docs|={x['doc_id'] for x in r['timeline'][s] if x['action']=='exact_alias' and x['representative'] in chosen}
                assert docs==set(selection['selected_doc_ids'][s]);checks+=1
            outcomes[m]=dict(covered=all(w<=set(selection['selected_doc_ids'][s]) for s,w in support.items()),
                            paid_counts=selection['paid_counts'])
        results.append(dict(**{k:v for k,v in r.items() if k not in ('timeline','methods')},outcomes=outcomes))
    summary={}
    for group,subset in [('fresh30_B30',[r for r in results if r['cohort']=='fresh30']),
        ('pilot8_B30',[r for r in results if r['cohort']=='exposed_pilot8']),
        ('combined38_B30',[r for r in results if r['budget']==30]),
        ('recovery11_B40_reference',[r for r in results if r['budget']==40]),
        ('recovery11_B50_reference',[r for r in results if r['budget']==50])]:
        summary[group]=dict(questions=len(subset),methods={m:dict(covered=sum(r['outcomes'][m]['covered'] for r in subset),
            paid=sum(sum(r['outcomes'][m]['paid_counts'].values()) for r in subset)) for m in results[0]['outcomes']},
            paired_vs_ours={m:dict(wins=[dict(cohort=r['cohort'],index=r['index']) for r in subset if r['outcomes']['ours_dynamic_jump']['covered'] and not r['outcomes'][m]['covered']],
                losses=[dict(cohort=r['cohort'],index=r['index']) for r in subset if not r['outcomes']['ours_dynamic_jump']['covered'] and r['outcomes'][m]['covered']])
                for m in results[0]['outcomes'] if m!='ours_dynamic_jump'})
    write('results.json',results);write('summary.json',summary)
    assert all(sha(Path(p))==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(input_hashes_unchanged=True,independent_source_checks=checks,
        archived_B30_initial_quotas_and_jump_sets_reproduced=38,unique_B30_questions=len({r['qid'] for r in results if r['budget']==30}),
        new_model_calls=0,plans_sealed_before_labels=True))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
