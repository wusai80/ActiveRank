"""LLM chooses a source for an unresolved need; the host counts prefix budget."""
from activeprobe.conditional_evidence import validate_conditional_response
from activeprobe.guarded_prefix_budget import validate_state, resource_stop


def next_action(response, payload):
    available = validate_state(payload)
    terminal = resource_stop(payload)
    if terminal:
        return {'action':'stop','reason':terminal,
                'final_quotas':dict(payload['observed_prefix_depths'])}
    # Keep raw decisions untouched. Legacy bookkeeping validation receives only
    # host-derived quotas, which are never generated or summed by the model.
    forbidden = {'quotas','stopping_status','changed_quota','remaining_budget','used_budget'}
    if forbidden & set(response):
        raise ValueError('Budget fields belong to the host, not the model')
    observed = dict(payload['observed_prefix_depths'])
    view = dict(response, quotas=observed)
    report = validate_conditional_response(view, payload, budget=sum(observed.values()))
    if response['requirements'] != payload['frozen_requirements']:
        raise ValueError('Frozen requirements changed')
    needs = {n['id']:n for n in payload['frozen_requirements']}
    targets = response.get('target_requirement_ids')
    if not isinstance(targets,list) or not all(isinstance(n,str) and n in needs for n in targets) or len(set(targets)) != len(targets):
        raise ValueError('Invalid target requirement IDs')
    if 'previous_decision' in payload:
        feedback=response.get('feedback');expected=set(payload['new_observation_ids']);seen=set()
        if not isinstance(feedback,list) or len(feedback)!=len(expected):
            raise ValueError('Account for every new observation')
        for row in feedback:
            eid=row.get('evidence_id');refs=row.get('requirement_ids')
            if eid not in expected or eid in seen: raise ValueError('Invalid feedback evidence')
            seen.add(eid)
            if row.get('impact') not in ('closed_gap','contradiction','supports_existing','irrelevant','ambiguous'):
                raise ValueError('Invalid feedback impact')
            if not isinstance(refs,list) or not all(isinstance(n,str) and n in needs for n in refs) or len(set(refs))!=len(refs):
                raise ValueError('Invalid feedback requirement IDs')
            if not refs and row['impact']!='irrelevant':raise ValueError('Missing affected need')
            if not isinstance(row.get('summary'),str) or not row['summary'].strip():raise ValueError('Missing observation summary')
    base={'observed_prefix_depths':observed,'candidate_records_consumed':sum(observed.values()),
          'remaining_candidate_budget':payload['total_candidate_budget']-sum(observed.values()),
          'budget_calculated_by':'host','semantic_truth_verified':False}
    action=response.get('action')
    if action=='stop_sufficient':
        all_ready=all(h['id'] in report['joint_evidence_ready_hypotheses'] for h in response['hypotheses'])
        if not all_ready or targets or response.get('probe_source') is not None:
            raise ValueError('Sufficient stop needs complete visible conditions and no next-source target')
        return dict(base,action='stop',reason='visible_conditions_declared_sufficient',final_quotas=observed)
    if action!='read_next':raise ValueError('Unknown source-routing action')
    source=response.get('probe_source')
    if source not in available or not targets:raise ValueError('Choose an available source and an unresolved need')
    open_needs={rid for branches in report['open_requirements_by_hypothesis_and_source'].values() for rid in branches[source]}
    if not set(targets)<=open_needs:raise ValueError('Next source must target needs still open in that source')
    after=dict(observed);after[source]+=1
    assert sum(after.values())<=payload['total_candidate_budget']
    return dict(base,action='read_one',source=source,target_requirement_ids=targets,
                next_observed_prefix_depths=after,reason='llm_routes_from_visible_needs')
