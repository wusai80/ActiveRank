"""Schedule an observation batch before a bounded semantic review.

Only ordinary native-title cues and frozen open needs determine timing. This
module does not call a model, change semantics, replan, refund reads, or consume
gold labels. A caller must obtain fresh feedback before using a new trajectory.
"""
from math import floor
from activeprobe.need_conditioned_online import entity_key
from activeprobe.online_evidence_feedback import commit


def _observed(state):
    scan=dict(state.get('observed_scan_depths',state['observed_prefix_depths']))
    paid=dict(state.get('observed_paid_counts',state['observed_prefix_depths']))
    return scan,paid


def _open_parameters(state,parameters):
    needs={r['id']:r for r in state['requirements']}
    result={s:[] for s in state['observed_prefix_depths']}
    for h in state['hypotheses']:
        for c in h['conditions']:
            rid=c['requirement_id']
            if c['status'] not in ('open','conflicted') or needs[rid]['kind']=='computation':continue
            p=parameters['hypotheses'][h['id']][rid]
            for s in result:
                if s in needs[rid]['sources'] and p['source_affinity'][s]!='none':
                    result[s].append((h['id'],rid,p))
    return result


def next_feedback(state,parameters,planned,timelines,feedback_used,config):
    """Return one next review point on the existing plan, or execute to finish.

    Returns a real filtered-ledger commit. Its semantic conditions are unchanged.
    A review request is not evidence sufficiency and does not ensure improvement.
    """
    assert type(feedback_used) is int and feedback_used>=0
    assert type(config['max_feedback_calls']) is int and config['max_feedback_calls']>0
    assert type(config['minimum_new_paid']) is int and config['minimum_new_paid']>0
    assert type(config['minimum_remaining_paid']) is int and config['minimum_remaining_paid']>0
    assert 0<config['fallback_spend_fraction']<1
    scan,paid=_observed(state);cap=state['total_candidate_budget'];remaining=cap-sum(paid.values())
    assert remaining>=0
    def finish(reason):
        committed=commit(state,planned,timelines,max(1,remaining))
        return dict(action='finish',reason=reason,feedback_used=feedback_used,commit=committed,
            cue_events=[],model_call_required=False,semantic_state_changed=False)
    if feedback_used>=config['max_feedback_calls']:return finish('feedback_call_cap')
    open_parameters=_open_parameters(state,parameters)
    if not any(open_parameters.values()):return finish('no_open_retrievable_need')
    if remaining<config['minimum_new_paid']+config['minimum_remaining_paid']:
        return finish('insufficient_replanning_budget')
    deadline=min(remaining-config['minimum_remaining_paid'],
        max(config['minimum_new_paid'],floor(remaining*config['fallback_spend_fraction'])))
    seen={s:{entity_key(r['title']) for r in timelines[s][:scan[s]] if r['action']=='read'} for s in timelines}
    cursor=dict(scan);events=[];count=0
    planned_new=sum(planned['paid_counts'].values())-sum(paid.values())
    assert planned_new>=0
    for step in planned['steps']:
        s=step['selected']['source'];end=step['selected']['end_rank']
        for row in timelines[s][cursor[s]:end]:
            cursor[s]=row['rank']
            if row['action']!='read':continue
            count+=1;key=entity_key(row['title']);links=[]
            if key and key not in seen[s]:
                for hid,rid,p in open_parameters[s]:
                    channels=p['cue_channels'];reasons=[]
                    if 'table' in channels and row.get('scope_match',False):reasons.append('table_scope')
                    if 'question' in channels and row.get('question_match',False):reasons.append('question_title')
                    # Only prior actual records or records committed in this
                    # batch can provide a complementary-source title match.
                    cross=row.get('cross_source_match',False) or any(key in seen[o] for o in seen if o!=s)
                    if 'observed_entity' in channels and cross:reasons.append('observed_other_source')
                    if key in {entity_key(t) for t in p['entity_titles']}:reasons.append('native_binding')
                    if reasons:links.append(dict(hypothesis_id=hid,requirement_id=rid,reasons=reasons))
            seen[s].add(key)
            if links:events.append(dict(source=s,id=row['id'],rank=row['rank'],title=row['title'],
                new_paid_position=count,need_links=links))
            if count<config['minimum_new_paid']:continue
            if count>=planned_new:return finish('current_plan_complete')
            if remaining-count<config['minimum_remaining_paid']:return finish('insufficient_replanning_budget')
            if events or count>=deadline:
                committed=commit(state,planned,timelines,count)
                assert committed['new_paid']==count
                ids={r['id'] for r in committed['state']['records']}
                assert all(e['id'] in ids for e in events)
                return dict(action='review',reason='new_native_routing_cue' if events else 'remaining_budget_checkpoint',
                    feedback_used=feedback_used,commit=committed,cue_events=events,
                    deadline_new_paid=deadline,remaining_paid=remaining-count,
                    model_call_required=True,semantic_state_changed=False)
    return finish('current_plan_complete')
