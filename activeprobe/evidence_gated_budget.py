"""Conservative evidence-gated replanning, without label access or new scores.

A cited state transition is a model assertion, not verified semantic truth.
The gate verifies its provenance and connection to a quota change. A rejected
update executes the previous valid plan to completion without more feedback.
This explicit fallback makes archived-prefix replay possible up to divergence.
"""
from copy import deepcopy

from activeprobe.budget_failure_recovery import validate_final_prefix
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_prefix_budget import READY, condition_maps, features, validate
from activeprobe.observed_budget_loop import commit_batch, validate_observation_update


def remaining_plan(previous, observed):
    """Keep the previous action order and trim only already committed reads."""
    plan, state = previous['plan'], previous['state']
    if plan['action'] != 'read_planned_prefixes':
        raise ValueError('A continuing predecessor plan is required')
    quotas = validate_final_prefix(plan['quotas'], observed,
                                  state['total_candidate_budget'], state['queue_lengths'])
    cursor, steps = dict(observed), []
    for step in plan['steps']:
        old = step['selected']
        source, end = old['source'], old['end_rank']
        if end <= cursor[source]:
            continue
        start = cursor[source] + 1
        steps.append({'planned_depths_before': dict(cursor),
                      'selected': {'source': source, 'start_rank': start,
                                   'end_rank': end, 'raw_cost': end - start + 1},
                      'reason': 'retain_previous_plan_after_evidence_gate'})
        cursor[source] = end
    if cursor != quotas:
        raise ValueError('Previous plan does not reach its quotas')
    return {'action': 'read_planned_prefixes' if steps else 'stop',
            'reason': 'evidence_gate_retains_previous_plan', 'quotas': quotas,
            'steps': steps, 'forecast_is_not_evidence': True,
            'observed_state_changed': False}


def _check_plan(allocation):
    state, plan = allocation['state'], allocation['plan']
    validate_final_prefix(plan['quotas'], state['observed_prefix_depths'],
                          state['total_candidate_budget'], state['queue_lengths'])
    if plan['action'] == 'read_planned_prefixes':
        commit_batch(state, plan, max(1, state['total_candidate_budget']))
    elif plan['action'] in ('stop', 'review'):
        if plan['quotas'] != state['observed_prefix_depths']:
            raise ValueError('Terminal proposal must use the observed prefix')
        if plan['action'] == 'stop' and plan.get('reason') == 'observed_conditions_declared_sufficient':
            if not all(c['status'] in READY for h in state['hypotheses'] for c in h['conditions']):
                raise ValueError('Sufficiency stop has unresolved conditions')
            if len(state['hypotheses']) > 1 and not state.get('answer_consistent', False):
                raise ValueError('Sufficiency stop has unresolved alternatives')
        elif plan['action'] == 'stop':
            reason = plan.get('reason')
            if reason == 'budget_exhausted':
                if sum(state['observed_prefix_depths'].values()) != state['total_candidate_budget']:
                    raise ValueError('Budget is not exhausted')
            elif reason == 'queues_exhausted':
                if state['observed_prefix_depths'] != state['queue_lengths']:
                    raise ValueError('Queues are not exhausted')
            elif reason != 'evidence_gate_retains_previous_plan':
                raise ValueError('Unknown stop reason')
    else:
        raise ValueError('Unknown proposal action')


def _protected_routes(previous, observed):
    """Only endpoints the old plan chose using visible semantic metadata.

    Rank alone does not create a protected route; no gold rank is consulted.
    """
    state, parameters, preview = (previous[k] for k in ('state', 'parameters', 'preview'))
    requirements = {r['id']: r for r in state['requirements']}
    endpoints = {(s['selected']['source'], s['selected']['end_rank']) for s in previous['plan']['steps']}
    routes = []
    for source, rank in sorted(endpoints):
        if rank <= observed[source]:
            continue
        row = next((r for r in preview[source] if r['rank'] == rank), None)
        if row is None:
            continue
        for hid, cells in condition_maps(state).items():
            for rid, condition in cells.items():
                parameter = parameters['hypotheses'][hid][rid]
                if (condition['status'] not in ('open', 'conflicted')
                        or requirements[rid]['kind'] == 'computation'
                        or parameter['source_affinity'][source] == 'none'):
                    continue
                f = features(row, source, rid, parameter)
                bound = title_key(row['title']) in {title_key(t) for t in parameter['entity_titles']}
                if bound or f['scope_match'] or f['cross_source_match']:
                    routes.append({'hypothesis_id': hid, 'requirement_id': rid,
                                   'source': source, 'rank': rank, 'title': row['title']})
    return routes


def gate_update(previous, proposed, committed, config, evidence_events=None):
    """Return an executable allocation plus an auditable acceptance decision.

    Optional explicit model events have kind candidate_rejected/path_rejected,
    hypothesis_id, evidence_ids, explanation; path events also require
    requirement_id/source/rank/title. References must include newly read IDs.
    These optional claims can accompany the existing feedback call; absence
    never licenses interpreting missing evidence as a rejected candidate.
    """
    for allocation in (previous, proposed):
        validate(allocation['state'], allocation['parameters'], allocation['preview'], config)
        _check_plan(allocation)
    if previous['plan']['action'] != 'read_planned_prefixes':
        raise ValueError('Cannot replan a stopped predecessor')
    expected = commit_batch(previous['state'], previous['plan'], len(committed['records']))
    if any(expected[k] != committed[k] for k in ('before', 'after', 'records', 'action')):
        raise ValueError('Feedback did not follow the previous plan')
    transition = validate_observation_update(previous['state'], proposed['state'], committed)
    new_ids = set(transition['new_evidence_ids'])
    visible = {r['id'] for r in proposed['state']['records']}
    old, new = condition_maps(previous['state']), condition_maps(proposed['state'])
    needs = {r['id']: r for r in previous['state']['requirements']}
    routes = _protected_routes(previous, committed['after'])
    explicit, rejected = [], set()
    for event in evidence_events or []:
        if event.get('kind') not in ('candidate_rejected', 'path_rejected'):
            raise ValueError('Unknown evidence event')
        hid = event.get('hypothesis_id')
        refs = event.get('evidence_ids', [])
        if (hid not in old or not isinstance(refs, list) or len(refs) != len(set(refs))
                or not set(refs) <= visible or not set(refs) & new_ids
                or not isinstance(event.get('explanation'), str) or not event['explanation'].strip()):
            raise ValueError('Rejection requires a known candidate and new observed evidence')
        if event['kind'] == 'candidate_rejected':
            if hid in new and not any(c['status'] == 'conflicted' for c in new[hid].values()):
                raise ValueError('Candidate rejection contradicts unchanged candidate state')
            rejected.add(hid)
        elif not any(all(event.get(k) == route[k] for k in route) for route in routes):
            raise ValueError('Path rejection must identify a protected visible route')
        explicit.append(deepcopy(event))

    events = []
    for hid, cells in new.items():
        for rid, after in cells.items():
            before = old.get(hid, {}).get(rid)
            fresh = sorted(set(after['evidence_ids']) & new_ids)
            if not fresh or needs[rid]['kind'] == 'computation':
                continue
            kind = None
            if before is None:
                kind = 'new_candidate'
            elif before['status'] != after['status']:
                if after['status'] == 'supported':
                    kind = 'resolved'
                elif after['status'] in ('open', 'conflicted'):
                    kind = 'reopened_or_conflicted'
            else:
                p0 = previous['parameters']['hypotheses'][hid][rid]
                p1 = proposed['parameters']['hypotheses'][hid][rid]
                if {title_key(t) for t in p0['entity_titles']} != {title_key(t) for t in p1['entity_titles']}:
                    kind = 'binding_changed'
            if kind:
                events.append({'kind': kind, 'hypothesis_id': hid, 'requirement_id': rid,
                               'evidence_ids': fresh, 'before': before['status'] if before else None,
                               'after': after['status'], 'sources': list(needs[rid]['sources'])})

    q0, q1 = previous['plan']['quotas'], proposed['plan']['quotas']
    increased = {s for s in q0 if q1[s] > q0[s]}
    decreased = {s for s in q0 if q1[s] < q0[s]}
    resolved = {(e['hypothesis_id'], e['requirement_id']) for e in events if e['kind'] == 'resolved'}
    lost = []
    for route in routes:
        if q1[route['source']] >= route['rank']:
            continue
        hid, rid = route['hypothesis_id'], route['requirement_id']
        expressly_rejected = any(e['kind'] == 'path_rejected'
                                 and all(e.get(k) == v for k, v in route.items()) for e in explicit)
        if hid not in rejected and (hid, rid) not in resolved and not expressly_rejected:
            lost.append(route)
    relevant = [e for e in events if (
        e['kind'] == 'resolved' and set(e['sources']) & decreased
        or e['kind'] in ('reopened_or_conflicted', 'new_candidate', 'binding_changed')
        and set(e['sources']) & increased)]
    relevant_explicit = [e for e in explicit if (
        e['kind'] == 'path_rejected' and e['source'] in decreased
        or e['kind'] == 'candidate_rejected' and any(
            set(needs[rid]['sources']) & decreased for rid in old[e['hypothesis_id']]))]
    reasons = []
    if set(old) - set(new) - rejected:
        reasons.append('candidate_removed_without_new_rejection_evidence')
    if any(h not in old and not any(e['hypothesis_id'] == h for e in events) for h in new):
        reasons.append('candidate_added_without_new_evidence')
    if proposed['plan']['action'] == 'review':
        reasons.append('review_retains_previous_plan')
    if q0 != q1 and not relevant and not relevant_explicit:
        reasons.append('quota_change_without_relevant_new_evidence')
    if lost:
        reasons.append('unresolved_planned_route_would_be_abandoned')
    accepted = not reasons
    allocation = deepcopy(proposed)
    if not accepted:
        allocation['plan'] = remaining_plan(previous, committed['after'])
        _check_plan(allocation)
    return {'allocation': allocation,
            'decision': 'accept' if accepted else 'retain_and_finish',
            'finish_without_more_feedback': not accepted,
            'audit': {'reasons': reasons, 'new_evidence_ids': sorted(new_ids),
                      'events': events, 'explicit_events': explicit,
                      'relevant_events': relevant, 'protected_routes': routes,
                      'abandoned_routes_without_support': lost,
                      'previous_quotas': deepcopy(q0), 'proposed_quotas': deepcopy(q1),
                      'selected_quotas': deepcopy(allocation['plan']['quotas']),
                      'semantic_correctness_verified': False,
                      'uses_gold_labels': False, 'additional_model_calls': 0}}
