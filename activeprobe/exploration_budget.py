"""Grounded prefix retention plus heuristic allocation of exploration slots.

No unseen-record relevance predictions and no quota-grid search. Ordinal scores
are policy weights, not calibrated probabilities or information gains.
"""
LEVELS = {'none': 0, 'low': 1, 'medium': 2, 'high': 3}


def validate(model, payload, capacities, budget=8):
    needs = model['needs']
    assert 1 <= len(needs) <= 6
    ids = {n['id'] for n in needs}
    assert len(ids) == len(needs)
    for n in needs:
        assert isinstance(n['description'], str) and n['description'].strip()
        assert n['state'] in ('resolved', 'missing', 'ambiguous')
    states = {n['id']: n['state'] for n in needs}
    queues = model['queues']
    assert set(queues) == set(capacities)
    assert type(budget) is int and len(queues) <= budget <= sum(capacities.values())
    observed = {lib: {} for lib in queues}
    for doc in payload['documents'] + payload['images']:
        observed[doc['library']][doc['id']] = doc['rank']
    anchors = {}
    for lib, q in queues.items():
        assert type(capacities[lib]) is int and capacities[lib] >= 1
        assert q['action'] in ('explore', 'inspect_existing', 'sufficient', 'reroute')
        assert q['direction'] in ('low', 'medium', 'high')
        assert q['priority'] in LEVELS
        assert isinstance(q['reason'], str) and q['reason'].strip()
        for field in ('anchor_ids', 'search_need_ids', 'read_need_ids'):
            assert isinstance(q[field], list) and len(q[field]) == len(set(q[field]))
        assert set(q['anchor_ids']) <= set(observed[lib])
        for field in ('search_need_ids', 'read_need_ids'):
            assert set(q[field]) <= ids
            assert all(states[n] != 'resolved' for n in q[field])
        if q['action'] == 'explore':
            assert q['search_need_ids'] and LEVELS[q['priority']] > 0
        else:
            assert not q['search_need_ids'] and q['priority'] == 'none'
        if q['action'] == 'inspect_existing':
            assert q['read_need_ids']
        anchors[lib] = max([1] + [observed[lib][d] for d in q['anchor_ids']])
        assert anchors[lib] <= capacities[lib]
    # Do not silently discard observed evidence in an infeasible abstraction.
    assert sum(anchors.values()) <= budget, 'Grounded prefix floors exceed budget'
    return anchors


def allocate(model, payload, capacities, budget=8):
    floors = validate(model, payload, capacities, budget)
    quotas = floors.copy()
    weights = {lib: LEVELS[q['priority']] * LEVELS[q['direction']]
               if q['action'] == 'explore' else 0
               for lib, q in model['queues'].items()}
    steps = []
    while sum(quotas.values()) < budget:
        available = [lib for lib in sorted(quotas) if quotas[lib] < capacities[lib]]
        scores = {lib: weights[lib] / (1 + quotas[lib] - floors[lib]) for lib in available}
        if max(scores.values()) > 0:
            chosen = max(available, key=lambda lib: (scores[lib], -quotas[lib]))
            kind = 'exploration'
        else:
            # Equal-size comparison still requires B records; label filler
            # explicitly rather than attributing it to model-estimated value.
            chosen = min(available, key=lambda lib: (quotas[lib], lib))
            kind = 'fixed_budget_filler'
        quotas[chosen] += 1
        steps.append({'queue': chosen, 'depth': quotas[chosen], 'kind': kind,
                      'priority_index': scores[chosen]})
    return {'quotas': quotas, 'prefix_floors': floors, 'exploration_weights': weights,
            'steps': steps, 'model_calls_inside_allocator': 0}
