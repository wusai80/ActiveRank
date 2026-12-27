"""Separate semantic stopping claims from uncalibrated ranking proxies.

The controller never turns a rank score into a recovery probability. Its
sufficiency check is structural: it cannot establish semantic truth. No tail
calibration implementation is installed, so low-value stopping is unavailable.
"""
from activeprobe.capped_feedback import validate_capped

SOURCES = ('text', 'image')


def validate_state(payload):
    observed = payload['observed_prefix_depths']
    lengths = payload['queue_lengths']
    cap = payload['total_candidate_budget']
    if type(cap) is not int or cap < 1 or set(observed) != set(SOURCES) or set(lengths) != set(SOURCES):
        raise ValueError('Invalid prefix state')
    if any(type(observed[s]) is not int or type(lengths[s]) is not int
           or not 0 <= observed[s] <= lengths[s] for s in SOURCES) or sum(observed.values()) > cap:
        raise ValueError('Invalid observed depths or queue lengths')
    records = payload['documents'] + payload['images']
    ids = [r['id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate visible record IDs')
    for source in SOURCES:
        ranks = [r.get('rank') for r in records if r['library'] == source]
        if any(type(r) is not int for r in ranks) or sorted(ranks) != list(range(1, observed[source]+1)):
            raise ValueError('Visible evidence must match the observed prefix exactly')
    return [s for s in SOURCES if observed[s] < lengths[s]]


def resource_stop(payload):
    available = validate_state(payload)
    if sum(payload['observed_prefix_depths'].values()) == payload['total_candidate_budget']:
        return 'budget_exhausted'
    if not available:
        return 'queues_exhausted'
    return None


def assess_stopping(response, payload):
    """Audit a proposed stop without silently changing the model's quotas."""
    available = validate_state(payload)
    report = validate_capped(response, payload)
    if any(response['quotas'][s] > payload['queue_lengths'][s] for s in SOURCES):
        raise ValueError('Proposed quota exceeds queue length')
    terminal = resource_stop(payload)
    base = {'proposed_quotas': dict(response['quotas']),
            'observed_prefix_depths': dict(payload['observed_prefix_depths']),
            'available_sources': available, 'semantic_truth_verified': False,
            'low_value_calibration_available': False}
    if terminal:
        return dict(base, stop=True, reason=terminal)
    hypotheses = response['hypotheses']
    # Do not let an unverified deprioritization hide another open interpretation.
    all_ready = all(h['id'] in report['joint_evidence_ready_hypotheses'] for h in hypotheses)
    remaining_conditions = [{'hypothesis_id': h['id'], 'requirement_id': cell['requirement_id'],
                              'status': cell['status']}
                             for h in hypotheses for cell in h['conditions']
                             if cell['status'] in ('open', 'conflicted')]
    status = response['stopping_status']
    if status == 'sufficient_evidence' and all_ready and response['quotas'] == payload['observed_prefix_depths']:
        return dict(base, stop=True, reason='visible_conditions_declared_sufficient',
                    semantic_truth_verified=False, remaining_conditions=[])
    if status == 'low_expected_gain':
        reason = 'uncalibrated_tail_value_is_unknown'
    elif status == 'sufficient_evidence':
        reason = 'sufficiency_not_established_on_current_visible_prefix'
    else:
        reason = 'planned_budget_is_not_observed_evidence'
    return dict(base, stop=False, reason=reason, remaining_conditions=remaining_conditions)


def next_action(response, payload):
    decision = assess_stopping(response, payload)
    if decision['stop']:
        return dict(decision, action='stop', final_quotas=dict(payload['observed_prefix_depths']))
    source = response.get('probe_source')
    if source not in decision['available_sources']:
        raise ValueError('A continuing decision needs an LLM-selected available probe_source')
    after = dict(payload['observed_prefix_depths']); after[source] += 1
    assert sum(after.values()) <= payload['total_candidate_budget']
    return dict(decision, action='read_one', source=source, next_observed_prefix_depths=after)


def online_signals(raw_signals):
    """Preserve routing affinities; do not expose saturated max-gain as tail value."""
    return {source: {'unqueried_need_ids': data['unqueried_need_ids'],
        'tail_recovery': {'status': 'unknown', 'calibrated': False},
        'ranks': [{key: row[key] for key in ('rank','need_affinities','outside_need_query_pool')}
                  for row in data['ranks']]} for source, data in raw_signals.items()}
