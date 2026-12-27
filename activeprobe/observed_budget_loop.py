"""Execute a prefix plan in small batches; forecasts never become observations."""
from copy import deepcopy


def commit_batch(state, plan, batch_size=2):
    """Commit the first records in the existing action order, without reranking.

    A batch may cross a planned source boundary. This preserves the exact
    static plan's execution order while bounding feedback calls at three for
    initial4/cap12/batch2. It does not imply that a model has read the records.
    """
    before = state['observed_prefix_depths']
    cap = state['total_candidate_budget']
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Invalid batch size')
    if sum(before.values()) > cap:
        raise ValueError('Observed budget exceeded')
    if plan['action'] in ('stop', 'review'):
        if plan['quotas'] != before:
            raise ValueError('Terminal decision cannot refund or add observations')
        return {'action': plan['action'], 'before': dict(before), 'after': dict(before),
                'records': [], 'reason': plan['reason']}
    if plan['action'] != 'read_planned_prefixes':
        raise ValueError('Unknown plan action')
    quotas = plan['quotas']
    if (set(quotas) != set(before) or sum(quotas.values()) > cap or
            any(type(quotas[s]) is not int or not before[s] <= quotas[s] <= state['queue_lengths'][s]
                for s in before)):
        raise ValueError('Invalid irreversible plan quotas')
    cursor = dict(before)
    ordered = []
    for step in plan['steps']:
        if step['planned_depths_before'] != cursor:
            raise ValueError('Plan step skips or refunds records')
        a = step['selected']; source = a['source']
        if (source not in cursor or a['start_rank'] != cursor[source] + 1 or
                a['end_rank'] < a['start_rank'] or
                a['raw_cost'] != a['end_rank'] - a['start_rank'] + 1 or
                a['end_rank'] > quotas[source]):
            raise ValueError('Invalid planned prefix action')
        ordered.extend({'source': source, 'rank': rank}
                       for rank in range(a['start_rank'], a['end_rank'] + 1))
        cursor[source] = a['end_rank']
    if cursor != quotas or not ordered:
        raise ValueError('Plan does not execute its quotas')
    records = ordered[:min(batch_size, cap - sum(before.values()))]
    after = dict(before)
    for record in records:
        after[record['source']] = record['rank']
    return {'action': 'commit', 'before': dict(before), 'after': after,
            'records': records, 'reason': 'execute_existing_plan_before_feedback',
            'requires_model_update': sum(after.values()) < cap,
            'forecast_is_not_observed': True}


def validate_observation_update(previous, updated, committed):
    """Check evidence identity/ledger transitions, not semantic correctness."""
    if committed['action'] != 'commit' or committed['before'] != previous['observed_prefix_depths']:
        raise ValueError('Wrong predecessor')
    if updated['observed_prefix_depths'] != committed['after']:
        raise ValueError('Update refunds or exposes uncommitted records')
    for key in ('requirements', 'queue_lengths', 'total_candidate_budget'):
        if updated[key] != previous[key]:
            raise ValueError('Frozen task changed: ' + key)
    old = {r['id']: r for r in previous['records']}
    new = {r['id']: r for r in updated['records']}
    if len(new) != len(updated['records']) or any(new.get(k) != v for k, v in old.items()):
        raise ValueError('Previously observed evidence changed')
    added = [r for k, r in new.items() if k not in old]
    expected = {(r['source'], r['rank']) for r in committed['records']}
    if len(added) != len(expected) or {(r['source'], r['rank']) for r in added} != expected:
        raise ValueError('New evidence differs from committed prefix')
    if sum(updated['observed_prefix_depths'].values()) > updated['total_candidate_budget']:
        raise ValueError('Observed budget exceeded')
    for source, depth in updated['observed_prefix_depths'].items():
        if sorted(r['rank'] for r in new.values() if r['source'] == source) != list(range(1, depth + 1)):
            raise ValueError('Observed prefix has gaps')
    return {'new_evidence_ids': sorted(r['id'] for r in added),
            'previous_depths': deepcopy(committed['before']),
            'updated_depths': deepcopy(committed['after']),
            'semantic_correctness_verified': False}
