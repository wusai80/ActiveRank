"""Irrevocable prefix budgets with an optional unused remainder."""
from activeprobe.conditional_evidence import validate_conditional_response


def validate_capped(response, payload):
    quotas = response.get('quotas')
    observed = payload['observed_prefix_depths']
    if not isinstance(quotas, dict) or set(quotas) != {'text', 'image'}:
        raise ValueError('Missing source quotas')
    if any(type(v) is not int or v < observed[s] for s, v in quotas.items()):
        raise ValueError('Cannot refund observed records')
    used = sum(quotas.values())
    if used > payload['total_candidate_budget']:
        raise ValueError('Budget cap exceeded')
    # Existing validator checks conditional bookkeeping, retaining evidence, and
    # integer quotas. Pass the declared usage, not the upper bound, for its exact sum.
    report = validate_conditional_response(response, payload, budget=used)
    if response['requirements'] != payload['frozen_requirements']:
        raise ValueError('Frozen requirements changed')
    stopping = response.get('stopping_status')
    allowed = ('use_cap',) if used == payload['total_candidate_budget'] else ('sufficient_evidence', 'low_expected_gain')
    if stopping not in allowed or not isinstance(response.get('stop_reason'), str) or not response['stop_reason'].strip():
        raise ValueError('Explain budget use or early stopping')
    if 'previous_decision' in payload:
        changed = quotas != payload['previous_decision']['quotas']
        if type(response.get('changed_quota')) is not bool or response['changed_quota'] != changed:
            raise ValueError('Incorrect quota change flag')
        feedback = response.get('feedback')
        expected = set(payload['new_observation_ids'])
        if not isinstance(feedback, list) or len(feedback) != len(expected):
            raise ValueError('Account for each new observation')
        seen = set()
        needs = {n['id'] for n in payload['frozen_requirements']}
        for row in feedback:
            eid = row.get('evidence_id')
            if eid not in expected or eid in seen:
                raise ValueError('Invalid feedback evidence')
            seen.add(eid)
            if row.get('impact') not in ('closed_gap', 'contradiction', 'supports_existing', 'irrelevant', 'ambiguous'):
                raise ValueError('Invalid feedback impact')
            refs = row.get('requirement_ids')
            if not isinstance(refs, list) or not all(isinstance(n, str) and n in needs for n in refs) or len(set(refs)) != len(refs):
                raise ValueError('Invalid feedback need')
            if not refs and row['impact'] != 'irrelevant':
                raise ValueError('Missing affected need')
            if not isinstance(row.get('summary'), str) or not row['summary'].strip():
                raise ValueError('Missing observation summary')
    return dict(report, candidate_records=used, unused_budget=payload['total_candidate_budget']-used,
                stopping_semantically_validated=False)
