"""Validate a single budget update after irrevocable prefix observations."""
from activeprobe.conditional_evidence import validate_conditional_response


def validate_feedback(response, payload):
    report = validate_conditional_response(response, payload)
    if response['requirements'] != payload['previous_decision']['requirements']:
        raise ValueError('Frozen requirements changed')
    observed = payload['observed_prefix_depths']
    if any(response['quotas'][s] < observed[s] for s in observed):
        raise ValueError('Already observed records cannot be refunded')
    expected = response['quotas'] != payload['previous_decision']['quotas']
    if type(response.get('changed_quota')) is not bool or response['changed_quota'] != expected:
        raise ValueError('Incorrect quota change flag')
    feedback = response.get('feedback')
    new = set(payload['new_observation_ids'])
    if not isinstance(feedback, list) or len(feedback) != len(new):
        raise ValueError('Account for every new observation exactly once')
    seen = set()
    needs = {r['id'] for r in response['requirements']}
    for row in feedback:
        eid = row.get('evidence_id')
        if eid not in new or eid in seen:
            raise ValueError('Feedback cites duplicate or non-new evidence')
        seen.add(eid)
        if row.get('impact') not in ('closed_gap', 'contradiction', 'supports_existing', 'irrelevant', 'ambiguous'):
            raise ValueError('Unknown feedback impact')
        refs = row.get('requirement_ids')
        if not isinstance(refs, list) or any(not isinstance(x, str) or x not in needs for x in refs) or len(refs) != len(set(refs)):
            raise ValueError('Unknown feedback requirement')
        if not refs and row['impact'] != 'irrelevant':
            raise ValueError('Explain which requirement was affected')
        if not isinstance(row.get('summary'), str) or not row['summary'].strip():
            raise ValueError('Missing concise observation summary')
    return dict(report, changed_quota=expected, irrevocable_observed_prefixes=observed,
                feedback_ids=sorted(seen), semantic_correctness_verified=False)
