"""Source-enumeration-only adapters of original EASE contracts.
Original semantic validation logic retained; generic parameters handled separately.
"""
from copy import deepcopy
"""Candidate-conditioned evidence bookkeeping, not a semantic truth judge."""


def validate_conditional_response(response, payload, budget=8):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def nonempty(value):
        return isinstance(value, str) and bool(value.strip())

    def ids(value, allowed):
        require(isinstance(value, list) and all(isinstance(x, str) for x in value), 'IDs must be a list of strings')
        require(len(value) == len(set(value)) and set(value) <= set(allowed), 'Unknown or duplicate ID')

    records = {d['id']: d for d in payload['documents'] + payload['images']}
    require(response.get('answers') == [] and response.get('evidence_ids') == [] and response.get('insufficient_evidence') is True, 'Selector must not answer')
    requirements = response.get('requirements')
    require(isinstance(requirements, list) and requirements, 'Missing requirements')
    byid = {}
    for r in requirements:
        require(isinstance(r, dict) and nonempty(r.get('id')) and r['id'] not in byid, 'Invalid requirement ID')
        require(nonempty(r.get('question_span')) and r['question_span'] in payload['question'], 'Unanchored requirement')
        require(nonempty(r.get('relation')), 'Missing relation')
        require(r.get('kind') in ('explicit_constraint', 'given_scope', 'computation'), 'Invalid requirement kind')
        ids(r.get('sources'), tuple(payload['sources']))
        # Empty source demand is legal for framing and pure computation. This
        # does not assert that a cited table supports an uncited given premise.
        byid[r['id']] = r
    hypotheses = response.get('hypotheses')
    require(isinstance(hypotheses, list) and 1 <= len(hypotheses) <= 4, 'Use one to four material interpretations')
    seen = set(); protected = []; ready = []; retain = set()
    open_for_source = {s: [] for s in payload['sources']}; branches = {}
    for h in hypotheses:
        require(isinstance(h, dict) and nonempty(h.get('id')) and h['id'] not in seen, 'Invalid hypothesis ID')
        hid = h['id']; seen.add(hid)
        require(nonempty(h.get('interpretation')) and nonempty(h.get('priority_reason')), 'Describe interpretation and priority')
        require(h.get('priority') in ('protected', 'deprioritized'), 'Invalid hypothesis priority')
        ids(h.get('anchor_ids'), records)
        cells = h.get('conditions')
        require(isinstance(cells, list) and len(cells) == len(byid), 'Every hypothesis needs every condition')
        cellmap = {}
        for cell in cells:
            require(isinstance(cell, dict) and isinstance(cell.get('requirement_id'), str), 'Invalid condition')
            rid = cell['requirement_id']
            require(rid in byid and rid not in cellmap, 'Missing or duplicated condition')
            status = cell.get('status')
            require(status in ('supported', 'open', 'conflicted', 'given', 'compute'), 'Invalid condition status')
            require(nonempty(cell.get('note')), 'Missing candidate-specific condition explanation')
            ids(cell.get('evidence_ids'), records)
            if status in ('supported', 'conflicted'):
                require(bool(cell['evidence_ids']), 'Support/conflict must cite visible evidence')
            if status == 'given':
                require(byid[rid]['kind'] == 'given_scope', 'Answer conditions cannot simply be declared given')
            if status == 'compute':
                require(byid[rid]['kind'] == 'computation', 'Only computation can use compute status')
            cellmap[rid] = cell
        branches[hid] = {s: [rid for rid, c in cellmap.items()
                            if c['status'] in ('open', 'conflicted') and s in byid[rid]['sources']]
                         for s in open_for_source}
        for source in open_for_source:
            if branches[hid][source]:
                open_for_source[source].append(hid)
        # Never merge a supported cell from one hypothesis into another row.
        if all(c['status'] in ('supported', 'given', 'compute') for c in cellmap.values()):
            ready.append(hid)
        if h['priority'] == 'protected':
            protected.append(hid)
            for c in cellmap.values():
                if c['status'] in ('supported', 'given'):
                    retain.update(c['evidence_ids'])
    require(protected, 'At least one interpretation must be protected')
    decisions = response.get('source_decisions')
    require(isinstance(decisions, dict) and set(decisions) == set(open_for_source), 'Missing source decisions')
    for source, d in decisions.items():
        require(isinstance(d, dict), 'Invalid source decision')
        ids(d.get('open_hypotheses'), seen)
        require(set(d['open_hypotheses']) == set(open_for_source[source]), 'Source closure inconsistent with candidate conditions')
        require(nonempty(d.get('recovery_reason')), 'Explain source recovery under the unresolved interpretations')
    quotas = response.get('quotas')
    require(isinstance(quotas, dict) and set(quotas) == set(open_for_source), 'Invalid quotas')
    require(all(type(v) is int and 0 <= v <= budget for v in quotas.values()) and sum(quotas.values()) == budget, 'Invalid exact budget')
    floors = {s: max([records[i].get('rank', 0) for i in retain if records[i]['library'] == s] or [0]) for s in quotas}
    require(all(quotas[s] >= floors[s] for s in quotas), 'Budget drops evidence needed by a protected interpretation')
    require(nonempty(response.get('allocation_reason')), 'Missing allocation reason')
    return {'joint_evidence_ready_hypotheses': ready, 'protected_hypotheses': protected,
            'open_requirements_by_hypothesis_and_source': branches,
            'open_hypotheses_by_source': open_for_source, 'retention_floor': floors,
            'retained_evidence_ids': sorted(retain), 'semantic_correctness_verified': False}

def validate_aggregate(response, payload):
    """Structural validation only; citation entailment requires semantic review."""
    assert set(response) == {'evidence_summary', 'requirements', 'candidate_decisions',
                             'additional_quota', 'stop', 'allocation_reason'}
    paid = {d['id'] for d in payload['documents'] + payload['images']}
    candidates = {r['id']: r for rows in payload['remaining_metadata'].values() for r in rows}
    reqs = response['requirements']
    assert isinstance(reqs, list) and reqs
    byid = {r['id']: r for r in reqs}
    assert len(byid) == len(reqs)
    for r in reqs:
        assert set(r) == {'id', 'question_span', 'kind', 'relation', 'status', 'evidence_ids', 'sources'}
        assert isinstance(r['id'], str) and r['id']
        assert r['question_span'] and r['question_span'] in payload['question']
        assert r['kind'] in ('explicit_constraint', 'given_scope')
        assert r['status'] in ('open', 'supported', 'conflicted', 'given')
        assert isinstance(r['relation'], str) and r['relation']
        assert isinstance(r['evidence_ids'], list) and set(r['evidence_ids']) <= paid
        assert isinstance(r['sources'], list) and set(r['sources']) <= set(payload['sources'])
        if r['status'] in ('supported', 'conflicted'): assert r['evidence_ids']
        if r['status'] == 'given': assert r['kind'] == 'given_scope'
    assert isinstance(response['evidence_summary'], list)
    for fact in response['evidence_summary']:
        assert set(fact) == {'claim', 'evidence_ids'}
        assert isinstance(fact['claim'], str) and fact['claim']
        assert isinstance(fact['evidence_ids'], list) and fact['evidence_ids']
        assert set(fact['evidence_ids']) <= paid
    assert isinstance(response['candidate_decisions'], list)
    seen = set()
    for decision in response['candidate_decisions']:
        assert set(decision) == {'id', 'decision', 'requirement_ids', 'evidence_ids', 'reason'}
        assert decision['id'] in candidates and decision['id'] not in seen
        seen.add(decision['id'])
        assert decision['decision'] in ('prioritize', 'defer')
        assert isinstance(decision['requirement_ids'], list) and decision['requirement_ids']
        assert set(decision['requirement_ids']) <= set(byid)
        assert isinstance(decision['evidence_ids'], list) and set(decision['evidence_ids']) <= paid
        assert isinstance(decision['reason'], str) and decision['reason']
        if decision['decision'] == 'prioritize':
            assert any(byid[i]['status'] in ('open', 'conflicted') for i in decision['requirement_ids'])
    assert type(response['stop']) is bool
    quota = response['additional_quota']
    assert set(quota) == set(payload['sources'])
    assert all(type(v) is int and 0 <= v <= len(payload['remaining_metadata'][s]) for s, v in quota.items())
    if response['stop']:
        assert sum(quota.values()) == 0
        assert all(r['status'] in ('supported', 'given') for r in reqs)
    else:
        assert sum(quota.values()) == min(payload['remaining_budget'], len(candidates))
    assert isinstance(response['allocation_reason'], str) and response['allocation_reason']
    return deepcopy(response)

