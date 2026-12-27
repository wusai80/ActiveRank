"""Irreversible filtered-record commits and fresh semantic-response checks."""
from copy import deepcopy
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditional_acquisition import validate_acquisition
from activeprobe.dependency_routing import restore_priorities


def commit(state, planned, timelines, max_new_paid):
    assert type(max_new_paid) is int and max_new_paid > 0
    scan = dict(state.get('observed_scan_depths', state['observed_prefix_depths']))
    paid = dict(state.get('observed_paid_counts', state['observed_prefix_depths']))
    before = dict(scan)
    count = 0
    for step in planned['steps']:
        s = step['selected']['source']
        end = step['selected']['end_rank']
        for row in timelines[s][scan[s]:end]:
            scan[s] = row['rank']
            if row['action'] == 'read':
                paid[s] += 1
                count += 1
            if count == max_new_paid:
                break
        if count == max_new_paid:
            break
    assert sum(paid.values()) <= state['total_candidate_budget']
    observed = deepcopy(state)
    observed['observed_prefix_depths'] = scan  # legacy name is raw scan frontier
    observed['observed_scan_depths'] = scan
    observed['observed_paid_counts'] = paid
    records = {r['id']: r for r in observed['records']}
    added = []
    for s in timelines:
        for r in timelines[s][before[s]:scan[s]]:
            if r['action'] in ('read', 'exact_alias'):
                assert r['id'] not in records
                record = dict(id=r['id'], source=s, rank=r['rank'], title=r['title'])
                if r['action'] == 'exact_alias':
                    record['exact_alias_of'] = r['representative']
                observed['records'].append(record)
                records[r['id']] = record
                added.append(r['id'])
    return dict(state=observed, new_evidence_ids=added, new_paid=count)


def accept_feedback(observed_state, payload, response):
    assert set(response) == {'hypotheses', 'parameters', 'acquisition', 'answer_consistent'}
    state = deepcopy(observed_state)
    needs = {r['id']: r for r in state['requirements']}
    visible = {r['id'] for r in state['records']}
    hypotheses = response['hypotheses']
    assert isinstance(hypotheses, list) and 1 <= len(hypotheses) <= 4
    assert len({h['id'] for h in hypotheses}) == len(hypotheses)
    assert any(h['priority'] == 'protected' for h in hypotheses)
    parameters = response['parameters']
    assert set(parameters['hypotheses']) == {h['id'] for h in hypotheses}
    titles = {title_key(r['title']) for r in state['records']}
    titles.update(title_key(r['title']) for rows in payload['routing_preview'].values() for r in rows)
    for h in hypotheses:
        assert isinstance(h['id'], str) and h['id']
        assert h['priority'] in ('protected', 'deprioritized')
        assert isinstance(h['interpretation'], str) and h['interpretation'].strip()
        conditions = {c['requirement_id']: c for c in h['conditions']}
        assert len(conditions) == len(h['conditions']) and set(conditions) == set(needs)
        assert set(parameters['hypotheses'][h['id']]) == set(needs)
        for rid, c in conditions.items():
            assert c['status'] in ('open', 'conflicted', 'supported', 'given', 'compute')
            assert isinstance(c['evidence_ids'], list) and set(c['evidence_ids']) <= visible
            assert len(set(c['evidence_ids'])) == len(c['evidence_ids'])
            assert isinstance(c['note'], str) and c['note'].strip()
            if c['status'] in ('supported', 'conflicted'):
                assert c['evidence_ids']
            if c['status'] == 'given': assert needs[rid]['kind'] == 'given_scope'
            if c['status'] == 'compute': assert needs[rid]['kind'] == 'computation'
            p = parameters['hypotheses'][h['id']][rid]
            assert set(p['source_affinity']) == set(state['observed_prefix_depths'])
            assert set(p['cue_channels']) <= {'table', 'question', 'observed_entity'}
            assert all(isinstance(t, str) and title_key(t) in titles for t in p['entity_titles'])
            for s, level in p['source_affinity'].items():
                assert level in ('none', 'auxiliary', 'direct')
                if level != 'none': assert s in needs[rid]['sources']
            if c['status'] in ('open', 'conflicted') and set(needs[rid]['sources']) & set(p['source_affinity']):
                assert any(v != 'none' for v in p['source_affinity'].values()), 'Cannot exclude all sources for an open retrievable need'
    assert type(response['answer_consistent']) is bool
    state['hypotheses'] = [dict(id=h['id'], conditions=deepcopy(h['conditions'])) for h in hypotheses]
    state['answer_consistent'] = response['answer_consistent']
    acquisition = validate_acquisition(state, parameters, payload, response)
    priorities = restore_priorities(state, parameters, response)
    return dict(state=state, parameters=parameters, acquisition=acquisition, priorities=priorities)
