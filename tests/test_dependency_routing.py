from copy import deepcopy
import pytest
from activeprobe.conditional_acquisition import state_hash
from activeprobe.dependency_routing import joint_bonus, restore_priorities, priority_weights


def fixture():
    state = dict(hypotheses=[dict(id='H', conditions=[dict(requirement_id=r, status='open') for r in ('a', 'b', 'cached')])])
    parameters = dict(hypotheses={'H': {r: dict(source_affinity=dict(text='direct', image='direct'),
        cue_channels=['table'], entity_titles=[]) for r in ('a', 'b', 'cached')}})
    annotation = dict(checkpoint_hash=state_hash(state, parameters), acquisition=[dict(
        hypothesis_id='H', requirement_id='cached', mode='conditional_cached', blocked_by=['a', 'b'],
        cached_facts=[dict(evidence_id='T01', candidate='A', quote='a known attribute')])])
    cfg = dict(dependency_unlock_weight=1, affinity_values=dict(none=0, auxiliary=.5, direct=1),
               hypothesis_priority_values=dict(protected=1, deprioritized=.25))
    block = [dict(title='new entity', action='read', scope_match=True)]
    return state, parameters, annotation, cfg, block


def test_unlock_is_once_per_cached_need_not_once_per_quote_blocker_or_row():
    s, p, a, c, block = fixture()
    before = deepcopy((s, p, a))
    assert joint_bonus(s, p, a, 'image', block, {}, c) == {'H': 1}
    a['acquisition'][0]['cached_facts'] *= 3
    assert joint_bonus(s, p, a, 'image', block*5, {}, c) == {'H': 1}
    assert (s, p) == before[:2]
    assert all(cell['status'] == 'open' for cell in s['hypotheses'][0]['conditions'])


def test_and_dependency_cannot_be_unlocked_by_only_one_eligible_relation():
    s, p, a, c, block = fixture()
    p['hypotheses']['H']['b']['source_affinity']['image'] = 'none'
    a['checkpoint_hash'] = state_hash(s, p)
    assert joint_bonus(s, p, a, 'image', block, {}, c) == {'H': 0}


def test_no_cue_or_repeated_candidate_does_not_earn_unlock_bonus():
    s, p, a, c, block = fixture()
    assert joint_bonus(s, p, a, 'image', block, {'new entity': 1}, c) == {'H': 0}
    block[0]['scope_match'] = False
    assert joint_bonus(s, p, a, 'image', block, {}, c) == {'H': 0}


def test_restore_priorities_only_from_same_semantic_response():
    s, p, a, c, block = fixture()
    response = deepcopy(s)
    response['hypotheses'][0]['priority'] = 'protected'
    restored = restore_priorities(s, p, response)
    assert priority_weights(s, p, restored, c) == {'H': 1}
    response['hypotheses'][0]['conditions'][0]['status'] = 'supported'
    with pytest.raises(AssertionError): restore_priorities(s, p, response)


def test_deprioritized_hypothesis_is_not_deleted():
    s, p, a, c, block = fixture()
    s['hypotheses'].append(dict(id='H2', conditions=deepcopy(s['hypotheses'][0]['conditions'])))
    p['hypotheses']['H2'] = deepcopy(p['hypotheses']['H'])
    response = deepcopy(s)
    response['hypotheses'][0]['priority'] = 'protected'
    response['hypotheses'][1]['priority'] = 'deprioritized'
    restored = restore_priorities(s, p, response)
    assert priority_weights(s, p, restored, c) == {'H': 1, 'H2': .25}
