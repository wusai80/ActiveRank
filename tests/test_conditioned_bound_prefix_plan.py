import copy

from test_conditioned_prefix_budget import fixture
from activeprobe.conditioned_retrieval_plan import plan_static as old_plan
from activeprobe.conditioned_bound_prefix_plan import action_candidates, plan_static


def bound_fixture():
    s, p, v, c = fixture()
    p['hypotheses']['h']['n'].update(entity_titles=['text5'], cue_channels=[])
    p['hypotheses']['h']['n']['source_affinity']['image'] = 'none'
    v['text'][2]['need_affinities']['n'] = 0.8
    return s, p, v, c


def test_explicit_binding_without_generic_cues_pays_full_prefix_cost():
    s, p, v, c = bound_fixture()
    before = copy.deepcopy((s, p, v, c))
    result = plan_static(s, p, v, c)
    first = result['steps'][0]['selected']
    assert (first['source'], first['start_rank'], first['end_rank'], first['raw_cost']) == ('text', 3, 5, 3)
    assert result['quotas']['text'] >= 5
    assert sum(result['quotas'].values()) == 8
    assert (s, p, v, c) == before
    assert not result['observed_state_changed']


def test_bound_endpoint_outside_remaining_budget_is_not_free():
    s, p, v, c = bound_fixture()
    s['total_candidate_budget'] = 6
    assert all(a['end_rank'] < 5 for a in action_candidates(s, p, v))
    assert sum(plan_static(s, p, v, c)['quotas'].values()) == 6


def test_binding_cannot_open_ineligible_source():
    s, p, v, c = bound_fixture()
    p['hypotheses']['h']['n']['source_affinity']['text'] = 'none'
    assert not action_candidates(s, p, v)
    assert plan_static(s, p, v, c)['action'] == 'review'


def test_unbound_default_reproduces_original_plan_exactly():
    s, p, v, c = fixture()
    v['image'][2]['table_match_count'] = 1
    assert plan_static(s, p, v, c) == old_plan(s, p, v, c)


def test_bound_title_never_establishes_observed_sufficiency():
    s, p, v, c = bound_fixture()
    c['feature_weights'] = dict(rank_affinity=1, scope_match=0, cross_source_match=0)
    v['text'][2]['need_affinities']['n'] = 1
    result = plan_static(s, p, v, c)
    assert result['action'] == 'read_planned_prefixes'
    assert sum(result['quotas'].values()) == 8
    assert s['hypotheses'][0]['conditions'][0]['status'] == 'open'


def test_three_sources_and_repeated_titles_bound_candidate_count():
    s, p, v, c = fixture(('text', 'image', 'timeseries'))
    p['hypotheses']['h']['n'].update(entity_titles=['target'], cue_channels=[])
    for rows in v.values():
        for row in rows[2:]:
            row['title'] = 'target'
            row['need_affinities']['n'] = 0.8
    actions = action_candidates(s, p, v)
    assert len(actions) == 6  # next record + nearest binding, per source
    assert {a['end_rank'] for a in actions} == {3, 5}
    result = plan_static(s, p, v, c)
    assert sum(result['quotas'].values()) == s['total_candidate_budget']
