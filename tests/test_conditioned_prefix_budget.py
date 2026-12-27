import copy
import json
from pathlib import Path
import pytest
from activeprobe.conditioned_prefix_budget import choose_prefix, potential
from activeprobe.mmqa_conditioned_adapter import fixed_parameters

ROOT = Path(__file__).resolve().parents[1]


def fixture(sources=('text', 'image')):
    state = {'observed_prefix_depths': {m: 2 for m in sources},
             'queue_lengths': {m: 10 for m in sources},
             'total_candidate_budget': 2*len(sources)+4,
             'records': [{'id': m+str(k), 'source': m, 'rank': k, 'title': 'seen'}
                         for m in sources for k in (1, 2)],
             'requirements': [{'id': 'n', 'kind': 'explicit_constraint', 'sources': list(sources)}],
             'hypotheses': [{'id': 'h', 'conditions': [
                 {'requirement_id': 'n', 'status': 'open', 'evidence_ids': []}]}],
             'answer_consistent': False}
    config = json.loads((ROOT/'configs/mmqa-conditioned-budget-prototype-v2.json').read_text())
    preview = {m: [{'rank': k, 'title': m+str(k), 'table_match_count': 0,
                    'title_mentioned_in_question': False, 'same_title_as_observed': [],
                    'need_affinities': {}} for k in range(3, 9)] for m in sources}
    return state, fixed_parameters(state), preview, config


def test_block_pays_for_intermediate_records_and_does_not_modify_observations():
    s, p, v, c = fixture(); v['image'][1]['table_match_count'] = 1
    before = copy.deepcopy((s, p, v, c)); result = choose_prefix(s, p, v, c)
    assert result['planned_prefix_depths'] == {'text': 2, 'image': 4}
    assert result['committed_raw_cost'] == 2
    assert (s, p, v, c) == before
    assert result['requires_actual_read_and_semantic_update']


def test_cannot_reach_cue_beyond_remaining_budget():
    s, p, v, c = fixture(); s['total_candidate_budget'] = 5
    v['image'][1]['table_match_count'] = 1
    result = choose_prefix(s, p, v, c)
    assert all(a['raw_cost'] == 1 for a in result['candidates'])
    assert result['reason'] == 'uncalibrated_zero_proxy_explore_one'


def test_no_match_and_low_proxy_do_not_prove_tail_is_useless():
    result = choose_prefix(*fixture())
    assert result['action'] == 'extend' and result['committed_raw_cost'] == 1
    assert not result['calibrated_probability']


def test_full_forecast_never_becomes_observed_sufficiency():
    s, p, v, c = fixture(); c['feature_weights'] = dict(rank_affinity=0, scope_match=1, cross_source_match=0)
    v['image'][0]['table_match_count'] = 1
    result = choose_prefix(s, p, v, c)
    assert result['selected']['forecasts_by_hypothesis']['h']['requirements']['n']['forecast'] == 1
    assert result['action'] == 'extend'
    assert choose_prefix(s, p, v, c)['action'] == 'extend'


def test_observed_support_can_stop_early():
    s, p, v, c = fixture()
    s['hypotheses'][0]['conditions'][0].update(status='supported', evidence_ids=['image1'])
    result = choose_prefix(s, p, v, c)
    assert result['action'] == 'stop' and result['final_quotas'] == {'text': 2, 'image': 2}


def test_metadata_ids_cannot_support_a_need():
    s, p, v, c = fixture()
    s['hypotheses'][0]['conditions'][0].update(status='supported', evidence_ids=['MI04'])
    with pytest.raises(ValueError, match='Non-observed'): choose_prefix(s, p, v, c)


def test_unpaid_raw_prefix_is_rejected():
    s, p, v, c = fixture(); s['records'][0]['rank'] = 4
    with pytest.raises(ValueError, match='prefix has gaps'): choose_prefix(s, p, v, c)


def test_different_hypotheses_cannot_pool_support_to_stop():
    s, _, v, c = fixture()
    s['requirements'].append(dict(s['requirements'][0], id='b'))
    s['hypotheses'] = [
        {'id': 'h1', 'conditions': [{'requirement_id': 'n', 'status': 'supported', 'evidence_ids': ['text1']},
                                   {'requirement_id': 'b', 'status': 'open', 'evidence_ids': []}]},
        {'id': 'h2', 'conditions': [{'requirement_id': 'n', 'status': 'open', 'evidence_ids': []},
                                   {'requirement_id': 'b', 'status': 'supported', 'evidence_ids': ['image1']}]}]
    result = choose_prefix(s, fixed_parameters(s), v, c)
    assert result['action'] == 'extend'
    assert set(result['selected']['forecasts_by_hypothesis']) == {'h1', 'h2'}


def test_complete_alternatives_require_answer_agreement():
    s, _, v, c = fixture()
    s['hypotheses'][0]['conditions'][0].update(status='supported', evidence_ids=['image1'])
    s['hypotheses'].append(dict(copy.deepcopy(s['hypotheses'][0]), id='alternative'))
    p = fixed_parameters(s)
    assert choose_prefix(s, p, v, c)['reason'] == 'unresolved_interpretation_agreement'
    s['answer_consistent'] = True
    assert choose_prefix(s, p, v, c)['action'] == 'stop'


def test_source_parameters_change_preference_without_changing_rankings():
    s, p, v, c = fixture()
    for m in v: v[m][0]['table_match_count'] = 1
    p['hypotheses']['h']['n']['source_affinity']['text'] = 'auxiliary'
    assert choose_prefix(s, p, v, c)['selected']['source'] == 'image'
    p['hypotheses']['h']['n']['source_affinity'].update(text='direct', image='auxiliary')
    assert choose_prefix(s, p, v, c)['selected']['source'] == 'text'


def test_duplicate_matches_saturate_and_endpoint_count_is_bounded():
    s, p, v, c = fixture()
    for row in v['image']: row['table_match_count'] = 1
    result = choose_prefix(s, p, v, c)
    actions = [a for a in result['candidates'] if a['source'] == 'image']
    assert len(actions) <= 3
    assert len({a['utility_gain'] for a in actions}) == 1
    assert result['selected']['end_rank'] == 3


def test_same_entity_in_another_modality_is_not_penalized_as_duplicate():
    s, p, v, c = fixture()
    v['image'][0]['same_title_as_observed'] = [{'source': 'text', 'rank': 1}]
    assert choose_prefix(s, p, v, c)['selected']['source'] == 'image'


def test_multiple_sources_work_without_pairwise_quota_enumeration():
    s, p, v, c = fixture(('text', 'image', 'timeseries'))
    v['timeseries'][1]['table_match_count'] = 1
    result = choose_prefix(s, p, v, c)
    assert result['selected']['source'] == 'timeseries'
    assert len(result['candidates']) <= 9
    assert sum(result['planned_prefix_depths'].values()) <= s['total_candidate_budget']


def test_entity_binding_does_not_reward_another_candidate():
    s, p, v, c = fixture()
    v['image'][0]['table_match_count'] = 1
    p['hypotheses']['h']['n']['entity_titles'] = ['text3']
    assert choose_prefix(s, p, v, c)['reason'] == 'uncalibrated_zero_proxy_explore_one'


def test_unseen_entity_binding_is_rejected():
    s, p, v, c = fixture(); p['hypotheses']['h']['n']['entity_titles'] = ['invented answer']
    with pytest.raises(ValueError, match='visible inputs'): choose_prefix(s, p, v, c)


def test_numeric_and_stopping_configuration_checks():
    for bad in (float('nan'), float('inf'), -1, True):
        s, p, v, c = fixture(); v['image'][0]['need_affinities']['n'] = bad
        with pytest.raises(ValueError, match='rank proxy'): choose_prefix(s, p, v, c)
    s, p, v, c = fixture(); c['low_gain_stop'] = True
    with pytest.raises(ValueError, match='not calibrated'): choose_prefix(s, p, v, c)


def test_open_need_without_eligible_source_requests_review_not_sufficient_stop():
    s, p, v, c = fixture()
    p['hypotheses']['h']['n']['source_affinity'] = {'text': 'none', 'image': 'none'}
    assert choose_prefix(s, p, v, c)['reason'] == 'no_eligible_source_for_open_needs'


def test_bottleneck_utility_prefers_balanced_progress_at_equal_average():
    assert potential([0.5, 0.5], 0.5) > potential([1, 0], 0.5)


def test_budget_exhaustion_is_a_resource_stop_not_a_success_claim():
    s, p, v, c = fixture(); s['total_candidate_budget'] = 4
    assert choose_prefix(s, p, v, c)['reason'] == 'budget_exhausted'
