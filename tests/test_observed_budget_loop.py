from copy import deepcopy
import pytest
from test_conditioned_prefix_budget import fixture
from activeprobe.conditioned_bound_prefix_plan import plan_static
from activeprobe.observed_budget_loop import commit_batch, validate_observation_update


def observe(state, commit):
    updated = deepcopy(state)
    updated['observed_prefix_depths'] = dict(commit['after'])
    updated['records'] += [{'id': r['source'] + str(r['rank']), 'source': r['source'],
                           'rank': r['rank'], 'title': 'seen'} for r in commit['records']]
    return updated


def test_forecast_is_not_support_but_real_evidence_can_stop():
    s, p, v, c = fixture()
    c['feature_weights'] = dict(rank_affinity=0, scope_match=1, cross_source_match=0)
    v['image'][0]['table_match_count'] = 1
    initial = deepcopy(s)
    commit = commit_batch(s, plan_static(s, p, v, c))
    updated = observe(s, commit)
    validate_observation_update(s, updated, commit)
    tail = {m: [r for r in rows if r['rank'] > commit['after'][m]] for m, rows in v.items()}
    # The simulated forecast of 1 is not transferred to the next observed state.
    assert updated['hypotheses'][0]['conditions'][0]['status'] == 'open'
    assert plan_static(updated, p, tail, c)['action'] != 'stop'
    updated['hypotheses'][0]['conditions'][0].update(status='supported', evidence_ids=['image3'])
    stopped = plan_static(updated, p, tail, c)
    assert stopped['action'] == 'stop' and stopped['quotas'] == commit['after']
    assert s == initial


def test_truncates_long_endpoint_and_charges_intermediate_records():
    s, p, v, c = fixture()
    p['hypotheses']['h']['n'].update(entity_titles=['image6'], cue_channels=[])
    v['image'][3]['need_affinities']['n'] = 1
    commit = commit_batch(s, plan_static(s, p, v, c))
    assert commit['records'] == [{'source': 'image', 'rank': 3}, {'source': 'image', 'rank': 4}]
    assert commit['after'] == {'text': 2, 'image': 4}


@pytest.mark.parametrize('mutation', ['refund', 'skip', 'rewrite', 'old_record', 'extra_record'])
def test_rejects_invalid_observation_transition(mutation):
    s, p, v, c = fixture(); commit = commit_batch(s, plan_static(s, p, v, c))
    updated = observe(s, commit)
    if mutation == 'refund': updated['observed_prefix_depths']['text'] = 1
    if mutation == 'skip': updated['records'][-1]['rank'] += 1
    if mutation == 'rewrite': updated['requirements'][0]['sources'] = ['image']
    if mutation == 'old_record': updated['records'][0]['title'] = 'changed'
    if mutation == 'extra_record': updated['records'].append({'id': 'extra', 'source': 'image', 'rank': 9})
    with pytest.raises(ValueError): validate_observation_update(s, updated, commit)


def test_batches_preserve_source_action_order_and_final_cap():
    s, p, v, c = fixture(); plan = plan_static(s, p, v, c)
    commit = commit_batch(s, plan, batch_size=4)
    assert commit['after'] == plan['quotas']
    assert sum(commit['after'].values()) == 8
    assert not commit['requires_model_update']
    validate_observation_update(s, observe(s, commit), commit)


def test_rejects_refunding_plan_and_gap_in_action():
    s, p, v, c = fixture(); plan = plan_static(s, p, v, c)
    bad = deepcopy(plan); bad['quotas']['text'] = 1
    with pytest.raises(ValueError): commit_batch(s, bad)
    bad = deepcopy(plan); bad['steps'][0]['selected']['start_rank'] += 1
    with pytest.raises(ValueError): commit_batch(s, bad)
