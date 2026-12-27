from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest

from activeprobe.need_conditioned_exploration import plan as base_plan, entity_key
from activeprobe.need_conditioned_exploration_guarded import plan as guarded_plan
from activeprobe.need_conditioned_dependencies import plan as dependencies_plan

plan = base_plan


@pytest.fixture(autouse=True, params=[base_plan, guarded_plan, dependencies_plan], ids=['v1', 'v2_guarded', 'v4_dependencies'])
def planner(request, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'plan', request.param)


def fixture(cap=12):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/need-conditioned-exploration-v1.json').read_text())
    config['exclusive_need_reserve_fraction'] = 1.0
    state = dict(observed_prefix_depths=dict(text=2, image=2), total_candidate_budget=cap,
                 requirements=[dict(id='N', kind='explicit_constraint', sources=['text', 'image'])],
                 hypotheses=[dict(id='H', conditions=[dict(requirement_id='N', status='open', evidence_ids=[])])])
    parameters = dict(hypotheses={'H': {'N': dict(source_affinity=dict(text='direct', image='direct'),
                                                cue_channels=['table'], entity_titles=[])}})
    timelines = {s: [dict(rank=k, id=s+str(k), title=s+str(k), action='read') for k in range(1, 37)]
                 for s in ('text', 'image')}
    return state, parameters, timelines, config


def test_soft_affinity_controls_exploration_without_hard_disabling_source():
    s, p, t, c = fixture(30)
    equal = plan(s, p, t, c)
    p['hypotheses']['H']['N']['source_affinity']['text'] = 'auxiliary'
    lower = plan(s, p, t, c)
    assert lower['paid_counts']['text'] >= 2
    assert lower['paid_counts']['image'] > equal['paid_counts']['image']
    assert sum(lower['paid_counts'].values()) == 30


def test_free_skips_change_reachable_endpoint_without_refunding_prior_reads():
    s, p, t, c = fixture(5)
    for r in t['image'][2:7]:
        r['action'] = 'near_discard'
    t['image'][7]['scope_match'] = True
    result = plan(s, p, t, c)
    assert result['scan_depths']['image'] == 8
    assert result['paid_counts'] == dict(text=2, image=3)
    assert result['selected_evidence_ids']['image'] == ['image1', 'image2', 'image8']


def test_scope_forecasts_cannot_establish_semantic_sufficiency_or_mutate_state():
    s, p, t, c = fixture()
    for rows in t.values():
        for r in rows:
            r['scope_match'] = True
    before = deepcopy((s, p, t, c))
    result = plan(s, p, t, c)
    assert (s, p, t, c) == before
    assert result['reason'] == 'paid_budget_exhausted'
    assert all(step['selected']['score'] > 0 for step in result['steps'])
    assert not result['semantic_updates_performed']


def test_exact_alias_is_free_and_keeps_metadata_but_near_duplicate_is_not_evidence():
    s, p, t, c = fixture(5)
    t['image'][2].update(action='exact_alias', representative='image1')
    t['image'][3].update(action='near_discard')
    t['image'][4]['scope_match'] = True
    result = plan(s, p, t, c)
    assert result['paid_counts']['image'] == 3
    assert result['selected_evidence_ids']['image'] == ['image1', 'image2', 'image3', 'image5']


def test_duplicate_title_has_less_exploration_value_but_is_not_discarded():
    s, p, t, c = fixture(5)
    t['image'][2]['title'] = t['image'][0]['title']
    result = plan(s, p, t, c)
    assert result['paid_counts'] == dict(text=3, image=2)
    assert t['image'][2]['action'] == 'read'


def test_supported_needs_stop_and_computation_does_not_buy_retrieval():
    s, p, t, c = fixture()
    s['hypotheses'][0]['conditions'][0]['status'] = 'supported'
    result = plan(s, p, t, c)
    assert result['paid_counts'] == dict(text=2, image=2)
    assert result['reason'] == 'observed_conditions_declared_sufficient'


def test_club_alias_is_restricted_not_substring_matching():
    assert entity_key('Wigan Athletic F.C.') == entity_key('Wigan Athletic')
    assert entity_key('Manchester United F.C.') != entity_key('Manchester City F.C.')
    assert entity_key('2007 Wigan Athletic F.C. season') != entity_key('Wigan Athletic')


def test_guard_reserves_unique_need_provider_despite_rich_other_source_cues():
    s, p, t, c = fixture(30)
    s['requirements'].append(dict(id='M', kind='explicit_constraint', sources=['image']))
    s['requirements'][0]['sources'] = ['text']
    s['hypotheses'][0]['conditions'].append(dict(requirement_id='M', status='open', evidence_ids=[]))
    p['hypotheses']['H']['N']['source_affinity']['image'] = 'none'
    p['hypotheses']['H']['M'] = dict(source_affinity=dict(text='none', image='direct'), cue_channels=['table'], entity_titles=[])
    for r in t['image'][2:]:
        r['scope_match'] = True
    result = guarded_plan(s, p, t, c)
    assert result['paid_counts'] == dict(text=15, image=15)
    # Only actual semantic support can release the text reservation.
    s['hypotheses'][0]['conditions'][0]['status'] = 'supported'
    result = guarded_plan(s, p, t, c)
    assert result['paid_counts'] == dict(text=2, image=28)


def test_guard_does_not_reserve_unavailable_records_or_overspend():
    s, p, t, c = fixture(12)
    p['hypotheses']['H']['N']['source_affinity']['image'] = 'none'
    for r in t['text'][4:]:
        r['action'] = 'low_match_discard'
    result = guarded_plan(s, p, t, c)
    assert result['exclusive_need_reserves']['text'] == 4
    assert result['paid_counts'] == dict(text=4, image=2)
