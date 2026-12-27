from copy import deepcopy
import json
from pathlib import Path
import pytest
import sys

from activeprobe.conditional_acquisition import validate_acquisition, weights
from activeprobe.need_conditioned_acquisition import plan as acquisition_plan
from activeprobe.need_conditioned_dependencies import plan as dependencies_plan

plan = acquisition_plan


@pytest.fixture(autouse=True, params=[acquisition_plan, dependencies_plan], ids=['v3', 'v4'])
def planner(request, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'plan', request.param)


def fixture():
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/need-conditioned-acquisition-v3.json').read_text())
    cfg.update(dependency_unlock_weight=1.0, hypothesis_priority_values=dict(protected=1.0, deprioritized=.25))
    state = dict(observed_prefix_depths=dict(text=2, image=2), total_candidate_budget=12,
        records=[dict(id='T01', source='text', rank=1), dict(id='T02', source='text', rank=2),
                 dict(id='I01', source='image', rank=1), dict(id='I02', source='image', rank=2)],
        requirements=[dict(id='date', kind='explicit_constraint', sources=['text']),
                      dict(id='identity', kind='explicit_constraint', sources=['image'])],
        hypotheses=[dict(id='H', conditions=[dict(requirement_id=rid, status='open', evidence_ids=[])
                                            for rid in ('date', 'identity')])])
    p = dict(hypotheses={'H': {
        'date': dict(source_affinity=dict(text='direct', image='none'), cue_channels=[], entity_titles=[]),
        'identity': dict(source_affinity=dict(text='none', image='direct'), cue_channels=[], entity_titles=[])}})
    docs = dict(documents=[dict(id='T01', title='Tower A', content='Tower A was completed in 1859.')])
    response = dict(acquisition=[
        dict(hypothesis_id='H', requirement_id='date', mode='conditional_cached',
             cached_facts=[dict(evidence_id='T01', candidate='Tower A', quote='was completed in 1859')],
             blocked_by=['identity'], source_priority=dict(text='normal'), rationale='Attribute known; identity unresolved.'),
        dict(hypothesis_id='H', requirement_id='identity', mode='missing', cached_facts=[], blocked_by=[],
             source_priority=dict(image='normal'), rationale='Identity missing.')])
    timelines = {s: [dict(id=s+str(k), rank=k, title=s+str(k), action='read') for k in range(1, 37)] for s in ('text', 'image')}
    return state, p, docs, response, timelines, cfg


def test_cached_attribute_releases_some_reservation_without_proving_answer():
    s, p, d, r, t, c = fixture()
    before = deepcopy(s)
    annotation = validate_acquisition(s, p, d, r)
    old = plan(s, p, t, c)
    new = plan(s, p, t, c, annotation)
    assert new['paid_counts']['image'] > old['paid_counts']['image']
    assert new['paid_counts']['text'] >= 2
    assert s == before
    assert new['reason'] != 'observed_conditions_declared_sufficient'
    assert annotation['semantic_truth_verified'] is False


@pytest.mark.parametrize('change', ['quote', 'unobserved', 'self_dependency', 'unknown_dependency', 'eligible_source', 'missing_entry'])
def test_invalid_acquisition_is_rejected(change):
    s, p, d, r, t, c = fixture()
    e = r['acquisition'][0]
    if change == 'quote': e['cached_facts'][0]['quote'] = 'invented completion year'
    if change == 'unobserved': e['cached_facts'][0]['evidence_id'] = 'T36'
    if change == 'self_dependency': e['blocked_by'] = ['date']
    if change == 'unknown_dependency': e['blocked_by'] = ['outside']
    if change == 'eligible_source': e['source_priority']['image'] = 'higher'
    if change == 'missing_entry': r['acquisition'].pop()
    with pytest.raises(AssertionError): validate_acquisition(s, p, d, r)


def test_annotation_cannot_be_reused_at_a_different_semantic_checkpoint():
    s, p, d, r, t, c = fixture()
    annotation = validate_acquisition(s, p, d, r)
    s['hypotheses'][0]['conditions'][0]['status'] = 'supported'
    with pytest.raises(AssertionError, match='checkpoint'): weights(s, p, annotation, c)
