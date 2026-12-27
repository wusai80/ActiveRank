from copy import deepcopy
import pytest

from activeprobe.aggregate_once import checkpoint, continue_selection, validate
from activeprobe.metadata_jump_probe import select


def fixture():
    rows = {s: [dict(id=f'{prefix}{i:02d}', doc_id=f'{prefix}-doc-{i}', rank=i,
                     title=f'{s} title {i}', action='read') for i in range(1, 19)]
            for s, prefix in [('text', 'T'), ('image', 'I')]}
    cfg = dict(metadata_horizon=36, repeat_title_discount=.25, exploration_weight=.2,
               scope_weight=.4, cross_source_weight=.2, rank_weight=.2, rank_offset=60)
    return rows, cfg


def test_checkpoint_and_neutral_continuation_reproduce_static_jump():
    timelines, cfg = fixture(); timelines['image'][15]['scope_match'] = True
    quotas = {'text': 13, 'image': 17}
    cp = checkpoint(timelines, quotas, cfg)
    assert sum(map(len, cp.values())) == 8
    p = continue_selection(timelines, cp, {s: quotas[s]-len(cp[s]) for s in cp}, [], cfg)
    baseline = select(timelines, quotas, cfg)
    assert all(p['details'][s]['read_ids'] == baseline[s]['read_ids'] for s in cp)


def test_feedback_changes_selection_without_refunding_paid_records():
    timelines, cfg = fixture(); cp = checkpoint(timelines, {'text': 15, 'image': 15}, cfg)
    before = deepcopy(timelines)
    p = continue_selection(timelines, cp, {'text': 1, 'image': 0},
                           [{'id': 'T18', 'decision': 'prioritize'}], cfg)
    assert p['details']['text']['read_ids'][-1] == 'T18'
    assert p['paid_counts'] == {'text': 5, 'image': 4}
    assert timelines == before


def response_fixture():
    payload = dict(question='Which film is red?', documents=[{'id': 'T01'}, {'id': 'C01'}],
                   images=[{'id': 'I01'}], remaining_metadata={'text': [{'id': 'T02'}], 'image': [{'id': 'I02'}]},
                   remaining_budget=2)
    response = dict(evidence_summary=[dict(claim='observed', evidence_ids=['T01'])],
                    requirements=[dict(id='R1', question_span='red', kind='explicit_constraint',
                                       relation='color', status='open', evidence_ids=[], sources=['image'])],
                    candidate_decisions=[], additional_quota={'text': 1, 'image': 1}, stop=False,
                    allocation_reason='uncertain metadata, explore both')
    return response, payload


def test_unread_citations_and_unsupported_stop_rejected():
    r, p = response_fixture(); validate(r, p)
    r['evidence_summary'][0]['evidence_ids'] = ['I02']
    with pytest.raises(AssertionError): validate(r, p)
    r, p = response_fixture(); r['stop'] = True; r['additional_quota'] = {'text': 0, 'image': 0}
    with pytest.raises(AssertionError): validate(r, p)


def test_stop_and_integer_budget_validation():
    r, p = response_fixture(); r['additional_quota']['text'] = True
    with pytest.raises(AssertionError): validate(r, p)
    r, p = response_fixture(); r['stop'] = True; r['additional_quota'] = {'text': 0, 'image': 0}
    r['requirements'][0].update(status='supported', evidence_ids=['I01'])
    validate(r, p)


def test_deferred_is_not_deleted_and_alias_still_requires_representative():
    rows, cfg = fixture(); rows['image'][-1].update(action='exact_alias', representative='I17')
    cp = checkpoint(rows, {'text': 15, 'image': 15}, cfg)
    p = continue_selection(rows, cp, {'text': 14, 'image': 13},
                           [{'id': 'I17', 'decision': 'defer'}], cfg)
    assert 'I17' in p['details']['image']['read_ids']
    assert p['details']['image']['exact_alias_ids'] == ['I18']
