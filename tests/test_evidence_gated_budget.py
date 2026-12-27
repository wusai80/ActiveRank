from copy import deepcopy

import pytest

from activeprobe.evidence_gated_budget import gate_update, remaining_plan
from activeprobe.mmqa_conditioned_adapter import fixed_parameters
from activeprobe.observed_budget_loop import commit_batch
from test_conditioned_prefix_budget import fixture


def plan(state, quotas, order=None):
    cursor, steps = dict(state['observed_prefix_depths']), []
    for source, end in order or list(quotas.items()):
        if end <= cursor[source]:
            continue
        steps.append({'planned_depths_before': dict(cursor), 'selected': {
            'source': source, 'start_rank': cursor[source] + 1,
            'end_rank': end, 'raw_cost': end - cursor[source]}})
        cursor[source] = end
    assert cursor == quotas
    return {'action': 'read_planned_prefixes', 'reason': 'fixture', 'quotas': quotas, 'steps': steps}


def setup(quotas=None):
    s, _, v, cfg = fixture()
    s['total_candidate_budget'] = 12
    cfg['metadata_horizon'] = 12
    s['requirements'] = [{'id': 'identity', 'kind': 'explicit_constraint', 'sources': ['text']},
                         {'id': 'appearance', 'kind': 'explicit_constraint', 'sources': ['image']}]
    s['hypotheses'] = [{'id': 'h', 'conditions': [
        {'requirement_id': r['id'], 'status': 'open', 'evidence_ids': []} for r in s['requirements']]}]
    for source in v:
        v[source] = [dict(v[source][0], rank=k, title=source + str(k),
                          table_match_count=int(source == 'image' and k == 9)) for k in range(3, 11)]
    params = fixed_parameters(s)
    quotas = quotas or {'text': 3, 'image': 9}
    old = dict(state=s, parameters=params, preview=v,
               plan=plan(s, quotas, [('text', 3), ('image', quotas['image']), ('text', quotas['text'])]))
    commit = commit_batch(s, old['plan'], 2)
    new = deepcopy(old)
    new['state']['observed_prefix_depths'] = dict(commit['after'])
    new['state']['records'] += [dict(r, id=r['source'] + str(r['rank']), title='seen') for r in commit['records']]
    new['preview'] = {source: [r for r in rows if r['rank'] > commit['after'][source]] for source, rows in v.items()}
    new['plan'] = plan(new['state'], dict(quotas))
    return old, new, commit, cfg


def condition(a, rid, status, refs):
    next(c for c in a['state']['hypotheses'][0]['conditions'] if c['requirement_id'] == rid).update(status=status, evidence_ids=refs)


def test_preserves_long_image_route_when_text_fact_arrives():
    old, new, commit, cfg = setup()
    condition(new, 'identity', 'supported', ['text3'])
    new['plan'] = plan(new['state'], {'text': 6, 'image': 6})
    frozen = deepcopy((old, new, commit, cfg))
    result = gate_update(old, new, commit, cfg)
    assert result['decision'] == 'retain_and_finish'
    assert result['allocation']['plan']['quotas'] == {'text': 3, 'image': 9}
    assert result['audit']['abandoned_routes_without_support'][0]['rank'] == 9
    assert commit_batch(result['allocation']['state'], result['allocation']['plan'], 99)['after'] == {'text': 3, 'image': 9}
    assert (old, new, commit, cfg) == frozen


def test_new_support_can_shift_budget_to_remaining_visual_need():
    old, new, commit, cfg = setup({'text': 6, 'image': 6})
    condition(new, 'identity', 'supported', ['text3'])
    new['plan'] = plan(new['state'], {'text': 3, 'image': 9})
    result = gate_update(old, new, commit, cfg)
    assert result['decision'] == 'accept'
    assert result['audit']['relevant_events'][0]['kind'] == 'resolved'


def test_old_evidence_reinterpretation_or_note_edit_is_not_new_support():
    old, new, commit, cfg = setup({'text': 6, 'image': 6})
    condition(new, 'identity', 'supported', ['text1'])
    new['plan'] = plan(new['state'], {'text': 3, 'image': 9})
    assert gate_update(old, new, commit, cfg)['decision'] == 'retain_and_finish'
    condition(new, 'identity', 'open', ['text3'])
    new['state']['hypotheses'][0]['conditions'][0]['note'] = 'Confidence increased'
    assert gate_update(old, new, commit, cfg)['decision'] == 'retain_and_finish'


def test_explicitly_cited_support_allows_early_stop_but_cannot_verify_truth():
    old, new, commit, cfg = setup()
    for rid, ref in [('identity', 'text3'), ('appearance', 'image3')]:
        condition(new, rid, 'supported', [ref])
    new['plan'] = {'action': 'stop', 'reason': 'observed_conditions_declared_sufficient',
                   'quotas': dict(commit['after']), 'steps': []}
    result = gate_update(old, new, commit, cfg)
    assert result['decision'] == 'accept'
    assert not result['audit']['semantic_correctness_verified']


def test_conflict_can_increase_its_source_without_claiming_candidate_rejection():
    old, new, commit, cfg = setup({'text': 6, 'image': 6})
    condition(new, 'appearance', 'conflicted', ['image1', 'image3'])
    new['plan'] = plan(new['state'], {'text': 3, 'image': 9})
    assert gate_update(old, new, commit, cfg)['decision'] == 'accept'


def test_unrelated_resolved_need_does_not_release_other_visual_route():
    old, new, commit, cfg = setup()
    extra = {'id': 'other_visual', 'kind': 'explicit_constraint', 'sources': ['image']}
    for a in (old, new):
        a['state']['requirements'].append(extra)
        a['state']['hypotheses'][0]['conditions'].append({'requirement_id': 'other_visual', 'status': 'open', 'evidence_ids': []})
        a['parameters'] = fixed_parameters(a['state'])
    condition(new, 'other_visual', 'supported', ['image3'])
    new['plan'] = plan(new['state'], {'text': 9, 'image': 3})
    result = gate_update(old, new, commit, cfg)
    assert result['audit']['relevant_events']
    assert result['decision'] == 'retain_and_finish'


def test_explicit_path_rejection_requires_exact_route_and_new_citation():
    old, new, commit, cfg = setup()
    new['plan'] = plan(new['state'], {'text': 6, 'image': 6})
    event = {'kind': 'path_rejected', 'hypothesis_id': 'h', 'requirement_id': 'appearance',
             'source': 'image', 'rank': 9, 'title': 'image9', 'evidence_ids': ['image3'],
             'explanation': 'New evidence explicitly rules out this depicted entity.'}
    assert gate_update(old, new, commit, cfg, [event])['decision'] == 'accept'
    for mutation in ({'evidence_ids': ['image1']}, {'rank': 8}, {'evidence_ids': ['unread9']}):
        with pytest.raises(ValueError):
            gate_update(old, new, commit, cfg, [dict(event, **mutation)])


def test_candidate_cannot_disappear_without_new_rejection():
    old, new, commit, cfg = setup()
    for a in (old, new):
        h = deepcopy(a['state']['hypotheses'][0]); h['id'] = 'alternative'
        a['state']['hypotheses'].append(h)
        a['parameters'] = fixed_parameters(a['state'])
    new['state']['hypotheses'] = new['state']['hypotheses'][1:]
    del new['parameters']['hypotheses']['h']
    assert gate_update(old, new, commit, cfg)['decision'] == 'retain_and_finish'
    event = dict(kind='candidate_rejected', hypothesis_id='h', evidence_ids=['text3'], explanation='Direct contradictory fact.')
    assert gate_update(old, new, commit, cfg, [event])['decision'] == 'accept'


def test_rejects_invalid_commit_refund_and_unread_support():
    old, new, commit, cfg = setup()
    broken = deepcopy(commit); broken['records'][0]['rank'] = 4
    with pytest.raises(ValueError):
        gate_update(old, new, broken, cfg)
    with pytest.raises(ValueError):
        remaining_plan(old, {'text': 4, 'image': 3})
    condition(new, 'appearance', 'supported', ['image9'])
    with pytest.raises(ValueError):
        gate_update(old, new, commit, cfg)
