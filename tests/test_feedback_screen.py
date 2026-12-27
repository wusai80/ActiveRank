from copy import deepcopy

import pytest

from activeprobe.feedback_screen import screen_feedback
from test_evidence_gated_budget import setup


def packets():
    old, new, commit, cfg = setup({'text': 6, 'image': 6})
    def packet(a):
        result = {'question': 'Who won the Berlin tennis title?', 'documents': [], 'images': [],
                  'observed_prefix_depths': dict(a['state']['observed_prefix_depths'])}
        for r in a['state']['records']:
            row = dict(id=r['id'], library=r['source'], rank=r['rank'], title=r['title'])
            if r['source'] == 'text':
                row['content'] = 'Berlin tennis winner is Alice.'
                result['documents'].append(row)
            else:
                row['file'] = r['id'] + '.png'; result['images'].append(row)
        return result
    reviewed, pending = packet(old), packet(new)
    pending['new_observation_ids'] = [r['source'] + str(r['rank']) for r in commit['records']]
    hashes = {r['id']: 'a' * 64 for r in pending['images']}
    return old, reviewed, pending, hashes


def test_exact_repeats_skip_without_mutating_state_or_refunding_budget():
    a, old, new, hashes = packets(); before = deepcopy((a, old, new))
    r = screen_feedback(a, old, new, hashes, hashes)
    assert r['action'] == 'defer' and r['safe_skip_pending'] == 2
    assert r['raw_budget_refunded'] == 0 and r['pending_raw_records'] == 2
    assert (a, old, new) == before


@pytest.mark.parametrize('change', ['number', 'negation', 'image_pixels', 'image_title'])
def test_small_critical_changes_are_not_exact_duplicates(change):
    a, old, new, hashes = packets()
    if change == 'number': new['documents'][-1]['content'] += ' In 2024.'
    if change == 'negation': new['documents'][-1]['content'] = 'Alice did not win Berlin tennis.'
    if change == 'image_pixels': hashes = dict(hashes, image3='b' * 64)
    if change == 'image_title': new['images'][-1]['title'] = 'Different person'
    old_hashes = {r['id']: 'a' * 64 for r in old['images']}
    assert screen_feedback(a, old, new, old_hashes, hashes)['action'] == 'call'


def test_unrelated_text_is_deferred_but_rechecked_at_bound():
    a, old, new, hashes = packets()
    new['documents'][-1]['content'] = 'Basalt magma crystallizes underground.'
    new['documents'][-1]['title'] = 'Geology'
    assert screen_feedback(a, old, new, hashes, hashes)['action'] == 'defer'
    r = screen_feedback(a, old, new, hashes, hashes, max_weak_pending=1)
    assert r['action'] == 'call' and r['forced_weak_recheck']


def test_bound_candidate_mismatch_can_defer_novel_image_but_unbound_cannot():
    a, old, new, hashes = packets(); old_hashes = dict(hashes); hashes['image3'] = 'b' * 64
    assert screen_feedback(a, old, new, old_hashes, hashes)['action'] == 'call'
    a['parameters']['hypotheses']['h']['appearance']['entity_titles'] = ['Berlin']
    new['images'][-1]['title'] = 'Volcano'
    r = screen_feedback(a, old, new, old_hashes, hashes)
    assert r['action'] == 'defer' and r['weak_pending'] == 1


def test_planned_endpoint_is_not_silenced_by_a_weak_proxy():
    a, old, new, hashes = packets()
    a['preview']['image'][0]['table_match_count'] = 1
    # Make image3 an explicit selected endpoint in the existing plan.
    from test_evidence_gated_budget import plan
    a['plan'] = plan(a['state'], {'text': 6, 'image': 6}, [('text', 3), ('image', 3), ('text', 6), ('image', 6)])
    a['parameters']['hypotheses']['h']['appearance']['entity_titles'] = []
    new['images'][-1]['title'] = 'Unfamiliar'; hashes['image3'] = 'b' * 64
    r = screen_feedback(a, old, new, {'image1': 'a' * 64, 'image2': 'a' * 64}, hashes)
    assert any(x['reason'] == 'previously_planned_semantic_endpoint' for x in r['records'])
    assert r['action'] == 'call'


def test_refuses_dropped_pending_or_rewritten_reviewed_records():
    a, old, new, hashes = packets()
    new['new_observation_ids'] = ['text3']
    with pytest.raises(ValueError): screen_feedback(a, old, new, hashes, hashes)
    a, old, new, hashes = packets(); new['documents'][0]['content'] += ' rewritten'
    with pytest.raises(ValueError): screen_feedback(a, old, new, hashes, hashes)
