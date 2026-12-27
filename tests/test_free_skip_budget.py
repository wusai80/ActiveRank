from copy import deepcopy

import pytest

from activeprobe.free_skip_budget import FrozenScreen, fill_quotas
from activeprobe.feedback_screen import screen_feedback
from test_feedback_screen import packets


def fixture():
    a, old, pending, hashes = packets()
    a['state']['total_candidate_budget'] = 30
    rows = {s: deepcopy(pending[key]) for s, key in [('text', 'documents'), ('image', 'images')]}
    for s in rows:
        for k in range(4, 9):
            r = dict(rows[s][-1], id=s + str(k), rank=k)
            if s == 'text':
                r['content'] = f'Berlin tennis winner number {k}'
            else:
                r['file'] = r['id'] + '.png'
                hashes[r['id']] = f'{k:064x}'
            rows[s].append(r)
    return a, old, pending, rows, hashes


def test_classifier_matches_frozen_feedback_rules():
    a, old, pending, rows, hashes = fixture()
    pending['documents'][-1]['title'] = 'Geology'
    pending['documents'][-1]['content'] = 'Basalt magma crystallizes underground.'
    expected = screen_feedback(a, old, pending, hashes, hashes)
    screen = FrozenScreen(a, old, hashes)
    by_id = {r['id']: r for r in pending['documents'] + pending['images']}
    for r in expected['records']:
        assert screen.classify(by_id[r['id']]) == (r['kind'], r['reason'])


def test_skipped_duplicates_are_free_but_initial_reads_stay_charged():
    a, old, _, rows, hashes = fixture()
    r = fill_quotas(a, old, rows, hashes, {'text': 4, 'image': 4}, 'safe_only')
    assert r['paid_counts'] == {'text': 4, 'image': 4}
    assert r['scanned_depths'] == {'text': 5, 'image': 5}
    assert r['selected_ids']['text'] == ['text1', 'text2', 'text4', 'text5']
    assert r['selected_ids']['image'] == ['image1', 'image2', 'image4', 'image5']
    assert all(x['raw_budget_charge'] == 0 for x in r['decisions'] if x['skipped'])


def test_weak_filter_is_explicit_and_does_not_modify_semantics():
    a, old, _, rows, hashes = fixture()
    rows['text'][2].update(title='Geology', content='Basalt magma crystallizes underground.')
    before = deepcopy(a)
    safe = fill_quotas(a, old, rows, hashes, {'text': 3, 'image': 2}, 'safe_only')
    weak = fill_quotas(a, old, rows, hashes, {'text': 3, 'image': 2}, 'safe_and_weak')
    assert safe['selected_ids']['text'][-1] == 'text3'
    assert weak['selected_ids']['text'][-1] == 'text4'
    assert a == before


def test_horizon_limits_scanning_and_read_quota_cannot_refund():
    a, old, _, rows, hashes = fixture()
    r = fill_quotas(a, old, rows, hashes, {'text': 7, 'image': 7}, 'safe_only', horizon=4)
    assert r['paid_counts'] == {'text': 3, 'image': 3}
    assert r['scanned_depths'] == {'text': 4, 'image': 4}
    with pytest.raises(ValueError):
        fill_quotas(a, old, rows, hashes, {'text': 1, 'image': 2}, 'safe_only')
