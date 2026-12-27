import numpy as np
import pytest
from activeprobe.image_redundancy import ImageRedundancy, fill_image_quota


def fixture():
    records = [dict(id=f'I{k}', rank=k, doc_id=str(k), title=f'Different entity {k}') for k in range(1, 6)]
    hashes = dict(I1='a'*64, I2='b'*64, I3='a'*64, I4='d'*64, I5='e'*64)
    vectors = {r['id']: np.array([1., 0.]) for r in records}
    return records, hashes, vectors


def test_exact_cross_title_duplicate_keeps_identity_and_fills_slot():
    records, hashes, vectors = fixture()
    r = fill_image_quota(records, hashes, vectors, 2, 3)
    assert r['paid_ids'] == ['I1', 'I2', 'I4']
    assert r['evidence_ids'] == ['I1', 'I2', 'I3', 'I4']
    assert r['aliases'][0] == dict(id='I3', title='Different entity 3', doc_id='3',
                                 representative='I1', kind='same_exact_visual_payload')


def test_identical_vectors_do_not_license_evidence_aliases():
    records, hashes, vectors = fixture()
    r = fill_image_quota(records, hashes, vectors, 2, 3, threshold=.995)
    assert r['evidence_ids'] == ['I1', 'I2', 'I3']
    assert len(r['aliases']) == 1
    assert [d['action'] for d in r['decisions']] == ['exact_alias', 'near_discard', 'near_discard']
    assert r['paid_count'] == 2


def test_no_refund_and_no_similarity_chains():
    records, hashes, vectors = fixture()
    hashes['I2'] = hashes['I1']
    r = fill_image_quota(records, hashes, vectors, 2, 3)
    assert r['paid_count'] == 3 and r['paid_ids'][:2] == ['I1', 'I2']
    with pytest.raises(ValueError): fill_image_quota(records, hashes, vectors, 2, 1)
    screen = ImageRedundancy(hashes, vectors, ['I1'], .995)
    assert screen.classify('I4')['action'] == 'near_discard'
    assert screen.kept == ['I1']  # A rejected item never becomes a representative.
