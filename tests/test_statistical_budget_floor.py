import pytest
from activeprobe.depth_probability import statistical_quotas
from activeprobe.statistical_budget_floor import statistical_quotas_with_floor


def test_floor_one_preserves_existing_baseline():
    d = {'text': [.3, .1, .1, .2, .1, .1, .1], 'image': [.1, .1, .1, .1, .3, .2, .1]}
    for b in range(2, 13):
        assert statistical_quotas_with_floor(d, b, 1) == statistical_quotas(d, b)


def test_two_observed_records_are_never_unread():
    d = {'text': [.8, .01, .01, .01, .01, .01, .15], 'image': [.01, .01, .1, .1, .2, .3, .28]}
    for b in range(4, 13):
        q = statistical_quotas_with_floor(d, b)
        assert sum(q.values()) == b and min(q.values()) >= 2
    with pytest.raises(ValueError): statistical_quotas_with_floor(d, 3)
