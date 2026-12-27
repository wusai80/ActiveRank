import pytest
from activeprobe.offline_prefix_coverage import quota, support_depths, covered, first_complete, ideal_minimum


def test_last_support_counts_all_intervening_records():
    order=dict(text=[f't{i}' for i in range(1,40)],image=[f'i{i}' for i in range(1,40)])
    d,p=support_depths(order,dict(text=['t3','t7'],image=['i20']))
    assert d==dict(text=7,image=20)
    assert ideal_minimum(d)==27
    first=first_complete(d,2)
    assert first==dict(budget=39,quotas=dict(text=19,image=20),last_added_source='image')
    assert not covered(d,quota(38,2))


def test_missing_or_outside_horizon_support_is_not_silently_removed():
    d,_=support_depths(dict(text=['a','b'],image=['c','d']),dict(text=['missing'],image=['c']))
    assert d['text'] is None and first_complete(d,2) is None and ideal_minimum(d) is None
    assert first_complete(dict(text=2,image=37),1) is None


def test_initial_reads_remain_charged_even_with_one_or_no_supports():
    d,_=support_depths(dict(text=['a','b'],image=['c','d']),dict(text=[],image=['c']))
    assert ideal_minimum(d)==4 and first_complete(d,2)['budget']==4


def test_all_fixed_policies_are_monotonic_with_exact_paid_budget():
    for n in (1,2,3):
        old=dict(text=2,image=2)
        for b in range(4,73):
            k=quota(b,n)
            assert sum(k.values())==b
            assert all(2<=k[s]<=36 and k[s]>=old[s] for s in k)
            old=k
        assert old==dict(text=36,image=36)


def test_small_or_impossible_budget_rejected():
    for budget in (3,73):
        with pytest.raises(ValueError):quota(budget,2)
