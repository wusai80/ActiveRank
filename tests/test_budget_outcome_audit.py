import pytest
from activeprobe.budget_outcome_audit import diagnose


def queues():
    return {'text':[f't{i}' for i in range(1,21)],'image':[f'i{i}' for i in range(1,21)]}


def test_covered_wrong_answer_is_not_counted_as_allocation_miss():
    r=diagnose(['t2','i4'],queues(),{'text':4,'image':4},{'list_em':0})
    assert r['selected_prefix_support_covered']
    assert r['diagnostic_category']=='covered_but_reader_or_evidence_contract_issue'


def test_feasible_miss_and_unreachable_support_are_distinct():
    a=diagnose(['t2','i4'],queues(),{'text':6,'image':2},{'list_em':0})
    b=diagnose(['t13','i12'],queues(),{'text':6,'image':2},{'list_em':0})
    assert a['diagnostic_category']=='missed_annotated_support_within_feasible_budget'
    assert b['diagnostic_category']=='annotated_support_unreachable_under_prefix_cap'


def test_reader_transport_failure_preserves_measurable_allocation_coverage():
    r=diagnose(['t2','i4'],queues(),{'text':4,'image':4},None)
    assert r['selected_prefix_support_covered'] is True and r['diagnostic_category']=='pipeline_incomplete'


def test_missing_plan_remains_unmeasured_instead_of_fabricated_zero():
    r=diagnose(['t2','i4'],queues(),None,None)
    assert r['selected_prefix_support_covered'] is None


def test_annotation_unranked_and_over_budget_checks():
    assert not diagnose(['unranked'],queues(),None,None)['annotated_support_feasible']
    with pytest.raises(ValueError):diagnose(['t1'],queues(),{'text':4,'image':5},{'list_em':0})
