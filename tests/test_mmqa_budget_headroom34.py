import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('audit', Path(__file__).resolve().parents[1] / 'scripts/mmqa_budget_headroom34.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize('depths,budget,floor,category,interval', [
    ({'text': 1, 'image': 1}, 4, 2, 'uniform_sufficient', [2, 2]),
    ({'text': 2, 'image': 4}, 6, 2, 'allocation_opportunity', [2, 2]),
    ({'text': 5, 'image': 2}, 8, 2, 'allocation_opportunity', [5, 6]),
    ({'text': 1, 'image': 7}, 8, 2, 'prefix_unreachable', None),
    ({'text': 1, 'image': 7}, 8, 1, 'allocation_opportunity', [1, 1]),
    ({'text': 3, 'image': 4}, 6, 2, 'prefix_unreachable', None),
    ({'text': None, 'image': 1}, 8, 2, 'prefix_unreachable', None),
])
def test_budget_and_initial_observation_floor(depths, budget, floor, category, interval):
    row = audit.classify(depths, budget, floor)
    assert row['category'] == category
    assert row['text_quota_interval_at_full_budget'] == interval


def test_all_support_records_required_and_missing_not_treated_as_rank_zero():
    q = {'supporting_context': [{'doc_part': 'text', 'doc_id': 'a'}, {'doc_part': 'text', 'doc_id': 'c'}, {'doc_part': 'image', 'doc_id': 'i'}]}
    assert audit.support_depths(q, {'text': ['a', 'b', 'c'], 'image_clip': ['i']}) == {'text': 3, 'image': 1}
    assert audit.support_depths(q, {'text': ['a', 'b'], 'image_clip': ['i']}) == {'text': None, 'image': 1}


def test_opposite_quota_demands_leave_adaptive_headroom_beyond_shared_split():
    rows = [audit.classify(d, 6, 2) for d in ({'text': 2, 'image': 4}, {'text': 4, 'image': 2}, {'text': 2, 'image': 2})]
    summary = audit.summarize(rows, 6, 2)
    assert summary['annotation_feasible'] == 3
    assert summary['best_shared_split_audit_only']['covered'] == 2
    assert summary['oracle_gain_over_best_shared_split'] == 1


def test_single_direction_opportunity_is_not_evidence_of_query_adaptivity():
    rows = [audit.classify(d, 8, 2) for d in ({'text': 2, 'image': 6}, {'text': 1, 'image': 5}, {'text': 2, 'image': 2})]
    summary = audit.summarize(rows, 8, 2)
    assert summary['oracle_gain_over_uniform'] == 2
    assert summary['oracle_gain_over_best_shared_split'] == 0
