from copy import deepcopy
import json
from pathlib import Path
import pytest
from activeprobe.budget_failure_recovery import recover_previous_plan, recover_initial

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    a = json.loads((ROOT/'outputs/mmqa-single-grok-dynamic35-20261122/updates/D24R1.json').read_text())['allocation']
    return a['state'], a['plan'], {'text':4, 'image':4}


def test_actual_failed_update_retains_committed_records_and_prior_plan():
    state, plan, committed = fixture(); before = deepcopy((state, plan, committed))
    result = recover_previous_plan(state, plan, committed, 'feedback_contract_failure')
    assert result['quotas'] == {'text':6, 'image':6}
    assert result['further_feedback_calls'] == 0 and not result['model_output_repaired']
    assert (state, plan, committed) == before


@pytest.mark.parametrize('committed', [{'text':7,'image':4}, {'text':2,'image':4}, {'text':4,'image':9}])
def test_fallback_cannot_refund_or_rewrite_committed_budget(committed):
    state, plan, _ = fixture()
    with pytest.raises(ValueError): recover_previous_plan(state, plan, committed, 'feedback_contract_failure')


def test_initial_failure_uses_identical_fixed_policy_for_all_llm_arms():
    result = recover_initial({'text':6,'image':6}, {'text':2,'image':2}, 12,
                             {'text':100,'image':100}, 'needs_contract_failure')
    assert result['all_llm_arms_share_fallback'] and result['quotas'] == {'text':6,'image':6}


def test_transport_failure_must_not_silently_become_model_fallback():
    state, plan, committed = fixture()
    with pytest.raises(ValueError): recover_previous_plan(state, plan, committed, 'transport_failure')


def test_malformed_prior_plan_cannot_be_used_as_fallback():
    state, plan, committed = fixture(); plan['quotas'] = {'text':10,'image':10}
    with pytest.raises(ValueError): recover_previous_plan(state, plan, committed, 'feedback_contract_failure')
