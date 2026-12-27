"""Predeclared allocation fallback, without repairing a model's bad output.

Coverage is evaluated on actual selected prefixes. A protocol failure remains
a separate event even when fallback already has all annotated evidence.
Transport/access violations are not inputs to this recovery policy.
"""
from copy import deepcopy


def validate_final_prefix(quotas, committed, cap, lengths):
    if set(quotas) != set(committed) or set(quotas) != set(lengths):
        raise ValueError('Source sets differ')
    if type(cap) is not int or cap < 1:
        raise ValueError('Invalid cap')
    if any(type(committed[s]) is not int or type(quotas[s]) is not int
           or type(lengths[s]) is not int or not 0 <= committed[s] <= quotas[s] <= lengths[s]
           for s in quotas):
        raise ValueError('Fallback would refund reads or exceed a queue')
    if sum(quotas.values()) > cap:
        raise ValueError('Fallback exceeds cap')
    return deepcopy(quotas)


def recover_previous_plan(previous_state, previous_plan, committed, reason):
    if reason not in ('feedback_contract_failure', 'feedback_review'):
        raise ValueError('Only declared model-output failures can fall back')
    if previous_plan['action'] != 'read_planned_prefixes':
        raise ValueError('No valid continuing plan to recover')
    if set(committed) != set(previous_state['observed_prefix_depths']) or any(
            committed[s] < previous_state['observed_prefix_depths'][s] for s in committed):
        raise ValueError('Committed prefix regressed')
    quotas = validate_final_prefix(previous_plan['quotas'], committed,
                                   previous_state['total_candidate_budget'], previous_state['queue_lengths'])
    return {'action': 'execute_last_valid_plan', 'quotas': quotas,
            'committed_depths': deepcopy(committed), 'fallback_reason': reason,
            'model_output_repaired': False, 'further_feedback_calls': 0}


def recover_initial(reference_quotas, committed, cap, lengths, reason):
    if reason not in ('needs_contract_failure', 'initial_parameters_contract_failure', 'initial_review'):
        raise ValueError('Only declared initial failures can use the fixed reference')
    return {'action': 'execute_shared_fixed_reference',
            'quotas': validate_final_prefix(reference_quotas, committed, cap, lengths),
            'committed_depths': deepcopy(committed), 'fallback_reason': reason,
            'model_output_repaired': False, 'all_llm_arms_share_fallback': True}
