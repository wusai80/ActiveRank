"""Corrected static planning: computation is never a retrieval bottleneck.

The frozen v2 planner remains intact for reproducing completed experiments.
This module changes the scoring projection only, not observed conditions or
semantic stopping assertions. Pure computation still stays in the full state.
"""
from copy import deepcopy
from math import fsum
from activeprobe.conditioned_prefix_budget import (
    validate, choose_prefix, action_candidates, score_action, condition_maps, potential,
)


def plan_static(state, parameters, preview, config):
    validate(state, parameters, preview, config)
    first = choose_prefix(state, parameters, preview, config)
    if first['action'] != 'extend':
        return {'action': first['action'], 'reason': first['reason'],
                'quotas': dict(state['observed_prefix_depths']), 'steps': [],
                'observed_state_changed': False}
    retrieval_ids = {r['id'] for r in state['requirements'] if r['kind'] != 'computation'}
    planning = deepcopy(state)
    coverage = {hid: {rid: float(c['status'] in ('supported', 'given'))
                     for rid, c in cells.items() if rid in retrieval_ids}
                for hid, cells in condition_maps(state).items()}
    steps = []
    while sum(planning['observed_prefix_depths'].values()) < state['total_candidate_budget']:
        depths = planning['observed_prefix_depths']
        tail = {m: [row for row in rows if row['rank'] > depths[m]] for m, rows in preview.items()}
        candidates = action_candidates(planning, parameters, tail)
        if not candidates:
            return {'action': 'review', 'reason': 'no_planning_action_before_cap',
                    'quotas': dict(depths), 'steps': steps, 'observed_state_changed': False}
        scored = []
        for action in candidates:
            local = score_action(state, parameters, preview, config, action)
            gains = []; updated = deepcopy(coverage)
            for hid, forecast in local['forecasts_by_hypothesis'].items():
                for rid, cell in forecast['requirements'].items():
                    if rid in retrieval_ids:
                        updated[hid][rid] = max(coverage[hid][rid], cell['forecast'])
                gains.append(potential(list(updated[hid].values()), config['alpha'])-
                             potential(list(coverage[hid].values()), config['alpha']))
            gain = fsum(gains)/len(gains)
            scored.append(dict(action, utility_gain=gain, score=gain/action['raw_cost'],
                               predicted_coverage=updated))
        scored.sort(key=lambda a: (-a['score'], a['raw_cost'], depths[a['source']], a['source'], a['end_rank']))
        if scored[0]['score'] > 0:
            selected = scored[0]; reason = 'planning_gain_per_raw_record'
        else:
            selected = min((a for a in scored if a['raw_cost'] == 1),
                           key=lambda a: (depths[a['source']], a['source']))
            reason = 'zero_proxy_explore_one_not_sufficiency'
        steps.append({'planned_depths_before': dict(depths), 'selected': selected,
                      'reason': reason, 'candidates': scored})
        coverage = selected['predicted_coverage']
        depths[selected['source']] = selected['end_rank']
        assert len(steps) <= state['total_candidate_budget']-sum(state['observed_prefix_depths'].values())
    return {'action': 'read_planned_prefixes', 'reason': 'static_budget_plan_complete',
            'quotas': dict(planning['observed_prefix_depths']), 'steps': steps,
            'observed_state_changed': False, 'forecast_is_not_evidence': True,
            'scoring_excludes_computation_kind': True}
