"""Offline candidate: expose bound-title endpoints to the unchanged static scorer.

A native title chosen by the LLM is a routing cue, never proof of a fact.
Keep legacy actions and add the nearest reachable bound title per open
hypothesis/requirement/source. Charge every intervening raw record. No joint
quota enumeration, new feature weights, probability claims or observed updates.
"""
from copy import deepcopy
from math import fsum
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_prefix_budget import (
    validate, choose_prefix, score_action, condition_maps, potential,
    action_candidates as legacy_action_candidates,
)


def action_candidates(state, parameters, preview):
    actions = legacy_action_candidates(state, parameters, preview)
    endpoints = {(a['source'], a['end_rank']) for a in actions}
    remaining = state['total_candidate_budget'] - sum(state['observed_prefix_depths'].values())
    requirements = {r['id']: r for r in state['requirements']}
    for source, depth in sorted(state['observed_prefix_depths'].items()):
        limit = min(state['queue_lengths'][source], depth + remaining)
        for hid, cells in condition_maps(state).items():
            for rid, cell in cells.items():
                parameter = parameters['hypotheses'][hid][rid]
                if (cell['status'] not in ('open', 'conflicted')
                    or requirements[rid]['kind'] == 'computation'
                    or parameter['source_affinity'][source] == 'none'):
                    continue
                bound = {title_key(t) for t in parameter['entity_titles']}
                match = next((row['rank'] for row in preview[source]
                              if depth < row['rank'] <= limit
                              and title_key(row['title']) in bound), None)
                if match is not None:
                    endpoints.add((source, match))
    return [{'source': source, 'start_rank': state['observed_prefix_depths'][source] + 1,
             'end_rank': end, 'raw_cost': end - state['observed_prefix_depths'][source]}
            for source, end in sorted(endpoints)]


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
