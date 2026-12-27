"""Online ledger adapter of the frozen v4 scoring rule.

Supports noncontiguous observations after deterministic free filtering.
No scoring coefficients or acquisition rules change.

Consumes frozen LLM needs/affinities and an ordinary filter's source timelines.
Planning exposure is a diversity discount, never evidence of semantic support.
No answer, support labels, global quota enumeration or model calls are inputs.
"""
from collections import Counter
from math import fsum, isfinite

from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_prefix_budget import READY, condition_maps
from activeprobe.conditional_acquisition import weights as acquisition_weights
from activeprobe.dependency_routing import priority_weights, joint_bonus


def entity_key(title):
    """Conservative club suffix alias for routing only, never evidence identity."""
    key = title_key(title)
    for suffix in (' a f c', ' f c'):
        if key.endswith(suffix):
            return key[:-len(suffix)]
    return key


def table_keys(table):
    return {entity_key(cell) for row in table['rows'] for cell in row
            if isinstance(cell, str) and len(entity_key(cell)) >= 3
            and any(c.isalpha() for c in cell)}


def plan(state, parameters, timelines, config, acquisition=None, hypothesis_priorities=None):
    """Allocate paid records; each source's filtered ranking remains in order.

    Timeline rows: rank, id, title, action (read/exact_alias/*_discard),
    scope_match, question_match, cross_source_match. All first observed rows
    must be read. Discards and aliases must come from the same frozen filter
    policy; this function does not infer irrelevance or equivalence itself.
    """
    sources = sorted(state['observed_prefix_depths'])
    assert set(sources) == set(timelines)
    cap = state['total_candidate_budget']
    depths = dict(state.get('observed_scan_depths', state['observed_prefix_depths']))
    paid = dict(state.get('observed_paid_counts', state['observed_prefix_depths']))
    assert set(depths) == set(paid) == set(sources)
    assert sum(paid.values()) <= cap
    for name in ('exploration_weight', 'scope_weight', 'cross_source_weight', 'rank_weight',
                 'repeat_title_discount', 'outside_binding_discount', 'exposure_exponent'):
        assert isfinite(config[name]) and 0 <= config[name] <= 1
    assert config['exploration_weight'] > 0
    assert config['rank_offset'] > 0 and config['cue_endpoints_per_source'] >= 1
    assert config['affinity_values']['none'] == 0
    assert 0 < config['affinity_values']['auxiliary'] < config['affinity_values']['direct'] == 1
    for s in sources:
        rows = timelines[s]
        assert [r['rank'] for r in rows] == list(range(1, len(rows)+1))
        assert len(rows) <= config['metadata_horizon']
        assert len(rows) >= depths[s]
        assert sum(r['action'] == 'read' for r in rows[:depths[s]]) == paid[s]
        assert 0 <= paid[s] <= depths[s]
        assert all(r['action'] in ('read', 'exact_alias', 'near_discard', 'low_match_discard') for r in rows)
        kept = set()
        for row in rows:
            if row['action'] == 'exact_alias':
                assert row['representative'] in kept, 'Alias must refer to an earlier retained record'
            if row['action'] == 'read':
                kept.add(row['id'])
    cells = condition_maps(state)
    routing_weights = acquisition_weights(state, parameters, acquisition, config)
    hweights = priority_weights(state, parameters, hypothesis_priorities, config)
    htotal = fsum(hweights.values())
    needs = {r['id']: r for r in state['requirements'] if r['kind'] != 'computation'}
    demand = {s: [] for s in sources}
    for hid, conditions in cells.items():
        for rid, cell in conditions.items():
            if rid not in needs or cell['status'] not in ('open', 'conflicted'):
                continue
            p = parameters['hypotheses'][hid][rid]
            for s in sources:
                level = config['affinity_values'][p['source_affinity'][s]]
                if level:
                    assert s in needs[rid]['sources']
                    demand[s].append((hid, rid, level * routing_weights.get((hid, rid, s), 1.0), p))
    seen = {s: Counter(entity_key(r['title']) for r in timelines[s][:depths[s]] if r['action'] == 'read') for s in sources}
    initial = dict(paid)
    # A sole provider of an unresolved need retains a fair share until actual
    # semantic feedback closes that need. Routing cues cannot release it.
    eligible = [s for s in sources if demand[s]]
    exclusive = {}
    for hid, conditions in cells.items():
        for rid, cell in conditions.items():
            if rid not in needs or cell['status'] not in ('open', 'conflicted'):
                continue
            providers = [s for s in sources if parameters['hypotheses'][hid][rid]['source_affinity'][s] != 'none']
            if len(providers) == 1:
                source = providers[0]
                exclusive[source] = max(exclusive.get(source, 0.0), min(1.0, hweights[hid] * routing_weights.get((hid, rid, source), 1.0)))
    fraction = config['exclusive_need_reserve_fraction']
    assert isfinite(fraction) and 0 <= fraction <= 1
    fair_extra = (cap - sum(initial.values())) / max(1, len(eligible))
    reserves = {s: initial[s] + min(
        sum(r['action'] == 'read' for r in timelines[s][depths[s]:]),
        int(fraction * exclusive[s] * fair_extra) if s in exclusive else 0) for s in sources}
    steps = []

    def result(reason):
        selected = {s: [r['id'] for r in timelines[s][:depths[s]] if r['action'] in ('read', 'exact_alias')] for s in sources}
        return dict(reason=reason, paid_counts=paid, scan_depths=depths, selected_evidence_ids=selected,
                    steps=steps, observed_state_changed=False, calibrated_probability=False,
                    semantic_updates_performed=False, paid_budget=cap, exclusive_need_reserves=reserves)

    all_ready = all(c['status'] in READY for cond in cells.values() for c in cond.values())
    if all_ready:
        return result('observed_conditions_declared_sufficient' if len(cells) == 1 or state.get('answer_consistent', False)
                      else 'unresolved_interpretation_agreement')

    def value(row, source, p, level, local_seen, local_paid):
        key = entity_key(row['title'])
        novelty = config['repeat_title_discount'] if key and local_seen[key] else 1.0
        channels = p['cue_channels']
        scope = (('table' in channels and row.get('scope_match', False)) or
                 ('question' in channels and row.get('question_match', False)))
        cross = 'observed_entity' in channels and row.get('cross_source_match', False)
        bound = {entity_key(t) for t in p['entity_titles']}
        binding = config['outside_binding_discount'] if bound and key not in bound else 1.0
        rank_prior = (config['rank_offset'] + 1) / (config['rank_offset'] + row['rank'])
        proxy = (config['exploration_weight'] * novelty + config['scope_weight'] * float(scope) * novelty
                 + config['cross_source_weight'] * float(cross) * novelty + config['rank_weight'] * rank_prior * novelty)
        # Local exposure discounts repeated spending, not unresolved need truth.
        exposure = (1 + local_paid - initial[source]) ** config['exposure_exponent']
        return level * binding * proxy / exposure

    while sum(paid.values()) < cap:
        remaining = cap - sum(paid.values())
        candidates = []
        for s in sources:
            if not demand[s]:
                continue
            unread = timelines[s][depths[s]:]
            spendable = remaining - sum(max(0, reserves[other] - paid[other]) for other in sources if other != s)
            if spendable <= 0:
                continue
            read_rows = [r for r in unread if r['action'] == 'read'][:spendable]
            if not read_rows:
                # Deterministic free entries can still carry exact-alias metadata.
                if unread:
                    depths[s] = len(timelines[s])
                continue
            endpoints = {read_rows[0]['rank']}
            cue_titles = set()
            for r in read_rows:
                clue = any(('table' in p['cue_channels'] and r.get('scope_match', False)) or
                           ('question' in p['cue_channels'] and r.get('question_match', False)) or
                           ('observed_entity' in p['cue_channels'] and r.get('cross_source_match', False)) or
                           entity_key(r['title']) in {entity_key(t) for t in p['entity_titles']}
                           for _, _, _, p in demand[s])
                key = entity_key(r['title'])
                if clue and key not in cue_titles:
                    cue_titles.add(key)
                    endpoints.add(r['rank'])
                    if len(cue_titles) >= config['cue_endpoints_per_source']:
                        break
            for end in sorted(endpoints):
                block = [r for r in unread if r['rank'] <= end and r['action'] == 'read']
                local_seen = seen[s].copy()
                local_paid = paid[s]
                contributions = []
                for r in block:
                    # Average within hypothesis prevents verbose need splitting
                    # from buying that hypothesis unlimited source budget.
                    by_h = {}
                    for hid, rid, level, p in demand[s]:
                        by_h.setdefault(hid, []).append(value(r, s, p, level, local_seen, local_paid))
                    contributions.append(fsum(hweights[hid] * fsum(v)/len(v) for hid, v in by_h.items()) / htotal)
                    local_seen[entity_key(r['title'])] += 1
                    local_paid += 1
                bonuses = joint_bonus(state, parameters, acquisition, s, block, seen[s], config, entity_key)
                unlock = fsum(hweights[hid] * v for hid, v in bonuses.items()) / htotal
                gain = fsum(contributions) + unlock
                candidates.append(dict(source=s, end_rank=end, paid_cost=len(block),
                                       scan_cost=end-depths[s], score=gain/len(block), utility_proxy=gain,
                                       dependency_unlock_proxy=unlock))
        if not candidates:
            return result('no_retained_candidate_for_open_needs')
        candidates.sort(key=lambda a: (-a['score'], a['paid_cost'], paid[a['source']], a['source'], a['end_rank']))
        chosen = candidates[0]
        s = chosen['source']
        steps.append(dict(paid_before=dict(paid), scan_before=dict(depths), selected=chosen, candidates=candidates))
        for r in timelines[s][depths[s]:chosen['end_rank']]:
            if r['action'] == 'read':
                paid[s] += 1
                seen[s][entity_key(r['title'])] += 1
        depths[s] = chosen['end_rank']
        assert sum(paid.values()) <= cap
    return result('paid_budget_exhausted')
