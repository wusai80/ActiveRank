"""Unfitted source-demand ablation, not a calibrated sufficiency estimator.

Reuses frozen LLM need/affinity judgments and ordinary native-title cues. No
labels, new calls, semantic feedback, reranking, or per-question tuning.
"""
from collections import Counter
from math import fsum, isfinite

from activeprobe.dependency_routing import priority_weights
from activeprobe.need_conditioned_online import entity_key


def importance(state, parameters, priorities, config):
    sources = sorted(state['observed_prefix_depths'])
    needs = {r['id']: r for r in state['requirements']}
    hw = priority_weights(state, parameters, priorities, config)
    totals = dict.fromkeys(sources, 0.0)
    trace = []
    for h in state['hypotheses']:
        unique = {}
        for cell in h['conditions']:
            r = needs[cell['requirement_id']]
            if r['kind'] != 'explicit_constraint' or cell['status'] not in ('open', 'conflicted'):
                continue
            affinity = parameters['hypotheses'][h['id']][r['id']]['source_affinity']
            values = {s: config['affinity_values'][affinity[s]] for s in sources}
            z = fsum(values.values())
            if not z:
                continue
            # Exact duplicates must not purchase additional source importance.
            # Distinct paraphrases still require semantic validation.
            key = (r['question_span'].strip().casefold(), r['relation'].strip().casefold(),
                   tuple(values.items()))
            unique[key] = {s: values[s]/z for s in sources}
        if unique:
            share = {s: fsum(v[s] for v in unique.values())/len(unique) for s in sources}
            for s in sources:
                totals[s] += hw[h['id']]*share[s]
            trace.append(dict(hypothesis_id=h['id'], distinct_open_needs=len(unique),
                              hypothesis_weight=hw[h['id']], source_share=share))
    z = fsum(totals.values())
    weights = {s: len(sources)*totals[s]/z if z else 1.0 for s in sources}
    assert all(isfinite(v) and v >= 0 for v in weights.values())
    return dict(weights=weights, trace=trace, neutral_fallback=not bool(z),
                interpretation='Missing-need responsibility share, not direct LLM importance ratings or tail-success probabilities.')


def allocate(state, timelines, config, weights, ordinary):
    """Common greedy diagnostic head; all arms spend the same available cap.

    Next retained row receives ordinary cue score times source weight, divided
    by the frozen exposure penalty. This isolates a multiplicative source
    signal; it is not the old v4 planner or a new validated optimization rule.
    """
    sources = sorted(timelines)
    scan = dict(state.get('observed_scan_depths', state['observed_prefix_depths']))
    paid = dict(state.get('observed_paid_counts', state['observed_prefix_depths']))
    initial = dict(paid)
    cap = state['total_candidate_budget']
    assert set(scan) == set(paid) == set(weights) == set(sources)
    assert sum(paid.values()) <= cap
    seen = {}
    for s in sources:
        assert [r['rank'] for r in timelines[s]] == list(range(1,len(timelines[s])+1))
        assert sum(r['action']=='read' for r in timelines[s][:scan[s]]) == paid[s]
        seen[s] = Counter(entity_key(r['title']) for r in timelines[s][:scan[s]] if r['action']=='read')
    steps = []
    while sum(paid.values()) < cap:
        candidates = []
        for s in sources:
            row = next((r for r in timelines[s][scan[s]:] if r['action']=='read'), None)
            if row is None:
                continue
            proxy = 1.0
            if ordinary:
                novelty = config['repeat_title_discount'] if seen[s][entity_key(row['title'])] else 1.0
                scope = row.get('scope_match',False) or row.get('question_match',False)
                proxy = novelty*(config['exploration_weight'] + config['scope_weight']*scope
                    + config['cross_source_weight']*row.get('cross_source_match',False)
                    + config['rank_weight']*(config['rank_offset']+1)/(config['rank_offset']+row['rank']))
            score = weights[s]*proxy/(1+paid[s]-initial[s])**config['exposure_exponent']
            candidates.append(dict(source=s, rank=row['rank'], score=score))
        if not candidates:
            break
        candidates.sort(key=lambda c:(-c['score'],paid[c['source']],c['source']))
        chosen = candidates[0]
        s = chosen['source']
        scan[s] = chosen['rank']
        paid[s] += 1
        seen[s][entity_key(timelines[s][scan[s]-1]['title'])] += 1
        steps.append(chosen)
    assert all(paid[s]>=initial[s] for s in sources) and sum(paid.values())<=cap
    return dict(paid_counts=paid,scan_depths=scan,steps=steps,
        selected_evidence_ids={s:[r['id'] for r in timelines[s][:scan[s]]
                                 if r['action'] in ('read','exact_alias')] for s in sources})
