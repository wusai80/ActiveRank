"""Ordinary prefix gain-per-cost baseline for frozen existing-need signals.

No language model, labels, fit, reranking, or joint quota-grid enumeration.
The note-generation stage is shared with the LLM selector, not removed.
"""
from math import log


def allocate(payload, budget=8):
    summaries = payload['critical_match_summaries']
    libraries = sorted(summaries)
    notes = {n['id']: n['weight'] for n in payload['existing_notes']}
    quotas = {lib: 2 for lib in libraries}
    if budget < sum(quotas.values()):
        raise ValueError('Budget cannot retain shared heads')

    def state(depths):
        by_source = {}; anchors = set()
        for lib in libraries:
            values = {n: 0. for n in notes}
            for block in summaries[lib]:
                if block['ranks'][1] <= depths[lib]:
                    for n, gain in block['note_increment_vector'].items():
                        values[n] += gain
                    # Seeing a person in text and seeing their image are distinct.
                    anchors.update((lib, x) for x in block['new_grounded_anchors'])
            by_source[lib] = values
        # Conservative proxy: don't add two sources' lexical match to one need.
        utility = sum(w*max(by_source[lib][n] for lib in libraries) for n,w in notes.items())
        return utility, anchors

    trace = []
    while sum(quotas.values()) < budget:
        old, old_anchors = state(quotas); proposals = []
        for lib in libraries:
            curve = payload['statistical_reference'][lib]['probability_complete_by_depth_0_to_8']
            for block in summaries[lib]:
                target = block['ranks'][1]; cost = target-quotas[lib]
                if cost <= 0 or cost > budget-sum(quotas.values()):
                    continue
                proposal = dict(quotas); proposal[lib] = target
                new, anchors = state(proposal)
                gain = max(0., new-old); anchor_gain = len(anchors-old_anchors)
                prior_gain = log(max(curve[target], 1e-12))-log(max(curve[quotas[lib]], 1e-12))
                proposals.append({'source': lib, 'target': target, 'cost': cost,
                    'need_gain': gain, 'new_anchors': anchor_gain, 'prior_log_gain': prior_gain,
                    'key': (round(gain/cost, 12), anchor_gain/cost, round(prior_gain/cost, 12), -cost)})
        if not proposals:
            break
        # Stable lexical source tie-break; no outcome-dependent exceptions.
        chosen = max(proposals, key=lambda p: p['key'])
        if chosen['need_gain'] == 0 and chosen['new_anchors'] == 0 and chosen['prior_log_gain'] <= 0:
            break
        quotas[chosen['source']] = chosen['target']
        trace.append({'chosen': chosen, 'candidates': proposals, 'quotas_after': dict(quotas)})
    assert sum(max(2,k) for k in quotas.values()) <= budget
    return {'quotas': quotas, 'trace': trace,
            'utility_proxy': 'Sum over equal-weight old needs of max source cumulative tail lexical gain. Not semantic completion.'}
