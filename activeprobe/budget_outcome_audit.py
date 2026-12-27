"""Post-inference annotation diagnostics; never online allocation features."""


def diagnose(support_ids, rankings, quotas, scores, initial=None, cap=8):
    initial = initial or {source: 2 for source in rankings}
    support = set(support_ids)
    missing = set(support); minimum = {}
    for source, queue in rankings.items():
        positions = {doc: rank+1 for rank, doc in enumerate(queue)}
        own = support & positions.keys(); missing -= own
        minimum[source] = max([initial[source]]+[positions[d] for d in own])
    feasible = not missing and sum(minimum.values()) <= cap
    covered = None
    if quotas is not None:
        if set(quotas) != set(rankings) or any(type(k) is not int or not initial[s] <= k <= len(rankings[s])
                                             for s, k in quotas.items()) or sum(quotas.values()) > cap:
            raise ValueError('Invalid evaluated prefix quotas')
        selected = {doc for source, queue in rankings.items() for doc in queue[:quotas[source]]}
        covered = support <= selected
    if scores is None:
        category = 'pipeline_incomplete'
    elif scores['list_em'] == 1:
        category = 'exact_correct'
    elif covered:
        category = 'covered_but_reader_or_evidence_contract_issue'
    elif feasible:
        category = 'missed_annotated_support_within_feasible_budget'
    else:
        category = 'annotated_support_unreachable_under_prefix_cap'
    return {'selected_prefix_support_covered': covered,
            'annotated_support_feasible': feasible,
            'minimum_annotated_prefix_depths': minimum,
            'unranked_annotated_support_ids': sorted(missing),
            'diagnostic_category': category}
