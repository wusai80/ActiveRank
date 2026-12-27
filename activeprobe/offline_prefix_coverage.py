"""Gold-only evaluation of fixed source prefixes; no LLM or answer inference.

Labels determine coverage after a label-independent allocation, never retrieval
or a purported online action. Oracle depth is a separate diagnostic bound.
"""


def quota(budget, text_numerator, denominator=4, horizon=36):
    if not (type(budget) is int and 4 <= budget <= 2*horizon):
        raise ValueError('Budget must include initial2+2 and fit both horizons')
    if not (0 < text_numerator < denominator):
        raise ValueError('A fixed fraction in (0,1) is required')
    text = max(2, min(horizon, budget-2, budget*text_numerator//denominator))
    image = budget-text
    if image > horizon: image, text = horizon, budget-horizon
    return dict(text=text, image=image)


def support_depths(orders, gold):
    """Last required rank per source. None means an annotated ID is unavailable."""
    assert set(orders) == set(gold) == {'text', 'image'}
    depths, positions = {}, {}
    for s in orders:
        assert len(orders[s]) == len(set(orders[s]))
        lookup = {did: rank for rank, did in enumerate(orders[s], 1)}
        positions[s] = [dict(doc_id=did, rank=lookup.get(did)) for did in sorted(set(gold[s]))]
        ranks = [r['rank'] for r in positions[s]]
        depths[s] = None if None in ranks else max([2] + ranks)
    return depths, positions


def covered(depths, quotas):
    return all(depths[s] is not None and depths[s] <= quotas[s] for s in depths)


def first_complete(depths, text_numerator, horizon=36):
    """First prefix-budget crossing; every intervening record remains charged."""
    previous = dict(text=2, image=2)
    for budget in range(4, 2*horizon+1):
        current = quota(budget, text_numerator, horizon=horizon)
        assert sum(current.values()) == budget
        assert all(current[s] >= previous[s] for s in current)
        if covered(depths, current):
            crossing = [s for s in current if current[s] > previous[s]] if budget > 4 else []
            return dict(budget=budget, quotas=current, last_added_source=crossing[0] if crossing else None)
        previous = current
    return None


def ideal_minimum(depths, horizon=36):
    if any(v is None or v > horizon for v in depths.values()): return None
    return sum(depths.values())
