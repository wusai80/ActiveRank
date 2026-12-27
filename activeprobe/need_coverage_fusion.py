"""Set-level fusion of frozen need-query rankings; no labels or model calls.

Affinities are rank proxies, NOT semantic coverage or recovery probabilities.
Each prefix can be passed to a separate source-budget allocator. This module
neither allocates across sources nor decides whether it is safe to stop.
"""
from collections import defaultdict
from math import fsum, isfinite


def fuse_need_coverage(queries, fallback, need_ids, depth=30, constant=60):
    """Return a full source ordering and auditable diminishing-gain trace.

    Queries contain query, need_ids, and a complete ranking. For each need,
    average normalized reciprocal-rank affinity over its distinct queries.
    Greedily maximize sum_r max_{d in selected} affinity[r,d]. Equal need
    weights; RRF on distinct queries breaks ties and fills zero-gain tails.
    Outside the top-depth union, preserve the original fallback order.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError('depth must be a positive integer')
    if isinstance(constant, bool) or not isfinite(constant) or constant < 0:
        raise ValueError('constant must be finite and nonnegative')
    needs = sorted(need_ids)
    if len(needs) != len(set(needs)) or any(not isinstance(n, str) or not n for n in needs):
        raise ValueError('need IDs must be distinct nonempty strings')
    universe = set(fallback)
    if len(universe) != len(fallback):
        raise ValueError('Duplicate corpus IDs')
    distinct, seen = [], set()
    for query in queries:
        ranking = query['ranking']
        if len(ranking) != len(universe) or set(ranking) != universe:
            raise ValueError('Each query must rank the same complete corpus')
        ids = query['need_ids']
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(needs):
            raise ValueError('Query must refer to distinct known needs')
        signature = (query['query'], tuple(sorted(ids)), tuple(ranking))
        if signature not in seen:
            distinct.append(query)
            seen.add(signature)
    votes, contributions = defaultdict(list), defaultdict(lambda: defaultdict(list))
    counts = {n: sum(n in q['need_ids'] for q in distinct) for n in needs}
    for qi, query in enumerate(distinct):
        for rank, doc in enumerate(query['ranking'][:depth], 1):
            votes[doc].append(1 / (constant + rank))
            for need in query['need_ids']:
                contributions[doc][need].append({'query_index': qi, 'rank': rank,
                                                'affinity': (constant + 1) / (constant + rank)})
    rrf = {doc: fsum(v) for doc, v in votes.items()}
    vectors = {doc: {n: fsum(v['affinity'] for v in contributions[doc].get(n, [])) / counts[n]
                     if counts[n] else 0.0 for n in needs} for doc in votes}
    baseline = sorted(votes, key=lambda d: (-rrf[d], d))
    remaining = set(baseline)
    covered = {n: 0.0 for n in needs}
    selected, trace = [], []
    while remaining:
        gains = {d: fsum(max(0.0, vectors[d][n] - covered[n]) for n in needs)
                 for d in remaining}
        doc = min(remaining, key=lambda d: (-gains[d], -rrf[d], d))
        before = dict(covered)
        covered = {n: max(covered[n], vectors[doc][n]) for n in needs}
        selected.append(doc)
        remaining.remove(doc)
        trace.append({'position': len(selected), 'doc_id': doc,
                      'marginal_gain': gains[doc],
                      'need_gains': {n: covered[n] - before[n] for n in needs},
                      'prefix_affinity': dict(covered), 'prefix_objective': fsum(covered.values()),
                      'selection': 'positive_proxy_gain' if gains[doc] > 0 else 'rrf_zero_gain_tail'})
    return selected + [d for d in fallback if d not in votes], {
        'distinct_query_count': len(distinct), 'queries': distinct,
        'need_query_counts': counts, 'unqueried_needs': [n for n in needs if not counts[n]],
        'candidate_pool_size': len(votes), 'affinities': vectors,
        'provenance': {d: dict(v) for d, v in contributions.items()},
        'trace': trace, 'tail_is_semantic_stop_signal': False}
