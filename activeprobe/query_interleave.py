"""A label-free round-robin baseline for complementary query rankings."""


def interleave_queries(rankings, fallback, depth=30):
    """Take one unseen record per query per round, in supplied query order.

    Only each query's first ``depth`` records participate. Append the rest in
    original-query order, matching the candidate pool of truncated RRF.
    This protects query representation, not semantic evidence sufficiency.
    """
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
        raise ValueError('depth must be a positive integer')
    universe = set(fallback)
    if len(universe) != len(fallback):
        raise ValueError('Duplicate corpus IDs')
    for ranking in rankings:
        if len(ranking) != len(universe) or set(ranking) != universe:
            raise ValueError('Each query must rank the same complete corpus')
    positions = [0] * len(rankings)
    selected, seen, trace = [], set(), []
    while True:
        advanced = False
        for query_index, ranking in enumerate(rankings):
            limit = min(depth, len(ranking))
            while positions[query_index] < limit:
                rank = positions[query_index]
                positions[query_index] += 1
                document = ranking[rank]
                if document in seen:
                    continue
                seen.add(document)
                selected.append(document)
                trace.append({'doc_id': document, 'query_index': query_index,
                              'query_rank': rank + 1})
                advanced = True
                break
        if not advanced:
            break
    return selected + [d for d in fallback if d not in seen], trace
