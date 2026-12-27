"""Exact duplicate annotation invariance around the frozen v1 scoring rule.

This does not solve paraphrase equivalence, atomic granularity, subjective weights,
or missing evidence routes. Keep v1 intact for historical replay.
"""
import copy
import json

from . import conditional_rank as v1


def canonicalize(packet):
    v1.validate(packet)
    result = copy.deepcopy(packet)
    unique, seen, merges = [], {}, []
    for atom in result['atoms']:
        # IDs are bookkeeping. The actual claim, facet, dependencies, quotes,
        # bounds and rationales must match; do not infer semantic equivalence.
        routes = []
        for r in atom['routes']:
            route = {k: v for k, v in r.items() if k != 'id'}
            route['requires'] = sorted(route['requires'])
            route['quotes'] = sorted(route['quotes'], key=lambda q: (q['document_id'], q['text']))
            routes.append(json.dumps(route, sort_keys=True, ensure_ascii=False, allow_nan=False))
        key = (atom['facet'], ' '.join(atom['description'].split()), tuple(sorted(set(routes))))
        if key in seen:
            first = seen[key]
            if atom['importance'] != first['importance']:
                raise ValueError('identical fact annotations have inconsistent importance; review required')
            merges.append({'duplicate_id': atom['id'], 'retained_id': first['id']})
        else:
            seen[key] = atom
            unique.append(atom)
    result['atoms'] = unique
    v1.validate(result)
    return result, merges


def rank_exchanges(packet):
    canonical, merges = canonicalize(packet)
    result = v1.rank_exchanges(canonical)
    result['original_packet_sha256'] = v1.digest(packet)
    result['exact_duplicate_merges'] = merges
    result['algorithm_version'] = 'v2-exact-annotation-dedup'
    return result


def score_exchange(packet, removed, added):
    canonical, _ = canonicalize(packet)
    return v1.score_exchange(canonical, removed, added)


def additive_control(packet):
    canonical, _ = canonicalize(packet)
    return v1.additive_control(canonical)


def materialize(packet, result):
    if result['original_packet_sha256'] != v1.digest(packet):
        raise ValueError('result belongs to a different original packet')
    canonical, _ = canonicalize(packet)
    return v1.materialize(canonical, result)
