"""Grounded need-query contract and ordinary within-source RRF."""
import unicodedata


def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def validate_queries(response, payload):
    def check(condition, message):
        if not condition: raise ValueError(message)
    check(response.get('answers') == response.get('evidence_ids') == [] and response.get('insufficient_evidence') is True, 'Query writer must not answer')
    needs = {r['id']: r for r in payload['frozen_requirements']}
    visible = {'Q': payload['question']}
    for d in payload['documents'] + payload['images']:
        visible[d['id']] = d['title'] + '\n' + d.get('content', '')
    queries = response.get('queries'); reasons = response.get('fallback_reasons')
    check(isinstance(queries, dict) and set(queries) == {'text', 'image'}, 'Missing query sources')
    check(isinstance(reasons, dict) and set(reasons) == set(queries), 'Missing fallback reasons')
    for source, rows in queries.items():
        check(isinstance(rows, list) and len(rows) <= 3, 'At most3 queries/source')
        check(isinstance(reasons[source], str) and (rows or reasons[source].strip()), 'Explain original-query fallback')
        seen = set()
        for row in rows:
            check(isinstance(row, dict), 'Invalid query')
            query = row.get('query')
            check(isinstance(query, str) and 0 < len(query.split()) <= 32, 'Use a short retrieval query')
            check(normalize(query) not in seen, 'Duplicate query'); seen.add(normalize(query))
            refs = row.get('need_ids')
            check(isinstance(refs, list) and refs and all(isinstance(x, str) for x in refs), 'Query must reference existing needs')
            check(len(refs) == len(set(refs)) and set(refs) <= set(needs), 'Unknown/duplicate need')
            check(all(source in needs[x]['sources'] for x in refs), 'Query source contradicts frozen needs')
            entities = row.get('entities')
            check(isinstance(entities, list), 'Entities must be an array')
            for entity in entities:
                check(isinstance(entity, dict), 'Invalid grounded entity')
                value = entity.get('value'); record = entity.get('evidence_id')
                check(isinstance(value, str) and value.strip() and isinstance(record, str) and record in visible, 'Invalid entity anchor')
                check(normalize(value) in normalize(visible[record]), 'Entity absent from cited original material')
                check(normalize(value) in normalize(query), 'Grounded entity absent from query')
    return {'text_queries': len(queries['text']), 'image_queries': len(queries['image']),
            'listed_entity_strings_verified': True, 'complete_entity_declaration_verified': False,
            'semantic_relation_truth_verified': False}


def fuse_rankings(rankings, fallback, depth=30, constant=60):
    """Equal-weight RRF of need queries; original order only breaks/fills tails.

    Empty need-query list means the exact original-query fallback. The original
    question is not an extra RRF vote when needs exist. No annotations involved.
    """
    if len(fallback) != len(set(fallback)): raise ValueError('Duplicate corpus IDs')
    universe = set(fallback); scores = {}
    for ranking in rankings:
        if len(ranking) != len(universe) or set(ranking) != universe:
            raise ValueError('Each query must rank the same complete source corpus')
        for rank, did in enumerate(ranking[:depth], 1):
            scores[did] = scores.get(did, 0.0) + 1.0 / (constant + rank)
    if not rankings: return list(fallback), scores
    head = sorted(scores, key=lambda d: (-scores[d], d))
    return head + [d for d in fallback if d not in scores], scores
