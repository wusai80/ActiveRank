"""Training-free single feedback selector. No labels or model transport here."""
from collections import Counter
from copy import deepcopy

from activeprobe.metadata_jump_probe import select
from activeprobe.need_conditioned_online import entity_key

SOURCES = ('text', 'image')


def checkpoint(timelines, quotas, config, count=8):
    """Follow the static within-source sequence; proportional source scheduling."""
    baseline = select(timelines, quotas, config)
    chosen = {s: baseline[s]['read_ids'][:2] for s in SOURCES}
    while sum(map(len, chosen.values())) < count:
        available = [s for s in SOURCES if len(chosen[s]) < quotas[s]]
        s = min(available, key=lambda s: (-(quotas[s]-2)/(len(chosen[s])-1), s))
        chosen[s].append(baseline[s]['read_ids'][len(chosen[s])])
    return chosen


def pack(timelines, selected):
    result = {}
    for s in SOURCES:
        ids = selected[s]
        assert len(ids) == len(set(ids))
        rows = {r['id']: r for r in timelines[s]}
        assert all(rows[i]['action'] == 'read' for i in ids)
        aliases = [r for r in rows.values() if r['action'] == 'exact_alias'
                   and r['representative'] in ids]
        result[s] = dict(read_ids=list(ids), read_ranks=[rows[i]['rank'] for i in ids],
                         paid=len(ids), exact_alias_ids=[r['id'] for r in aliases],
                         selected_doc_ids=[rows[i]['doc_id'] for i in ids] + [r['doc_id'] for r in aliases])
    return dict(paid_counts={s: result[s]['paid'] for s in SOURCES},
                selected_doc_ids={s: result[s]['selected_doc_ids'] for s in SOURCES}, details=result)


def validate(response, payload):
    """Structural validation only; citation entailment requires semantic review."""
    assert set(response) == {'evidence_summary', 'requirements', 'candidate_decisions',
                             'additional_quota', 'stop', 'allocation_reason'}
    paid = {d['id'] for d in payload['documents'] + payload['images']}
    candidates = {r['id']: r for rows in payload['remaining_metadata'].values() for r in rows}
    reqs = response['requirements']
    assert isinstance(reqs, list) and reqs
    byid = {r['id']: r for r in reqs}
    assert len(byid) == len(reqs)
    for r in reqs:
        assert set(r) == {'id', 'question_span', 'kind', 'relation', 'status', 'evidence_ids', 'sources'}
        assert isinstance(r['id'], str) and r['id']
        assert r['question_span'] and r['question_span'] in payload['question']
        assert r['kind'] in ('explicit_constraint', 'given_scope')
        assert r['status'] in ('open', 'supported', 'conflicted', 'given')
        assert isinstance(r['relation'], str) and r['relation']
        assert isinstance(r['evidence_ids'], list) and set(r['evidence_ids']) <= paid
        assert isinstance(r['sources'], list) and set(r['sources']) <= {'text', 'image', 'table'}
        if r['status'] in ('supported', 'conflicted'): assert r['evidence_ids']
        if r['status'] == 'given': assert r['kind'] == 'given_scope'
    assert isinstance(response['evidence_summary'], list)
    for fact in response['evidence_summary']:
        assert set(fact) == {'claim', 'evidence_ids'}
        assert isinstance(fact['claim'], str) and fact['claim']
        assert isinstance(fact['evidence_ids'], list) and fact['evidence_ids']
        assert set(fact['evidence_ids']) <= paid
    assert isinstance(response['candidate_decisions'], list)
    seen = set()
    for decision in response['candidate_decisions']:
        assert set(decision) == {'id', 'decision', 'requirement_ids', 'evidence_ids', 'reason'}
        assert decision['id'] in candidates and decision['id'] not in seen
        seen.add(decision['id'])
        assert decision['decision'] in ('prioritize', 'defer')
        assert isinstance(decision['requirement_ids'], list) and decision['requirement_ids']
        assert set(decision['requirement_ids']) <= set(byid)
        assert isinstance(decision['evidence_ids'], list) and set(decision['evidence_ids']) <= paid
        assert isinstance(decision['reason'], str) and decision['reason']
        if decision['decision'] == 'prioritize':
            assert any(byid[i]['status'] in ('open', 'conflicted') for i in decision['requirement_ids'])
    assert type(response['stop']) is bool
    quota = response['additional_quota']
    assert set(quota) == set(SOURCES)
    assert all(type(v) is int and 0 <= v <= len(payload['remaining_metadata'][s]) for s, v in quota.items())
    if response['stop']:
        assert sum(quota.values()) == 0
        assert all(r['status'] in ('supported', 'given') for r in reqs)
    else:
        assert sum(quota.values()) == min(payload['remaining_budget'], len(candidates))
    assert isinstance(response['allocation_reason'], str) and response['allocation_reason']
    return deepcopy(response)


def continue_selection(timelines, selected, additional, decisions, config):
    """Ordinal feedback changes priorities; retain frozen cheap-cue tie-breaks.

    Defer is a low-priority bucket, not proof a title's unseen body is redundant.
    No candidate is hard-excluded by an uncertain metadata judgment.
    """
    chosen = deepcopy(selected)
    priority = {d['id']: (1 if d['decision'] == 'prioritize' else -1) for d in decisions}
    for s in SOURCES:
        rows = {r['id']: r for r in timelines[s]}
        seen = Counter(entity_key(rows[i]['title']) for i in chosen[s])
        for _ in range(additional[s]):
            available = [r for r in rows.values() if r['action'] == 'read' and r['id'] not in chosen[s]]
            def key(r):
                title = entity_key(r['title'])
                novelty = config['repeat_title_discount'] if title and seen[title] else 1.
                value = novelty * (config['exploration_weight']
                    + config['scope_weight'] * bool(r.get('scope_match') or r.get('question_match'))
                    + config['cross_source_weight'] * bool(r.get('cross_source_match'))
                    + config['rank_weight'] * (config['rank_offset']+1)/(config['rank_offset']+r['rank']))
                return (-priority.get(r['id'], 0), -value, r['rank'], r['id'])
            row = min(available, key=key)
            chosen[s].append(row['id']); seen[entity_key(row['title'])] += 1
    return pack(timelines, chosen)
