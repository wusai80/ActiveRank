"""Frozen cheap-cue skipping within H36, preserving per-source paid quotas.

Only native-title routing cues, rank and title repetition enter selection.
Previously paid first2 records are irrevocable. Discard policy is unchanged.
No labels, semantic feedback, future body/image inspection, or model calls.
"""
from collections import Counter
from activeprobe.need_conditioned_online import entity_key


def select(timelines, quotas, config, initial=2):
    result={}
    for source,rows in timelines.items():
        assert len(rows)<=config['metadata_horizon']
        assert all(r['action']=='read' for r in rows[:initial])
        target=quotas[source]
        assert initial<=target<=sum(r['action']=='read' for r in rows)
        chosen=list(rows[:initial]);ids={r['id'] for r in chosen}
        seen=Counter(entity_key(r['title']) for r in chosen)
        trace=[]
        while len(chosen)<target:
            candidates=[]
            for row in rows:
                if row['id'] in ids or row['action']!='read':continue
                key=entity_key(row['title'])
                novelty=config['repeat_title_discount'] if key and seen[key] else 1.
                score=novelty*(config['exploration_weight']
                    +config['scope_weight']*bool(row.get('scope_match') or row.get('question_match'))
                    +config['cross_source_weight']*bool(row.get('cross_source_match'))
                    +config['rank_weight']*(config['rank_offset']+1)/(config['rank_offset']+row['rank']))
                candidates.append((row,score))
            candidates.sort(key=lambda x:(-x[1],x[0]['rank'],x[0]['id']))
            row,score=candidates[0]
            chosen.append(row);ids.add(row['id']);seen[entity_key(row['title'])]+=1
            trace.append(dict(id=row['id'],rank=row['rank'],score=score))
        # Exact aliases count only if their retained representative is read.
        # Native duplicate identity is an existing frozen offline signal.
        aliases=[r for r in rows if r['action']=='exact_alias' and r['representative'] in ids]
        result[source]=dict(paid=len(chosen),read_ids=[r['id'] for r in chosen],
            read_ranks=sorted(r['rank'] for r in chosen),max_read_rank=max(r['rank'] for r in chosen),
            exact_alias_ids=[r['id'] for r in aliases],selected_doc_ids=[r['doc_id'] for r in chosen+aliases],trace=trace)
    return result


def oracle_minimum(timelines,gold,initial=2):
    """Evaluation-only bound, never called by select or any inference path."""
    costs={};obstacles=[]
    for s,rows in timelines.items():
        docs={r['doc_id']:r for r in rows};byid={r['id']:r for r in rows}
        required={r['id'] for r in rows[:initial]};blocked=False
        for did in gold[s]:
            row=docs.get(did)
            if row is None or row['action'] in ('near_discard','low_match_discard'):
                obstacles.append(dict(source=s,doc_id=did,reason='outside_horizon' if row is None else row['action']))
                blocked=True;continue
            rid=row['representative'] if row['action']=='exact_alias' else row['id']
            assert byid[rid]['action']=='read'
            required.add(rid)
        costs[s]=None if blocked else len(required)
    return dict(minimum_paid=costs,obstacles=obstacles)
