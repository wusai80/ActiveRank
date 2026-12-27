"""Experimental soft visual redundancy inside fixed source quotas.

All eligible candidates remain selectable. Only exact image aliases are excluded
upstream. Similarity compares against actually selected images, not queue heads.
This module does not change the frozen production selector or its configuration.
"""
from collections import Counter
from copy import deepcopy
from activeprobe.aggregate_once import pack
from activeprobe.need_conditioned_online import entity_key


def select_soft(timelines, selected, additional, decisions, config, similarities,
                mode='same_entity', similarity_floor=0.85):
    if mode not in ('none','visual','same_entity'):
        raise ValueError(mode)
    chosen=deepcopy(selected)
    priority={d['id']:1 if d['decision']=='prioritize' else -1 for d in decisions}
    traces={s:[] for s in timelines}
    for s,rs in timelines.items():
        rows={r['id']:r for r in rs}
        assert all(rows[i]['action']=='read' for i in chosen[s])
        seen=Counter(entity_key(rows[i]['title']) for i in chosen[s])
        for _ in range(additional[s]):
            candidates=[]
            for r in rs:
                if r['action']!='read' or r['id'] in chosen[s]:continue
                title=entity_key(r['title'])
                novelty=config['repeat_title_discount'] if title and seen[title] else 1.
                base=novelty*(config['exploration_weight']
                    +config['scope_weight']*bool(r.get('scope_match') or r.get('question_match'))
                    +config['cross_source_weight']*bool(r.get('cross_source_match'))
                    +config['rank_weight']*(config['rank_offset']+1)/(config['rank_offset']+r['rank']))
                refs=[]
                if s=='image' and mode!='none':
                    refs=[i for i in chosen[s] if mode=='visual' or (title and title==entity_key(rows[i]['title']))]
                max_sim=max((similarities[r['id']][i] for i in refs),default=0.)
                redundancy=min(1.,max(0.,(max_sim-similarity_floor)/(1.-similarity_floor)))
                multiplier=1.-(1.-config['repeat_title_discount'])*redundancy
                score=base*multiplier
                candidates.append(((-priority.get(r['id'],0),-score,r['rank'],r['id']),r,
                    dict(id=r['id'],base_score=base,score=score,multiplier=multiplier,
                         maximum_comparable_similarity=max_sim,comparison_ids=refs)))
            _,row,trace=min(candidates,key=lambda x:x[0])
            chosen[s].append(row['id']);seen[entity_key(row['title'])]+=1
            traces[s].append(trace)
    return pack(timelines,chosen),traces
