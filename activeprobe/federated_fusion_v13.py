"""Deterministic federated merging and explicit unresolved label handling."""
from collections import defaultdict
import hashlib,math
SEED='activerank-v13-feb4rag-20261113'

def identity(source,docid):
    if not source or not docid or '::' in source:raise ValueError('invalid identity')
    return source+'::'+docid

def source_key(qid,source):return hashlib.sha256((SEED+':'+str(qid)+':'+source).encode()).hexdigest()

def merge(qid,candidates,method):
    ids=[c['id'] for c in candidates]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate source/document identity')
    groups=defaultdict(list)
    for c in candidates:
        if not math.isfinite(c['score']) or c['rank']<1:raise ValueError('invalid rank or score')
        groups[c['source']].append(c)
    scores={}
    for rows in groups.values():
        values=[c['score'] for c in rows];lo=min(values);hi=max(values);mu=math.fsum(values)/len(values)
        sd=math.sqrt(math.fsum((x-mu)**2 for x in values)/len(values))
        for c in rows:
            if method=='round_robin':v=-c['rank']
            elif method=='rank_reciprocal':v=1/(60+c['rank'])
            elif method=='score_minmax':v=(c['score']-lo)/(hi-lo) if hi>lo else 0
            elif method=='score_zscore':v=(c['score']-mu)/sd if sd>0 else 0
            else:raise ValueError('unknown method')
            scores[c['id']]=v
    ordered=sorted(candidates,key=lambda c:(-scores[c['id']],c['rank'],source_key(qid,c['source']),c['docid']))
    return [c['id'] for c in ordered]

def resolve_labels(candidates,qrels,texts):
    """Do not turn absent/conflicting judgments or ambiguous cross-source IDs into zero."""
    by_raw=defaultdict(list)
    for c in candidates:by_raw[c['docid']].append(c['id'])
    resolved={};issues=[]
    for raw,ids in by_raw.items():
        grades=set(qrels.get(raw,[]));reason=None
        if not grades:reason='unjudged'
        elif len(grades)!=1:reason='conflicting_qrels'
        elif len(ids)>1:
            vals=[texts.get(i) for i in ids]
            if any(v is None for v in vals) or len(set(vals))!=1:reason='ambiguous_cross_source_docid'
        if reason:issues.append({'docid':raw,'candidate_ids':ids,'reason':reason})
        else:
            grade=next(iter(grades))
            if grade not in (0,1,2,3):raise ValueError('invalid relevance')
            resolved.update({i:grade for i in ids})
    return resolved,issues

def metrics(order,labels,k):
    if len(order)!=len(set(order)):raise ValueError('duplicate ranking entry')
    if set(order)!=set(labels):raise ValueError('complete unique labels required')
    def dcg(grades):return math.fsum((2**g-1)/math.log2(i+2) for i,g in enumerate(grades[:k]))
    ideal=dcg(sorted(labels.values(),reverse=True));chosen=[labels[i] for i in order[:k]]
    positive=sum(g>0 for g in labels.values())
    return {'ndcg':dcg(chosen)/ideal if ideal else 0.0,'mean_relevance':math.fsum(chosen)/k,
            'recall_positive':sum(g>0 for g in chosen)/positive if positive else 0.0,
            'no_positive_in_pool':positive==0}

def macro_bounds(values,planned,maximum=1):
    if len(values)>planned:raise ValueError('too many scores')
    missing=planned-len(values);total=math.fsum(values)
    return {'lower':total/planned,'upper':(total+missing*maximum)/planned,
            'known_cases':len(values),'planned_cases':planned,'known_mean':total/len(values) if values else None,
            'bounds_are_confidence_intervals':False}
