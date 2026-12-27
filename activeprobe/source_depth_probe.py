"""Small, fixed ridge baseline for capped source depths; development probe.

No test labels, document identities, question-type annotations, or free-text
LLM notes are features. Shared frozen filters are still LLM-conditioned.
"""
from math import log1p
import numpy as np

from activeprobe.need_conditioned_online import entity_key
from activeprobe.source_importance_probe import importance

SOURCES = ('text', 'image')


def metadata_groups(questions):
    parents = {q['qid']: q['qid'] for q in questions}
    owner = {}

    def find(q):
        while parents[q] != q:
            parents[q] = parents[parents[q]]
            q = parents[q]
        return q

    resources = {}
    for q in sorted(questions, key=lambda q:q['qid']):
        m=q['metadata']
        keys={f"{s}:{x}" for s in SOURCES for x in m.get(s+'_doc_ids',[])}
        if m.get('table_id'):keys.add('table:'+m['table_id'])
        resources[q['qid']]=sorted(keys)
        for key in sorted(keys):
            if key in owner:
                a,b=find(q['qid']),find(owner[key]);parents[max(a,b)]=min(a,b)
            owner[key]=q['qid']
    return {q:find(q) for q in parents},resources


def features(state,parameters,priorities,timelines,config):
    ordinary={};semantic={}
    signal=importance(state,parameters,priorities,config)
    needs={r['id']:r for r in state['requirements']}
    for s in SOURCES:
        rows=timelines[s]
        kept=[r for r in rows if r['action']=='read']
        n=max(1,len(kept));tail=[r for r in kept if r['rank']>2]
        # H36 title-level cues are already authorized cheap metadata. Their
        # fractions are proxies; titles do not establish semantic support.
        ordinary[s+'_retained_fraction']=len(kept)/36
        ordinary[s+'_title_diversity']=len({entity_key(r['title']) for r in kept})/n
        for cue in ('scope_match','question_match','cross_source_match'):
            ordinary[s+'_'+cue]=sum(bool(r.get(cue)) for r in tail)/max(1,len(tail))
        first=next((i+1 for i,r in enumerate(kept) if r.get('scope_match') or r.get('question_match')),37)
        ordinary[s+'_first_scope_position']=first/37
        semantic[s+'_open_share']=signal['weights'][s]/len(SOURCES)
        proportions=[]
        for h in state['hypotheses']:
            cells=[]
            for cell in h['conditions']:
                rid=cell['requirement_id']
                if needs[rid]['kind']!='explicit_constraint':continue
                p=parameters['hypotheses'][h['id']][rid]['source_affinity']
                if p[s]=='none':continue
                cells.append((cell,p))
            if cells:
                proportions.append([
                    sum(c['status'] in ('open','conflicted') for c,p in cells)/len(cells),
                    sum(c['status']=='conflicted' for c,p in cells)/len(cells),
                    sum(c['status'] in ('open','conflicted') and sum(v!='none' for v in p.values())==1
                        for c,p in cells)/len(cells)])
        for i,name in enumerate(('unresolved_fraction','conflicted_fraction','sole_provider_fraction')):
            semantic[s+'_'+name]=sum(x[i] for x in proportions)/len(proportions) if proportions else 0.0
    semantic['log_hypotheses']=log1p(len(state['hypotheses']))
    return ordinary,semantic


def capped_log_depth(depth):
    """31 is a beyond-B30 category, NOT the true depth of unreachable evidence."""
    return log1p(31 if depth is None else min(31,max(2,depth)))


def fit_ridge(x,y,alpha=1.0):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    assert x.ndim==2 and y.ndim==2 and len(x)==len(y)>0
    mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-12]=1
    z=(x-mean)/scale;intercept=y.mean(axis=0)
    coef=np.linalg.solve(z.T@z+alpha*np.eye(x.shape[1]),z.T@(y-intercept))
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=intercept.tolist(),alpha=alpha)


def predict(model,x):
    x=np.asarray(x,dtype=float)
    values=(x-np.asarray(model['mean']))/np.asarray(model['scale'])@np.asarray(model['coef'])+np.asarray(model['intercept'])
    return np.clip(np.expm1(np.clip(values,log1p(2),log1p(31))),2,31)


def quotas(depths,capacities,budget=30):
    """Proportional unmet-depth head, no query-time quota enumeration.

    Each unit follows the marginal of sum_s w_s log(1+n_s), with
    w_s=max(0,predicted_depth_s-2). This is not a joint coverage optimizer.
    """
    paid={s:2 for s in SOURCES}
    assert all(capacities[s]>=2 for s in SOURCES)
    weights={s:max(0,float(depths[s])-2) for s in SOURCES}
    if not any(weights.values()):weights=dict.fromkeys(SOURCES,1.0)
    while sum(paid.values())<budget:
        available=[s for s in SOURCES if paid[s]<capacities[s]]
        if not available:break
        chosen=min(available,key=lambda s:(-weights[s]/(1+paid[s]-2),paid[s],s))
        paid[chosen]+=1
    return paid
