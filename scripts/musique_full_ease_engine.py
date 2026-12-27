"""Three-text-source adapter of the final EASE full streaming pipeline.

Reuses original allocation, cheap selection, screening and stream kernels. Only
source enumeration and absent-table/image interfaces are adapted here.
"""
from collections import defaultdict
from copy import deepcopy
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.conditioned_prefix_budget import validate as validate_state
from activeprobe.dependency_routing import restore_priorities
from activeprobe.need_conditioned_online import plan
from activeprobe.metadata_jump_probe import select as initial_select
from activeprobe.text_read_filter import TextScreen
from activeprobe.streaming_skip_probe import stream_source, text_feature
from activeprobe.mmqa_parameter_contract_v2 import binding_catalog
from ease_nsource_contracts import validate_conditional_response, validate_aggregate

SOURCES=('S0','S1','S2')


def records(question,queues,corpus):
    seen=defaultdict(list);qkey=' '+title_key(question)+' '
    for s in SOURCES:
        for rank,did in enumerate(queues[s][:2],1):
            seen[title_key(corpus[did]['title'])].append(dict(source=s,rank=rank))
    out={}
    for s in SOURCES:
        out[s]=[]
        for rank,did in enumerate(queues[s],1):
            d=corpus[did];key=title_key(d['title']);ok=len(d['title'])<=160
            refs=seen.get(key,[]) if ok else []
            mentioned=bool(ok and len(key)>=3 and ' '+key+' ' in qkey)
            out[s].append(dict(id=f'{s}R{rank:03}',source=s,rank=rank,doc_id=did,
                title=d['title'],content=d['text'],scope_match=False,question_match=mentioned,
                cross_source_match=any(r['source']!=s for r in refs),
                same_title_as_observed=refs))
    return out


def payload(question,rows,paid):
    byid={r['id']:r for rs in rows.values() for r in rs}
    return dict(question=question,sources=list(SOURCES),images=[],documents=[
        dict(id=e,library=s,source=s,rank=byid[e]['rank'],title=byid[e]['title'],content=byid[e]['content'])
        for s,ids in paid.items() for e in ids])


def preview(rows,requirements,horizon=12):
    public={};features={}
    for s in SOURCES:
        public[s]=[];features[s]=[]
        for r in rows[s][2:horizon]:
            x=dict(rank=r['rank'],title=r['title'],table_match_count=0,
                title_mentioned_in_question=r['question_match'],same_title_as_observed=r['same_title_as_observed'])
            public[s].append(dict(id='M'+r['id'],**x))
            features[s].append(dict(**x,need_affinities={n['id']:61/(60+r['rank']) if r['rank']<=30 else 0
                for n in requirements if s in n['sources']}))
    return dict(sources=public),features


def validate_needs(obj,data):
    assert set(obj)=={'answers','evidence_ids','insufficient_evidence','requirements','hypotheses','source_decisions','quotas','allocation_reason'}
    return validate_conditional_response(obj,data,budget=8)


def parameters(data,response,features,legacy_cfg):
    expected={'answers','evidence_ids','insufficient_evidence','requirements','hypotheses','source_decisions',
              'allocation_reason','parameters','parameter_reasons'}
    assert set(response)==expected and response['requirements']==data['frozen_requirements']
    validate_conditional_response(dict(response,quotas={s:2 for s in SOURCES}),data,budget=6)
    assert data['native_title_catalog']==binding_catalog(data)
    lookup={r['id']:r['title'] for r in data['native_title_catalog']}
    params=deepcopy(response['parameters'])
    assert set(params)=={'provenance','hypotheses'} and params['provenance']=='fresh_llm_parameters'
    reasons=response['parameter_reasons'];assert set(reasons)==set(params['hypotheses'])
    for hid,rs in params['hypotheses'].items():
        assert set(reasons[hid])==set(rs)
        for rid,r in rs.items():
            assert set(r)=={'source_affinity','cue_channels','native_title_ids'}
            ids=r.pop('native_title_ids');assert isinstance(ids,list) and len(ids)==len(set(ids)) and set(ids)<=set(lookup)
            r['entity_titles']=[lookup[i] for i in ids]
            assert isinstance(r['cue_channels'],list) and len(r['cue_channels'])==len(set(r['cue_channels']))
            assert set(r['cue_channels'])<={'question','observed_entity'}
            assert isinstance(reasons[hid][rid],str) and reasons[hid][rid].strip()
    state=dict(observed_prefix_depths={s:2 for s in SOURCES},queue_lengths=data['queue_lengths'],
        total_candidate_budget=12,records=[dict(id=d['id'],source=d['library'],rank=d['rank'],title=d['title']) for d in data['documents']],
        requirements=deepcopy(data['frozen_requirements']),hypotheses=[dict(id=h['id'],conditions=deepcopy(h['conditions'])) for h in response['hypotheses']],
        answer_consistent=False)
    validate_state(state,params,features,legacy_cfg)
    state['total_candidate_budget']=30
    return dict(state=state,parameters=params,priorities=restore_priorities(state,params,response),acquisition=None)


def local_plan(question,rows,initial,cfg,matcher):
    needs=initial['state']['requirements']
    bindings={title_key(t) for h in initial['parameters']['hypotheses'].values() for p in h.values() for t in p['entity_titles']}
    notes={s:[question]+[n['question_span']+' '+n['relation'] for n in needs if n['kind']!='computation' and s in n['sources']] for s in SOURCES}
    timelines={};scores={};protected={}
    for s in SOURCES:
        rs=rows[s][:36];head=[r['id'] for r in rs[:2]]
        protect={r['id'] for r in rs if r['question_match'] or r['same_title_as_observed'] or title_key(r['title']) in bindings}
        score={r['id']:matcher.score(r['content'],notes[s]) for r in rs}
        screen=TextScreen(rs,head,score,protect,near=cfg['text_near'],low=cfg['text_low']);tl=[]
        for r in rs:
            d=dict(action='read') if r['rank']<=2 else screen.decide(r['id'])
            if r['rank']>2 and d['action']=='read':screen.paid.append(r['id'])
            tl.append(dict(**{k:r[k] for k in ('id','rank','doc_id','title','scope_match','question_match','cross_source_match')},**d))
        timelines[s]=tl;scores.update(score);protected[s]=sorted(protect)
    allocation=plan(initial['state'],initial['parameters'],timelines,cfg,None,initial['priorities'])
    quotas=allocation['paid_counts'];static=initial_select(timelines,quotas,cfg)
    paid={s:static[s]['read_ids'][:2] for s in SOURCES}
    count=min(8,sum(quotas.values()))
    while sum(map(len,paid.values()))<count:
        available=[s for s in SOURCES if len(paid[s])<quotas[s]]
        s=min(available,key=lambda s:(-(quotas[s]-2)/(len(paid[s])-1),s))
        paid[s].append(static[s]['read_ids'][len(paid[s])])
    return dict(allocation=allocation,quotas=quotas,timelines=timelines,
                static={s:static[s]['read_ids'] for s in SOURCES},checkpoint=paid,
                notes=notes,bindings=sorted(bindings),scores=scores,protected=protected)


def feedback_payload(question,rows,initial,p):
    data=payload(question,rows,p['checkpoint'])
    fixed={s:p['quotas'][s]-len(p['checkpoint'][s]) for s in SOURCES}
    fields=('id','title','rank','scope_match','question_match','cross_source_match')
    remaining={s:[{k:r[k] for k in fields} for r in rs if r['action']=='read' and r['id'] not in p['checkpoint'][s]] for s,rs in p['timelines'].items()}
    data.update(initial_requirements=initial['state']['requirements'],remaining_metadata=remaining,
        total_paid_budget=30,already_paid_counts={s:len(v) for s,v in p['checkpoint'].items()},
        remaining_budget=sum(fixed.values()),fixed_additional_quotas=fixed,original_total_quotas=p['quotas'],metadata_horizon=36)
    return data


def validate_feedback(obj,data):
    assert set(obj)=={'evidence_summary','requirements','candidate_decisions','stop','selection_reason'}
    adapted={k:v for k,v in obj.items() if k!='selection_reason'}
    adapted.update(additional_quota={s:0 for s in SOURCES} if obj['stop'] else data['fixed_additional_quotas'],allocation_reason=obj['selection_reason'])
    validate_aggregate(adapted,data)
    return obj


def continuation(rows,p,cfg,matcher,positive=(),checkpoint=None,quotas=None):
    paid=p['checkpoint'] if checkpoint is None else checkpoint
    quotas=p['quotas'] if quotas is None else quotas
    byid={r['id']:r for rs in rows.values() for r in rs};positive=set(positive)
    features={};bindings=set(p['bindings']);old={r['id']:r for rs in p['timelines'].values() for r in rs}
    def feature(eid):
        if eid not in features:
            r=byid[eid];s=r['source'];cue=r['question_match'] or r['cross_source_match']
            protected=(old.get(eid,{}).get('reason')=='visible_scope_or_binding_cue' if r['rank']<=36 else
                       bool(r['same_title_as_observed'] or title_key(r['title']) in bindings)) or cue
            score=p['scores'].get(eid)
            if score is None and not protected:score=matcher.score(r['content'],p['notes'][s])
            features[eid]=dict(text_feature(r['content']),source='text',protected=protected,need_score=score,positive_cue=cue or eid in positive)
        return features[eid]
    traces={s:stream_source(iter(rows[s][:800]),paid[s],quotas[s],feature,cfg,'cue_defer',scan_guard=800) for s in SOURCES}
    return dict(selected={s:t['read_ids'] for s,t in traces.items()},scans={s:t['scan_depth'] for s,t in traces.items()},
                trace_counts={s:__import__('collections').Counter(r['action'] for r in t['trace']) for s,t in traces.items()},quotas=quotas)


def materialize(rows,selected,quotas=None,scans=None):
    byid={r['id']:r for rs in rows.values() for r in rs};strict={s:[byid[e]['doc_id'] for e in es] for s,es in selected.items()}
    visible=scans or {s:36 for s in SOURCES};uniform={s:set(ds) for s,ds in strict.items()}
    for s in SOURCES:
        hashes={text_feature(byid[e]['content'])['hash'] for e in selected[s]}
        for r in rows[s][:max(36,visible[s])]:
            if text_feature(r['content'])['hash'] in hashes:uniform[s].add(r['doc_id'])
    return dict(selected=selected,docs=strict,uniform_docs={s:sorted(v) for s,v in uniform.items()},
                paid=sum(map(len,selected.values())),quotas=quotas,scans=visible)
