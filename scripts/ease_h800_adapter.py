"""Fresh-input adapter of the frozen H800 continuation; no labels or model calls."""
from collections import defaultdict
from activeprobe.cheap_queue_metadata import make_preview,title_key
from activeprobe.need_conditioned_online import table_keys,entity_key
from activeprobe.text_read_filter import TextScreen
from activeprobe.streaming_skip_probe import stream_source,text_feature

SOURCES=('text','image')

def first200(question,order,cats,table,parameters,cached_scores,notes,matcher,cfg):
    """Reproduce the historical metadata/TextScreen preprocessing through H200."""
    records={s:[dict(id=('T' if s=='text' else 'I')+f'{i:02}',rank=i,doc_id=did,title=cats[s][did]['title'],
                    **({'content':cats[s][did]['text']} if s=='text' else {})) for i,did in enumerate(order[s][:200],1)] for s in SOURCES}
    preview=make_preview(order,cats,dict(text=2,image=2),30,question,table,horizon=200)['sources']
    bound={title_key(t) for h in parameters['hypotheses'].values() for p in h.values() for t in p['entity_titles']}
    protected_ranks={r['rank'] for r in preview['text'] if r['table_match_count'] or r['title_mentioned_in_question'] or r['same_title_as_observed'] or title_key(r['title']) in bound}
    protected={r['id'] for r in records['text'] if r['rank'] in protected_ranks}
    byid={r['id']:r for r in records['text']}
    class Scores(dict):
        def get(self,eid,default=None):
            if eid not in self:self[eid]=matcher.score(byid[eid]['content'],notes)
            return self[eid]
    scores=Scores(cached_scores);scope=table_keys(table);timeline={}
    for s,rs in records.items():
        if s=='text':screen=TextScreen(rs,[r['id'] for r in rs[:2]],scores,protected,near=cfg['text_near'],low=cfg['text_low'])
        cues={r['rank']:r for r in preview[s]};ts=[]
        for r in rs:
            d=dict(action='read')
            if s=='text' and r['rank']>2:
                d=screen.decide(r['id'])
                if d['action']=='read':screen.paid.append(r['id'])
            v=cues.get(r['rank'],{})
            ts.append(dict(**{k:r[k] for k in ['id','rank','doc_id','title']},**d,
                scope_match=v.get('table_match_count',0)>0 or entity_key(r['title']) in scope,
                question_match=v.get('title_mentioned_in_question',False),
                cross_source_match=any(ref['source']!=s for ref in v.get('same_title_as_observed',[]))))
        timeline[s]=ts
    # Visual screening here is unnecessary: continuation only consumes its raw
    # rank/title cues, and applies exact-payload screening against acquired data.
    return timeline,dict(scores)

def continue_h800(question,order,cats,table,parameters,notes,prefix_rows,scores,paid,quotas,positive_ids,image_hash,matcher,cfg,mode='cue_defer'):
    scope=table_keys(table)
    literal={title_key(c) for row in table['rows'] for c in row if isinstance(c,str) and len(title_key(c))>=3 and any(v.isalpha() for v in title_key(c))}
    qkey=' '+title_key(question)+' ';seen=defaultdict(set)
    for s,ds in order.items():
        for did in ds[:2]:seen[title_key(cats[s][did]['title'][:160])].add(s)
    bound={title_key(t) for h in parameters['hypotheses'].values() for p in h.values() for t in p['entity_titles']}
    oldrows={r['id']:r for rs in prefix_rows.values() for r in rs};rows={};features={};scores=dict(scores)
    def current(s,i):
        eid=('T' if s=='text' else 'I')+f'{i:02}'
        if eid in oldrows:r=oldrows[eid]
        else:
            did=order[s][i-1];title=cats[s][did]['title'];key=title_key(title[:160]);truncated=len(title)>160
            tm=not truncated and key in literal;qm=bool(key and len(key)>=3 and not truncated and ' '+key+' ' in qkey)
            obs=seen.get(key,set()) if not truncated else set()
            r=dict(id=eid,rank=i,doc_id=did,title=title,scope_match=tm or entity_key(title) in scope,
                   question_match=qm,cross_source_match=any(x!=s for x in obs),protected=bool(tm or qm or obs or key in bound))
        rows[eid]=r;return r
    def records(s):
        for i in range(1,min(800,len(order[s]))+1):yield current(s,i)
    def feature(eid):
        if eid in features:return features[eid]
        s='text' if eid.startswith('T') else 'image';r=rows.get(eid) or current(s,int(eid[1:]));cues=bool(r.get('scope_match') or r.get('question_match') or r.get('cross_source_match'))
        if s=='image':f=dict(hash=image_hash(r['doc_id']),source=s)
        else:
            protected=r.get('reason')=='visible_scope_or_binding_cue' or r.get('protected',False) or cues
            score=scores.get(eid,r.get('max_need_similarity'))
            if r['rank']>200 and score is None and not protected:
                score=matcher.score(cats[s][r['doc_id']]['text'],notes);scores[eid]=score
            f=dict(text_feature(cats[s][r['doc_id']]['text']),source=s,need_score=score,protected=protected)
        f['positive_cue']=cues or eid in positive_ids;features[eid]=f;return f
    traces={s:stream_source(records(s),paid[s],quotas[s],feature,cfg,mode,scan_guard=800) for s in SOURCES}
    selected={s:t['read_ids'] for s,t in traces.items()}
    assert sum(map(len,selected.values()))<=30
    assert all(set(paid[s])<=set(selected[s]) for s in SOURCES)
    return dict(selected=selected,scans={s:t['scan_depth'] for s,t in traces.items()},traces=traces,
                docs={s:[rows[e]['doc_id'] for e in ids] for s,ids in selected.items()})
