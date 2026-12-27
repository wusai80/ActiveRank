"""Parameterised version of the frozen H800 attribution selector; no labels."""
from collections import defaultdict,Counter
from functools import lru_cache
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.need_conditioned_online import entity_key,table_keys
from activeprobe.streaming_skip_probe import stream_source,text_feature


def select(question,order,cats,table,needtexts,bindings,quotas,cfg,matcher,image_hash):
    scope=table_keys(table)
    literal={title_key(c) for row in table['rows'] for c in row if isinstance(c,str) and len(title_key(c))>=3 and any(x.isalpha() for x in title_key(c))}
    qkey=' '+title_key(question)+' ';seen=defaultdict(set)
    for s,ds in order.items():
        for did in ds[:2]:
            title=cats[s][did]['title']
            if len(title)<=160:seen[title_key(title)].add(s)
    rows={};features={}
    def records(s):
        for i,did in enumerate(order[s][:800],1):
            eid=('T' if s=='text' else 'I')+f'{i:02}'
            if eid not in rows:
                title=cats[s][did]['title'];key=title_key(title[:160]);ok=len(title)<=160
                scope_match=bool(ok and (key in literal or entity_key(title) in scope))
                question_match=bool(ok and len(key)>=3 and ' '+key+' ' in qkey)
                cross=bool(ok and any(other!=s for other in seen.get(key,set())))
                rows[eid]=dict(id=eid,rank=i,doc_id=did,title=title,title_key=key,source=s,positive_cue=scope_match or question_match or cross)
            yield rows[eid]
    for s in order:
        it=records(s);next(it);next(it)
    def feature(eid):
        if eid not in features:
            r=rows[eid];s=r['source'];positive=r['positive_cue']
            if s=='image':f=dict(hash=image_hash(r['doc_id']),source=s,positive_cue=positive)
            else:
                protected=positive or (len(r['title'])<=160 and r['title_key'] in bindings)
                score=None if protected else matcher.score(cats[s][r['doc_id']]['text'],needtexts)
                f=dict(text_feature(cats[s][r['doc_id']]['text']),source=s,positive_cue=positive,protected=protected,need_score=score)
            features[eid]=f
        return features[eid]
    cache={};methods={}
    for name,q in quotas.items():
        traces={}
        for s,k in q.items():
            key=s,k
            if key not in cache:
                head=[('T' if s=='text' else 'I')+f'{i:02}' for i in (1,2)]
                cache[key]=stream_source(records(s),head,k,feature,cfg,'cue_defer',scan_guard=800)
            traces[s]=cache[key]
        selected={s:t['read_ids'] for s,t in traces.items()}
        methods[name]=dict(quotas=q,selected=selected,docs={s:[rows[e]['doc_id'] for e in es] for s,es in selected.items()},
            paid=sum(len(v) for v in selected.values()),scans={s:t['scan_depth'] for s,t in traces.items()},
            fallback_reads={s:t['fallback_reads'] for s,t in traces.items()},
            trace_counts={s:dict(Counter(e['action'] for e in t['trace'])) for s,t in traces.items()})
        assert methods[name]['paid']==30
    return methods
