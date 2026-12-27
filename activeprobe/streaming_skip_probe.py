"""Causal, training-free queue continuation; no future candidate inspection.

Only `current` is exposed on each step. Unknown value is not proven irrelevance:
cue mode defers unknowns and can return to them at the scan guard. The guard is
an explicit compute limit, not a paid-record budget or an oracle jump target.
"""
from activeprobe.text_read_filter import exact_hash, critical_tokens, shingles


def stream_source(records, paid_ids, quota, feature, cfg, mode, scan_guard=200):
    assert mode in ('screen_only', 'cue_defer')
    assert len(paid_ids)==len(set(paid_ids)) and len(paid_ids)<=quota
    # `records` may be a one-pass generator. No global sort, max, or suffix read.
    paid=list(paid_ids);paid_set=set(paid);known_features={i:feature(i) for i in paid}
    hashes={f['hash']:i for i,f in known_features.items()};deferred=[];trace=[];depth=0
    def screen(eid, f):
        if f['hash'] in hashes:return 'exact_alias',hashes[f['hash']]
        if f['source']=='text' and not f['protected']:
            if f['shingles']:
                for prev in paid:
                    old=known_features[prev]
                    overlap=len(f['shingles']&old['shingles'])/len(f['shingles'])
                    if overlap>=cfg['text_near'] and f['critical']<=old['critical']:return 'near_discard',prev
            if f['need_score'] is not None and f['need_score']<cfg['text_low']:return 'low_match_discard',None
        return None,None
    def commit(eid,f):
        paid.append(eid);paid_set.add(eid);known_features[eid]=f;hashes.setdefault(f['hash'],eid)
    iterator=iter(records)
    while len(paid)<quota and depth<scan_guard:
        try:r=next(iterator)
        except StopIteration:break
        depth=r['rank'];eid=r['id']
        if eid in paid_set:
            trace.append(dict(id=eid,rank=depth,action='already_paid',paid_after=len(paid)));continue
        f=feature(eid);action,rep=screen(eid,f)
        if action:
            trace.append(dict(id=eid,rank=depth,action=action,representative=rep,paid_after=len(paid)));continue
        if mode=='cue_defer' and not f['positive_cue']:
            deferred.append((eid,f));trace.append(dict(id=eid,rank=depth,action='defer_unknown',paid_after=len(paid)));continue
        commit(eid,f);trace.append(dict(id=eid,rank=depth,action='read',paid_after=len(paid)))
    # At the explicit scan guard, fall back to already inspected metadata in
    # original order; do not claim that deferred records are irrelevant.
    fallback=0
    for eid,f in deferred:
        if len(paid)>=quota:break
        action,rep=screen(eid,f)
        if action:
            trace.append(dict(id=eid,action=action,representative=rep,phase='deferred_fallback',paid_after=len(paid)));continue
        commit(eid,f);fallback+=1
        trace.append(dict(id=eid,action='read',phase='deferred_fallback',paid_after=len(paid)))
    return dict(read_ids=paid,paid=len(paid),scan_depth=depth,scan_guard=scan_guard,
        guard_reached=depth>=scan_guard,unknown_deferred=len(deferred),fallback_reads=fallback,trace=trace)


def text_feature(text):
    return dict(hash=exact_hash(text),critical=critical_tokens(text),shingles=shingles(text))
