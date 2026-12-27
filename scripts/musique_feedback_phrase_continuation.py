"""Versioned feedback-state repair; frozen original engine stays reproducible."""
from collections import Counter
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.feedback_phrase_state import project_feedback,title_cues
from activeprobe.streaming_skip_probe import stream_source,text_feature


def continuation(question,rows,plan,initial,feedback,cfg,matcher,*,promote_cues=True):
    if feedback['stop']:raise ValueError('A stopped trajectory must remain stopped')
    if sum(plan['quotas'].values())>30:raise ValueError('B30 exceeded')
    sources=tuple(rows)
    byid={r['id']:r for rs in rows.values() for r in rs}
    paid=[byid[e] for es in plan['checkpoint'].values() for e in es]
    state=project_feedback(question,initial['state']['requirements'],feedback,paid,sources)
    positive={d['id'] for d in feedback['candidate_decisions'] if d['decision']=='prioritize'}
    old={r['id']:r for rs in plan['timelines'].values() for r in rs}
    bindings=set(plan['bindings']);features={};matched={}
    def feature(eid):
        if eid not in features:
            r=byid[eid];s=r['source']
            cues=title_cues(r['title'],s,state) if promote_cues else []
            if cues:matched[eid]=cues
            original=r['question_match'] or r['cross_source_match']
            protected=(old.get(eid,{}).get('reason')=='visible_scope_or_binding_cue' if r['rank']<=36 else
                bool(r['same_title_as_observed'] or title_key(r['title']) in bindings)) or original or bool(cues)
            # Old per-record need scores belong to the old semantic state.
            # Recompute against updated notes; never reuse those stale scores.
            score=None if protected else matcher.score(r['content'],state['notes'][s])
            features[eid]=dict(text_feature(r['content']),source='text',protected=protected,
                need_score=score,positive_cue=original or eid in positive or bool(cues))
        return features[eid]
    traces={s:stream_source(iter(rows[s][:800]),plan['checkpoint'][s],plan['quotas'][s],feature,cfg,'cue_defer',scan_guard=800) for s in sources}
    return dict(selected={s:t['read_ids'] for s,t in traces.items()},scans={s:t['scan_depth'] for s,t in traces.items()},
      quotas=plan['quotas'],trace_counts={s:dict(Counter(e['action'] for e in t['trace'])) for s,t in traces.items()},
      feedback_state=state,matched_title_cues=matched,variant='notes_and_cues' if promote_cues else 'notes_only')
