"""N-text-library adapter of frozen cue-defer; shares the original stream engine."""
from collections import Counter, defaultdict

from activeprobe.cheap_queue_metadata import title_key
from activeprobe.streaming_skip_probe import stream_source, text_feature


def select(question, queues, corpus, needs, bindings, quotas, cfg, matcher):
    seen = defaultdict(set)
    for source, order in queues.items():
        for did in order[:2]:
            title = corpus[did]['title']
            if len(title) <= 160:
                seen[title_key(title)].add(source)
    qkey = ' ' + title_key(question) + ' '
    rows, features, traces = {}, {}, {}

    def records(source):
        for rank, did in enumerate(queues[source][:800], 1):
            eid = f'{source}R{rank:03}'
            if eid not in rows:
                title = corpus[did]['title']; key = title_key(title[:160])
                positive = len(title) <= 160 and (
                    (len(key) >= 3 and ' ' + key + ' ' in qkey)
                    or any(s != source for s in seen.get(key, set())))
                rows[eid] = dict(id=eid, rank=rank, doc_id=did, title=title,
                                 title_key=key, positive_cue=positive)
            yield rows[eid]

    for source in queues:
        it = records(source); next(it); next(it)

    def feature(eid):
        if eid not in features:
            row = rows[eid]
            protected = row['positive_cue'] or (len(row['title']) <= 160 and row['title_key'] in bindings)
            body = corpus[row['doc_id']]['text']
            features[eid] = dict(text_feature(body), source='text',
                                 positive_cue=row['positive_cue'], protected=protected,
                                 need_score=None if protected else matcher.score(body, needs))
        return features[eid]

    for source, quota in quotas.items():
        traces[source] = stream_source(records(source), [f'{source}R001', f'{source}R002'],
                                       quota, feature, cfg, 'cue_defer', scan_guard=800)
    return dict(quotas=quotas, docs={s: [rows[e]['doc_id'] for e in t['read_ids']] for s, t in traces.items()},
                paid=sum(t['paid'] for t in traces.values()),
                scans={s: t['scan_depth'] for s, t in traces.items()},
                fallback_reads={s: t['fallback_reads'] for s, t in traces.items()},
                trace_counts={s: dict(Counter(e['action'] for e in t['trace'])) for s,t in traces.items()})
