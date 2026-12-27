"""Bounded title-only lookahead, accounted separately from raw evidence reads.

No document text, captions, image pixels, retrieval scores or support labels
are inputs to the cue calculation. Lexical matches are routing hints only.
"""
import json
import unicodedata


def title_key(value):
    text=unicodedata.normalize('NFKD',value).casefold()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in text
                           if not unicodedata.combining(c)).split())


def make_preview(rankings, catalogs, observed, raw_cap, question, common_table,
                 horizon=8, max_title_chars=160, max_matches=3):
    """Return metadata for unread ranks through a fixed horizon; never rerank.

    `catalogs` may hold full records, but only the native title is accessed.
    The common table and question must already be visible to the selector.
    """
    sources=('text','image')
    if set(rankings)!=set(sources) or set(observed)!=set(sources) or set(catalogs)!=set(sources):
        raise ValueError('Expected text and image queues')
    if any(type(x) is not int or x<1 for x in (raw_cap,horizon,max_title_chars,max_matches)):
        raise ValueError('Positive integer limits required')
    if any(type(observed[s]) is not int or not 0<=observed[s]<=len(rankings[s]) for s in sources):
        raise ValueError('Invalid observed depth')
    if sum(observed.values())>raw_cap:raise ValueError('Raw evidence cap exceeded')
    if any(len(r)!=len(set(r)) for r in rankings.values()):raise ValueError('Duplicate ranked IDs')
    def title(source,doc):
        raw=catalogs[source][doc].get('title','')
        if not isinstance(raw,str):raise ValueError('Native title must be text')
        return raw[:max_title_chars],len(raw)>max_title_chars
    cells={}
    for ri,row in enumerate(common_table['rows']):
        for ci,cell in enumerate(row):
            if not isinstance(cell,str):continue
            key=title_key(cell)
            if len(key)>=3 and any(c.isalpha() for c in key):
                cells.setdefault(key,[]).append({'row_index':ri,'column_index':ci})
    seen={}
    for source in sources:
        for rank,doc in enumerate(rankings[source][:observed[source]],1):
            name,_=title(source,doc);key=title_key(name)
            if key:seen.setdefault(key,[]).append({'source':source,'rank':rank})
    question_key=' '+title_key(question)+' '
    remaining=raw_cap-sum(observed.values());queues={}
    for source in sources:
        queues[source]=[]
        for rank in range(observed[source]+1,min(horizon,len(rankings[source]))+1):
            name,truncated=title(source,rankings[source][rank-1]);key=title_key(name)
            matches=cells.get(key,[]) if not truncated else []
            repeats=seen.get(key,[]) if not truncated else []
            cost=rank-observed[source]
            queues[source].append({'metadata_id':('MT' if source=='text' else 'MI')+f'{rank:02d}',
                'rank':rank,'title':name,'title_truncated':truncated,
                'additional_raw_records_to_reach':cost,'reachable_under_remaining_raw_cap':cost<=remaining,
                'exact_title_matches_visible_table':matches[:max_matches],
                'table_match_count':len(matches),
                'title_mentioned_in_question':bool(key and len(key)>=3 and not truncated and ' '+key+' ' in question_key),
                'same_title_as_observed':repeats[:max_matches],
                'observed_title_match_count':len(repeats)})
    return {'kind':'routing_metadata_only','raw_evidence_budget_charge':0,
        'horizon_per_source':horizon,'max_title_characters':max_title_chars,
        'table_reference':'C01','table_coordinates':'zero-based row and column; header excluded',
        'match_meaning':'Normalized literal title match only, not identity, visual attribute, relevance or answer sufficiency.',
        'repetition_meaning':'Same title can be complementary across modalities; it does not prove duplicate content.',
        'sources':queues}


def metadata_ledger(preview):
    rows=[r for source in preview['sources'].values() for r in source]
    packed=json.dumps(preview,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    return {'metadata_items':len(rows),'title_characters':sum(len(r['title']) for r in rows),
            'compact_metadata_json_utf8_bytes':len(packed),'raw_evidence_records_charged':0,
            'model_tokens':'Not estimated here; actual model-input usage must be reported separately.'}
