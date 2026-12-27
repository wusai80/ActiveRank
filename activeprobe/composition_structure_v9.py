"""Derive structural classes from source-grounded support maps, never answer scores."""
from itertools import combinations
import math

def require(value,message):
    if not value:raise ValueError(message)
def nonempty(s):return isinstance(s,str) and bool(s.strip())
def canon(ids):return tuple(sorted(ids))

def validate_case(row,case):
    ids={c['quote_id'] for c in case['sources']};initial=set(case['initial_ids']);new=ids-initial
    require(row['case_id']==case['case_id'],'case mismatch')
    require(row['reference_status'] in ('scorable','ambiguous','unreadable'),'reference status')
    require(type(row['coverage_exhaustive']) is bool,'coverage flag')
    images={c['path'] for c in case['sources'] if c['modality']=='image'}
    require(set(row['images_inspected'])==images and len(row['images_inspected'])==len(images),'all original images must be inspected')
    require(nonempty(row['reason']),'source reason')
    units=row['units'];require(isinstance(units,list),'units list')
    if row['reference_status']=='scorable':require(bool(units),'scorable case requires necessary units')
    uids=[u['unit_id'] for u in units];require(all(nonempty(i) for i in uids) and len(set(uids))==len(uids),'unit IDs')
    for unit in units:
        require(nonempty(unit['requirement']),'unit requirement')
        options=unit['support_options'];require(isinstance(options,list),'support options')
        seen=set()
        for option in options:
            source_ids=option['ids'];key=canon(source_ids)
            require(1<=len(source_ids)<=3 and len(set(source_ids))==len(source_ids) and set(source_ids)<=ids,'invalid support IDs')
            require(key not in seen,'duplicate support option');seen.add(key)
            evidence=option['evidence'];require(len(evidence)==len(source_ids) and {e['quote_id'] for e in evidence}==set(source_ids),'every support source needs evidence locator')
            require(all(nonempty(e['locator']) and nonempty(e['claim']) for e in evidence),'empty locator/claim')
            require(nonempty(option['why_sufficient']),'sufficiency rationale')
            if len(source_ids)>1:require(nonempty(option['why_each_needed']),'joint support needs necessity rationale')
        require(not any(set(a)<set(b) for a in seen for b in seen),'support options must be minimal; remove supersets')
        if not options:require(nonempty(unit['missing_reason']),'missing fact needs source-grounded reason')
    seen=set()
    for blocked in row['blocked_sets']:
        key=canon(blocked['ids']);require(len(key)<=2 and len(set(key))==len(key) and set(key)<=new,'invalid blocked action')
        require(key not in seen and nonempty(blocked['reason']),'duplicate/unexplained blocked action');seen.add(key)
    witness=row['higher_budget_witness']
    if witness is not None:
        require(len(witness['ids'])>=3 and len(set(witness['ids']))==len(witness['ids']) and set(witness['ids'])<=new,'invalid larger witness')
        require(witness['scope_compatible'] is True and nonempty(witness['reason']),'larger witness compatibility')
    require(set(row['axes'])=={'redundancy','scope_distractor','actual_conflict'},'axis coverage')
    for name,axis in row['axes'].items():
        require(axis['status'] in ('present','absent','uncertain') and nonempty(axis['reason']),'axis status/reason')
        require(isinstance(axis['witnesses'],list),'axis witnesses')
        if axis['status']=='present':require(bool(axis['witnesses']),'positive axis needs witness')
        for w in axis['witnesses']:
            require(len(w['ids'])==2 and len(set(w['ids']))==2 and set(w['ids'])<=ids and nonempty(w['reason']),'invalid axis witness')
            require(len(w['evidence'])==2 and {e['quote_id'] for e in w['evidence']}==set(w['ids']),'axis evidence coverage')
            require(all(nonempty(e['locator']) and nonempty(e['claim']) for e in w['evidence']),'axis source locators')
    return True

def derive(row,case):
    validate_case(row,case);initial=set(case['initial_ids']);new=sorted({c['quote_id'] for c in case['sources']}-initial)
    blocked={canon(x['ids']):x['reason'] for x in row['blocked_sets']}
    def assess(added):
        available=initial|set(added)
        missing=[u['unit_id'] for u in row['units'] if not any(set(o['ids'])<=available for o in u['support_options'])]
        return {'ids':list(added),'missing_units':missing,'scope_block':blocked.get(canon(added)),
                'sufficient':not missing and canon(added) not in blocked and bool(row['units'])}
    rows=[assess([])]+[assess([i]) for i in new]+[assess(p) for p in combinations(new,2)]
    zero=rows[0]['sufficient'];singles=[x['ids'] for x in rows if len(x['ids'])==1 and x['sufficient']];pairs=[x['ids'] for x in rows if len(x['ids'])==2 and x['sufficient']]
    witness=row['higher_budget_witness'];larger=False
    if witness is not None:
        larger=assess(witness['ids'])['sufficient'];require(larger,'higher-budget witness lacks required facts')
    if row['reference_status']!='scorable' or not row['coverage_exhaustive']:label='unresolved'
    elif zero:label='initial_sufficient'
    elif singles:label='single_sufficient'
    elif pairs:label='pair_necessary'
    elif any(not u['support_options'] for u in row['units']):label='pool_insufficient'
    elif larger:label='more_than_two'
    else:label='unresolved'
    mods={c['quote_id']:c['modality'] for c in case['sources']}
    return {'case_id':case['case_id'],'class':label,'enumerated_actions':len(rows),'singletons':singles,'sufficient_pairs':pairs,
            'pair_modalities':[{ 'ids':p,'crossmodal':len({mods[i] for i in p})>1} for p in pairs],
            'minimal_sets':[] if label in ('unresolved','pool_insufficient') else [[]] if zero else singles if singles else pairs if pairs else [witness['ids']],
            'action_certificates':rows,'axes':row['axes']}

def validate_review(review,cases,packet_hash,label):
    require(review.get('schema')=='composition-v9-structure','schema')
    require(review.get('completed') is True,'review incomplete')
    require(review.get('reviewer_model_label')==label,'model label')
    require(review.get('input_lock_sha256')==packet_hash,'input lock binding')
    require(len(review['cases'])==len(cases) and {r['case_id'] for r in review['cases']}=={c['case_id'] for c in cases},'case coverage')
    by_id={c['case_id']:c for c in cases}
    return {r['case_id']:derive(r,by_id[r['case_id']]) for r in review['cases']}
