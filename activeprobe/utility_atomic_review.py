"""Candidate atomic scoring for P0 anchors; never silently replace the old Q."""
from .utility_measurement import exact_keys, nonempty
from .utility_review import identity_key

TAGS = {'missing', 'wrong_fact', 'unsupported', 'wrong_unit', 'scope_loss', 'contradiction'}


def score_item(item, unit_ids):
    exact_keys(item, ('item_id', 'reference_status', 'units', 'extraneous_material_error', 'reason'))
    nonempty(item['item_id']); nonempty(item['reason'])
    if item['reference_status'] == 'reference_uncertain':
        if item['units'] is not None or item['extraneous_material_error'] is not None:
            raise ValueError('uncertain reference must not receive credits or penalty')
        return None
    if item['reference_status'] != 'scorable':
        raise ValueError('invalid reference status')
    if type(item['extraneous_material_error']) is not bool:
        raise ValueError('extra-claim flag must be boolean')
    if not unit_ids or len(set(unit_ids)) != len(unit_ids):
        raise ValueError('required units must be unique and nonempty')
    units = item['units']
    if not isinstance(units, list):
        raise ValueError('units must be a list')
    seen = set(); credits = []
    for unit in units:
        exact_keys(unit, ('unit_id', 'credit', 'error_tags', 'reason'))
        uid = unit['unit_id']
        if not isinstance(uid, str) or uid not in unit_ids or uid in seen:
            raise ValueError('unknown or duplicate unit')
        seen.add(uid)
        value = unit['credit']
        if type(value) not in (int, float) or value not in (0, .5, 1):
            raise ValueError('credit must be numeric 0, 0.5 or 1')
        tags = unit['error_tags']
        if not isinstance(tags, list) or any(not isinstance(t, str) or t not in TAGS for t in tags) or len(set(tags)) != len(tags):
            raise ValueError('invalid error tags')
        nonempty(unit['reason']); credits.append(value)
    if seen != set(unit_ids):
        raise ValueError('missing required units')
    q = sum(credits)/len(credits)
    return min(q, .5) if item['extraneous_material_error'] else q


def validate(review, answers, references, packet_hash):
    exact_keys(review, ('schema', 'reviewer_identity', 'completed', 'reference_first_attested', 'source_packet_sha256', 'items', 'rubric_issues'))
    if review['schema'] != 'atomic-v3-candidate' or review['completed'] is not True or review['reference_first_attested'] is not True:
        raise ValueError('pending or wrong review version')
    key = identity_key(review['reviewer_identity'])
    if review['source_packet_sha256'] != packet_hash:
        raise ValueError('wrong answer-release-lock binding')
    if not isinstance(review['rubric_issues'], list):
        raise ValueError('rubric issues must be list')
    for issue in review['rubric_issues']: nonempty(issue)
    refs = {r['reference_id']: r for r in references}
    by_id = {a['item_id']: a for a in answers}
    if len(refs) != len(references) or len(by_id) != len(answers):
        raise ValueError('duplicate input IDs')
    if not isinstance(review['items'], list):
        raise ValueError('items must be list')
    scores = {}; profiles = {}
    for item in review['items']:
        iid = item.get('item_id')
        if not isinstance(iid, str) or iid not in by_id or iid in scores:
            raise ValueError('unknown or duplicate answer')
        units = [u['unit_id'] for u in refs[by_id[iid]['reference_id']]['required_units']]
        scores[iid] = score_item(item, units)
        profiles[iid] = (item['reference_status'], None if item['units'] is None else tuple((u, next(x['credit'] for x in item['units'] if x['unit_id']==u)) for u in units), item['extraneous_material_error'])
    if set(scores) != set(by_id):
        raise ValueError('missing answers')
    return key, scores, profiles


def compare(first, second, answers, references, packet_hashes, expectations):
    ka, qa, pa = validate(first, answers, references, packet_hashes[0])
    kb, qb, pb = validate(second, answers, references, packet_hashes[1])
    if ka == kb:
        raise ValueError('two identical reviewer identities cannot form independent pair')
    expected = {e['item_id']:e for e in expectations}
    if len(expected)!=len(expectations) or set(expected)!=set(qa):
        raise ValueError('expectation IDs mismatch')
    refunits={r['reference_id']:[u['unit_id'] for u in r['required_units']] for r in references}
    profiles = {}
    for iid,e in expected.items():
        profiles[iid]=(e['reference_status'],None if e['credits'] is None else tuple(zip(refunits[e['reference_id']],e['credits'])),None if e['credits'] is None else e['extraneous_material_error'])
    rows=[]; errors=[]
    for a in answers:
        i=a['item_id']; e=expected[i]
        if qa[i] is not None and qb[i] is not None:errors.append(abs(qa[i]-qb[i]))
        rows.append({'item_id':i,'reference_id':a['reference_id'],'category':e['category'],'q_a':qa[i],'q_b':qb[i],'coordinator_expected_q':e['expected_Q'],'profiles_agree':pa[i]==pb[i],'a_matches_expected':pa[i]==profiles[i],'b_matches_expected':pb[i]==profiles[i]})
    gates={}
    for name,q,p in [('a',qa,pa),('b',qb,pb)]:
        exact=sum(p[i]==profiles[i] for i in p)/len(p)
        statuses=all(p[i][0]==profiles[i][0] for i in p)
        hard=all(q[i] is not None and q[i]<1 for i,e in expected.items() if e['category'] in {'wrong_units','unsupported_correct','unsupported_extra'})
        positives=all(q[i] is not None and q[i]>0 for i,e in expected.items() if e['category'] in {'fully_supported','alternative_supported'})
        gates[name]={'exact_expected_fraction':exact,'reference_statuses_match':statuses,'hard_errors_not_full_credit':hard,'supported_positive_not_zero':positives,'passes_prespecified_gate':exact>=.9 and statuses and hard and positives}
    return {'schema':'atomic-v3-calibration-analysis','items':rows,'item_count':len(rows),'profile_agreement_count':sum(r['profiles_agree'] for r in rows),'mutually_scorable_count':len(errors),'mean_absolute_Q_difference':sum(errors)/len(errors) if errors else None,'gates':gates,'all_gates_pass':all(g['passes_prespecified_gate'] for g in gates.values()),'expectations_are_independent_truth':False,'synthetic_calibration_only':True,'ready_for_H1':False,'final_quality_labels_created':False}
