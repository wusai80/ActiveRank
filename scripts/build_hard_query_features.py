"""Native semantic annotations for frozen hard queries; no gold or answer input.

Each route quotes its complete original short passage as a source anchor.
The mappings/descriptions below are assistant judgements, not heuristic labels.
"""
import hashlib
import json
from pathlib import Path

from activeprobe.conditional_rank import validate
from scripts.hard_query_pilot_io import ROOT, read, write, lock


def row(name, facet, description, direct='', partial='', tentative=''):
    return (name, facet, description, [(d, bounds) for ids, bounds in
            [(direct, [1., 1.]), (partial, [.5, 1.]), (tentative, [0., .25])]
            for d in ids.split()])


def crime():
    return [
        row('date', 'timeline', 'Incident date June24,2016.', 'D012 D014'),
        row('time', 'timeline', 'Incident/response approximately5pm Friday.', 'D005 D006 D012 D017'),
        row('meeting', 'timeline', 'Christy called a family meeting before the shooting; accounts link it to an argument.', 'D001 D004 D013', 'D006'),
        row('weapon', 'timeline', 'Reported five-shot .38-caliber handgun.', 'D001 D004'),
        row('escape', 'timeline', 'Shooting began inside, father/daughters fled; Madison collapsed outside.', 'D001 D004 D006'),
        row('pursuit_reload', 'timeline', 'Taylor pursued outside; mother returned inside to reload then shot again, according to witnesses/investigators.', 'D001 D002 D016 D017 D020'),
        row('hospital', 'timeline', 'At least one report places one daughter death later at hospital; victim identity not resolved by that excerpt.', 'D018 D020'),
        row('prior_contacts', 'timeline', 'Authorities report repeated prior calls to the home, with mental-health/medical concerns; do not assert these caused the shooting.', 'D010 D013 D016'),
        row('first_call', '911_calls', 'First call identified as Madison: pleas/apologies and requests not to shoot.', 'D003 D009'),
        row('first_cutoff', '911_calls', 'First call ends during father promise to do whatever mother wanted.', 'D009'),
        row('second_call', '911_calls', 'Second caller is only possibly a daughter; weakly says she shot followed by inaudible material.', 'D020'),
        row('neighbor_call', '911_calls', 'Neighbor call describes repeated shooting and return with more bullets; identified as third inD020.', 'D020', 'D002'),
        row('both_called', '911_calls', 'A separate account says both daughters called911; do not erase the uncertain identity wording of the second-call transcript.', 'D007', 'D015'),
        row('birthday', 'father_role', 'Meeting was on the husband birthday.', 'D001'),
        row('unharmed', 'father_role', 'Jason escaped and was physically unharmed.', 'D005 D006 D011 D014', 'D001 D004'),
        row('culdesac', 'father_role', 'Jason ran to the end of the cul-de-sac.', 'D004'),
        row('father_plea', 'father_role', 'Father begged mother to put the weapon away or not point it at them.', 'D007 D009', 'D003 D015'),
        row('punishment_motive', 'father_role', 'Sheriff/family friend attributed a motive of making the husband suffer; allegation rather than established psychological causation.', 'D013 D019'),
        row('marital_context', 'father_role', 'Accounts describe troubled marriage/divorce as context for meeting.', 'D006 D013 D019'),
        row('agencies', 'police_response', 'Fort Bend sheriff personnel and Fulshear police responded.', 'D016 D017', 'D011 D012'),
        row('drop_weapon', 'police_response', 'Mother did not obey a demand to drop the handgun.', 'D005 D016'),
        row('officer_shot', 'police_response', 'A Fulshear officer fatally shot Christy; one-shot detail appears inD016/D017.', 'D016 D017', 'D002 D003 D005 D008 D010 D011 D012'),
        row('arrival_shooting', 'police_response', 'Police account says officers saw continued shooting as they arrived.', 'D016', 'D010 D017'),
        row('evidence', 'police_response', 'Crime-scene investigators collected/bagged the gun.', 'D011 D012 D014'),
        row('intervention_account', 'police_response', 'One excerpt says officer intervened before another shot at Madison; keep this attributed detail distinct from other timing accounts.', 'D008')
    ]


def leave():
    return [
        row('sixteen_weeks', 'eligibility', 'Proposal offers16 weeks for medical/family leave, not an enacted12-week or6-week program.', 'D001 D003 D009', 'D006'),
        row('care_events', 'eligibility', 'Qualifying care includes birth/adoption and illness/family care; some accounts also specify fostering or deployment recovery.', 'D001 D009'),
        row('part_full', 'eligibility', 'Nearly all full-time and part-time workers contemplated.', 'D001'),
        row('private_nonresident', 'eligibility', 'PrivateDC-business employees eligible regardless of residence.', 'D004'),
        row('resident_optin', 'eligibility', 'DC-resident federal workers and residents working outsideDC can opt in.', 'D004', 'D018'),
        row('nonresident_feds', 'eligibility', 'Maryland/Virginia residents working for federal government inDC excluded.', 'D004 D006'),
        row('self_employed', 'eligibility', 'Self-employed residents allowed to opt out in this account.', 'D018'),
        row('full_first_thousand', 'compensation', '100% of first$1,000 weekly pay; annual$52,000 equivalent stated inD003.', 'D003 D005'),
        row('half_above', 'compensation', '50% of income above first$1,000 weekly added to base replacement.', 'D003 D005'),
        row('cap', 'compensation', 'Maximum benefit$3,000 per week.', 'D005'),
        row('claim', 'compensation', 'Employees claim benefits from the fund.', 'D005'),
        row('employer_pool', 'funding', 'New private-employer levy/contributions finance a city fund similar to unemployment insurance.', 'D007 D018', 'D008'),
        row('salary_sliding', 'funding', 'Employer contribution scale varies with employee pay.', 'D007', 'D018'),
        row('personal_optin', 'funding', 'Resident opt-in groups make their own personal contributions, an exception to generic employer-only descriptions.', 'D004 D018'),
        row('charter', 'funding', 'Account cites charter bar on taxing nonresidents to explain employer-financing approach.', 'D008'),
        row('study_grant', 'funding', '2014 federal$96,000 grant funded study of options, not total program benefits.', 'D005'),
        row('program_budget', 'funding', 'Clearly scoped total cost of this16-week program;D002 mentions$2m without tying it to this version.', tentative='D002'),
        row('low_income', 'labor_and_national_impact', 'Supporters expect reduced inability to afford leave and income inequality.', 'D002 D011 D014'),
        row('women_return', 'labor_and_national_impact', 'Silverman links policy to women returning/remain in workforce.', 'D011'),
        row('regional_loyalty', 'labor_and_national_impact', 'Grosso argues greater regional competitiveness and loyalty; Maryland/Virginia comparison in the report time frame.', 'D002'),
        row('business_objection', 'labor_and_national_impact', 'DC Chamber fears employer-funded program makesDC uncompetitive.', 'D007'),
        row('cost_effectiveness', 'labor_and_national_impact', 'Institute for Women Policy Research model described as favorable, not actual measured outcomes.', 'D007'),
        row('productivity', 'labor_and_national_impact', 'Grosso anticipates happier, more productive employees.', 'D008'),
        row('bill_identity', 'labor_and_national_impact', 'Silverman/Grosso introduced Universal Paid Leave Act of2015 after federal policy debate.', 'D009', 'D018'),
        row('federal_momentum', 'labor_and_national_impact', 'Obama/Perez support state/local action amid lack of national policy; details include grant expansion or local policy precedent.', 'D006 D009 D011', 'D003 D018'),
        row('other_policy_models', 'labor_and_national_impact', 'Other cited approaches include a proposed federal tax credit or separateSF six-week policy; chronology must not be merged withDC proposal.', 'D019', 'D012', 'D010 D017 D020')
    ]


def debate():
    return [
        row('event_anchor', 'media_judgements', 'Likely target is sixth debate afterNH;PBS Thursday Milwaukee identifies an event. Request itself leaves recent undated.', 'D001 D019', 'D010 D015'),
        row('clinton_verdict', 'media_judgements', 'Supplied commentary favors Clinton calm performance/unchanged race dynamics; not a proven media consensus.', 'D001 D010 D015', 'D002'),
        row('sanders_repetition', 'media_judgements', 'Sanders criticized as repetitive and unable to alter campaign dynamics.', 'D003', 'D002'),
        row('social_reaction', 'media_judgements', 'Sanders reaction shots reportedly widely shared on social media.', 'D003'),
        row('obama_winner', 'media_judgements', 'One commentary calls Obama a winner as both candidates avoid criticism; event identity not explicit.', partial='D007'),
        row('other_losers', 'media_judgements', 'One commentary names Republicans and WallStreet losers; not clearly dated to target debate.', partial='D007'),
        row('opposing_verdict', 'media_judgements', 'A contrary Sanders-winner view is not securely linked to target event.', tentative='D017'),
        row('named_media_source', 'media_judgements', 'Specific outlet/journalist attribution for the winner judgements, if supplied; broadcaster identity alone is not authorship.'),
        row('kissinger', 'foreign_policy', 'Sanders criticized Clinton seeking Kissinger advice.', 'D019'),
        row('adviser_reply', 'foreign_policy', 'Clinton questioned Sanders own foreign-policy advisers.', 'D019'),
        row('foreign_performance', 'foreign_policy', 'Commentary doubts Sanders command of foreign policy.', 'D010', 'D002'),
        row('foreign_specifics', 'foreign_policy', 'Concrete policy proposals/rebuttals beyond advisers are not securely supplied for the target event.'),
        row('health_feasibility', 'health_care', 'Clinton attacked feasibility/deliverability of Sanders healthcare proposal.', 'D001'),
        row('health_details', 'health_care', 'Specific healthcare financing/coverage positions for target debate are absent; do not infer from outside knowledge.'),
        row('justice_performance', 'criminal_justice', 'Commentary praises Clinton discussion of systemic racism and criminal-justice reform.', 'D010'),
        row('race_obama', 'criminal_justice', 'Sanders response about doing better on race thanObama criticized as a slip.', 'D003 D015'),
        row('obama_attack', 'criminal_justice', 'Clinton used Sanders prior criticism ofObama against him in the exchange; reported performance rather than a reform policy.', 'D015', 'D001 D003'),
        row('crime_bill', 'criminal_justice', 'Criticism over1994 crime bill exists but is not anchored to this target debate.', tentative='D006'),
        row('death_penalty', 'criminal_justice', 'Death-penalty positions come from a differently described three-candidateMaddow setting, not established as target event.', tentative='D018'),
        row('justice_proposals', 'criminal_justice', 'Specific agreed/disputed reform proposals in the target debate are not supplied beyond broad performance descriptions.')
    ]


def main():
    protocol = read(ROOT / 'protocol.json')
    builds = {'multi_news-test-241': crime, 'multi_news-test-4998': leave, 'multi_news-test-3936': debate}
    packets = []
    for q in protocol['selected_queries']:
        p = ROOT / q
        # Prior choices must already be frozen; annotator cannot silently revise them.
        for filename in ['pointwise-lock.json', 'direct-lock.json']:
            for n, h in read(p / filename).items():
                assert hashlib.sha256((p / n).read_bytes()).hexdigest() == h
        x = read(p / 'inputs.json'); docs = {d['id']: d for d in x['candidates']}
        atoms = []
        for name, facet, description, evidence in builds[q]():
            atoms.append({'id': name, 'facet': facet, 'description': description, 'importance': 1,
                          'routes': [{'id': f'{name}-{i}', 'requires': [d], 'support': bounds,
                                      'quotes': [{'document_id': d, 'text': docs[d]['text']}],
                                      'rationale': description + ' Support interval rates source applicability, not calibrated truth probability.'}
                                     for i, (d, bounds) in enumerate(evidence)]})
        packet = {'schema_version': 1, 'query_id': q, 'request': x['request'],
                  'documents': [{'id': d['id'], 'text': d['text'], 'prior_rank': d['source_ranks']['qwen3']} for d in x['candidates']],
                  'baseline_ids': read(p / 'pointwise-orders.json')['coarse'][:4],
                  'facets': protocol['facets'][q], 'atoms': atoms, 'decision_margin': 0.,
                  'budget': protocol['limits'],
                  'review': {'reviewed_ids': list(docs), 'unmapped_content': {d: [] for d in docs},
                             'scope_note': 'Native review of20 passages; include request-relevant material, flag ambiguous applicability. Tangential biography, other debates, unrelated wage policies excluded. Completeness is not independently certified.'},
                  'annotation_status': 'Native same-assistant after pointwise/direct locks, before reader results; no gold'}
        validate(packet); packets.append(packet)
    for packet in packets:
        p = ROOT / packet['query_id']
        write(p / 'features.json', packet)
        lock(p, ['features.json'], 'feature-lock.json')
    print(json.dumps({'queries': len(packets), 'atoms': sum(len(p['atoms']) for p in packets),
                      'routes': sum(len(a['routes']) for p in packets for a in p['atoms']),
                      'multi_document_routes': 0}, indent=2))


if __name__ == '__main__':
    main()
