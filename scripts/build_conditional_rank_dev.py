"""Persist explicitly authored, posthoc development annotations (not predictions).

These three cases are already exposed. No gold, answers, other queries or model
endpoints are read. Semantic annotation choices below are the assistant's.
"""
import hashlib
import json
from pathlib import Path

from activeprobe.conditional_rank import annotation_prompt, validate

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / 'outputs/strong-pointwise-pilot-20261115'
OUT = REPO / 'outputs/conditional-rank-dev-20261115'


def read(p):
    return json.loads(p.read_text())


def source(doc, quote, bounds=(1., 1.)):
    return ([doc], [(doc, quote)], bounds)


def atom(name, facet, description, *routes):
    return {'id': name, 'facet': facet, 'description': description, 'importance': 1,
            'routes': [{'id': f'{name}-r{i}', 'requires': required,
                        'support': list(bounds),
                        'quotes': [{'document_id': d, 'text': text} for d, text in quotes],
                        'rationale': ('Direct support for an attributed source statement; not independently verified truth.' if bounds == (1., 1.) else
                                      'Incomplete applicability/attribution; conservative heuristic adequacy interval, not a probability.')}
                       for i, (required, quotes, bounds) in enumerate(routes)]}


def austrian():
    return ['definition', 'policy', 'views', 'us_influence'], [
        atom('historical', 'definition', 'Historical classical liberal school, including Hayek, distinguished from the modern political usage.',
             source('D002', 'a set of classical liberal thinkers from the Austro-Hungarian Empire, including Friedrich Hayek')),
        atom('radical', 'definition', 'The Mises/Rothbard tradition invoked by Ron Paul is particularly libertarian.',
             source('D002', 'the thought of Ludwig Von Mises and his student Murray Rothbard, a form of capitalism that is even more libertarian and anarchic'),
             source('D001', 'It seeks to build a strong ethical case for strict libertarianism')),
        atom('intervention', 'policy', 'Attributed rejection of redistribution/regulation and stabilization intervention.',
             source('D001', 'Austrians reject the legitimacy of any intervention to protect the poor or regulate anything')),
        atom('stimulus', 'policy', 'Attributed claim that stimulus causes unsustainable booms; contrast with Friedman.',
             source('D001', 'stimulative policies cause recessions by producing unsustainable bubbles.')),
        atom('commodity_money', 'policy', 'Ron Paul advocates gold and silver instead of fiat currency.',
             source('D076', 'He made the case for returning to the gold and silver standard')),
        atom('proponent', 'views', 'Ron Paul explicitly identifies with Austrian economics.',
             source('D002', 'We are all Austrians now.')),
        atom('spending_critique', 'views', 'An unnamed critic says investment reallocation does not explain aggregate collapse; expectations and stabilizers matter.',
             source('D003', 'criticized for its failure to consider the role of expectations feedback in macroeconomic policy.')),
        atom('empirical_critique', 'views', 'Mainstream acceptance was limited by lack of econometric modeling, according to this account.',
             source('D004', 'the Austrians hadn’t done enough econometric modeling to be taken seriously by the mainstream.')),
        atom('named_school_critic', 'views', 'A named prominent critic explicitly addressing the Austrian school, not just defending monetary policy.',
             source('D032', 'robust growth in a context of price stability in the United States.', (0., .25))),
        atom('academic_outreach', 'us_influence', 'Harper and Koch sought to advance young free-enterprise academics; early interest was small.',
             source('D004', 'Harper and Koch wanted to advance the careers of young academics interested in free enterprise.')),
        atom('institutions', 'us_influence', 'Koch-supported think tanks/research institutions provide a route to policy influence; avoid unsupported founding chronology.',
             source('D031', 'The Cato Institute was founded in 1977 with money from the Charles G. Koch Foundation.')),
        atom('fed_audit', 'us_influence', 'Paul linked opposition to Yellen nomination to a Fed audit vote; excerpt alone leaves first name implicit.',
             source('D025', 'linked to a demand that legislation reflecting his father’s longstanding “Audit the Fed!” battle cry come to a Senate vote.')),
        atom('popular_influence', 'us_influence', 'Paul claims growing popular engagement; not independently measured and first name is implicit.',
             source('D037', 'an intellectual revolution is underway, particularly among young people', (.5, 1.))),
        atom('ryan', 'us_influence', 'Paul Ryan had an interest in Hayek and exposure to policy work.',
             source('D054', "Ryan's fascination with libertarian ideas, particularly those of Ayn Rand and Friedrich Hayek")),
        atom('rand_views', 'us_influence', 'Rand Paul expressed Fed distrust and challenged tax-credit/military-spending proposals; not all are uniquely Austrian.',
             source('D055', "He hit early on his distrust of the Federal Reserve", (.5, 1.)))
    ]


def benghazi():
    return ['origin', 'editors', 'changes', 'reasons', 'sequence'], [
        atom('requester', 'origin', 'Ruppersberger sought public guidance after Petraeus briefing.',
             source('D016', 'sought guidance from the intelligence community on how members of Congress could discuss the Benghazi attacks in public.')),
        atom('drafting_office', 'origin', 'CIA Office of Terrorism Analysis prepared the first draft.',
             source('D016', "The CIA's Office of Terrorism Analysis prepared the initial draft")),
        atom('cia_authority', 'editors', 'Carney says CIA wrote and signed off all versions; this is an attributed account.',
             source('D002', 'ultimately all versions were actually written and signed-off by the CIA.')),
        atom('dni_editing', 'editors', 'A competing account assigns substantive deletion to DNI with CIA/FBI agreement.',
             source('D009', 'The CIA and FBI agreed to these changes'),
             source('D014', 'the talking points were passed from the CIA to the DNI, where the substantive edits were made')),
        atom('clapper', 'editors', 'Clapper reviewed the points before handover.',
             source('D014', 'James Clapper, ultimately reviewed the points')),
        atom('fbi_conflict', 'editors', 'Supplied accounts conflict over whether FBI raised substantial investigative objections; retain both accounts.',
             (['D026', 'D035'], [('D026', 'the FBI and the Justice Department also objected'),
                               ('D035', 'The FBI did not have major concerns with the points and offered only a couple minor suggestions.')], (1., 1.))),
        atom('four_paragraphs', 'changes', 'Morell cut four of six paragraphs, including extremist references, warnings and surveillance.',
             source('D003', 'cutting four paragraphs of the six-paragraph talking points.')),
        atom('facility', 'changes', 'White House says its edit changed consulate to diplomatic facility.',
             source('D002', 'from consulate to diplomatic facility.')),
        atom('softening', 'changes', 'Before interagency circulation, CIA broadened extremist reference and softened attacks to demonstrations.',
             source('D010', 'the language was softened to refer to "demonstrations" rather than "attacks."')),
        atom('final_text', 'changes', 'Final text emphasized investigations, Libyan cooperation and spontaneous responses to Egypt.',
             source('D003', 'What remained was boilerplate language about ongoing investigations and working with the Libyan government')),
        atom('blame', 'reasons', 'Nuland feared criticism of State over warnings.',
             source('D010', 'the talking points would be used to criticize the State Department for not heeding agency warnings.')),
        atom('investigation', 'reasons', 'Participants invoked possible harm to the investigation.',
             source('D026', 'because it could have harmed the nascent investigation'),
             source('D035', "we don't want to prejudice the investigation."),
             source('D038', "we don't want to prejudice the investigation.")),
        atom('tenuous_links', 'reasons', 'DNI account cites insufficient confidence in intelligence links.',
             source('D009', 'there was not strong confidence in the person providing the intelligence.')),
        atom('self_exoneration', 'reasons', 'Source says Nuland feared CIA exonerating itself at State expense.',
             source('D038', "attempting to exonerate itself at the State Department's expense.")),
        atom('classification', 'reasons', 'CIA officials invoked classification despite early intention to name Ansar al-Sharia.',
             source('D008', 'because the information was classified — even though the early versions made public this week showed that the agency initially intended to name the group.')),
        atom('internal_time', 'sequence', 'Internal circulation at 11:15am September14.',
             source('D016', 'circulated internally for comment at 11:15 a.m. on September 14.')),
        atom('interagency_time', 'sequence', 'Interagency circulation at 6:52pm September14 followed by objections and tweaks.',
             source('D010', 'interagency vetting process at 6:52 p.m. on September 14.')),
        atom('meeting_date', 'sequence', 'Major changes followed September15 White House meeting.',
             source('D005', 'after a White House meeting on Sept. 15.')),
        atom('state_first_review', 'sequence', 'Psaki says State first reviewed points on September14 evening.',
             source('D026', 'the department first reviewed the talking points on the evening of Sept. 14')),
        atom('handover', 'sequence', 'Final points went to Rice and House intelligence committee.',
             source('D014', 'given to Ambassador Rice and members of the House intelligence committee.'))
    ]


def twins():
    return ['cases', 'behavior', 'outcomes', 'studies'], [
        atom('brothers_reunion', 'cases', 'Yufe/Stohr separated at six months and first met again at21.',
             source('D002', 'separated just six months after birth in 1933.'),
             source('D010', 'they finally met at a German train station at the age of 21.')),
        atom('family_separation', 'cases', 'Their mother returned to Germany with Stohr and a daughter while Yufe stayed in Trinidad.',
             source('D010', 'their mother returned to Germany with Stohr and an older daughter, while Yufe remained in Trinidad')),
        atom('girls_reunion', 'cases', 'Audrey/Gracie were separately adopted from China and reunited in person at ten.',
             source('D003', 'Audrey Doering, 10, from Wisconsin, and Gracie Rainsberry, 10, from Washington state')),
        atom('additional_confirmed_case', 'cases', 'An additional confirmed twin pair separated early and later reunited, with grounded life comparisons.',
             source('D085', 'Bordier tracked down her apparent twin', (0., .25))),
        atom('dress_gait', 'behavior', 'Brothers shared clothing choices, glasses and gait.',
             source('D002', 'They wore the same white sports jacket, shirt, and wire-rimmed glasses, and even walked with the same gait.')),
        atom('unusual_habits', 'behavior', 'Brothers shared unusual reading/rubber-band habits; not a causal genetic proof.',
             source('D019', 'reading books from back to front, sneezing loudly in elevators, and wrapping rubber bands around their wrists.')),
        atom('temperament', 'behavior', 'Brothers shared hot temper, competitiveness and hygiene habits.',
             source('D059', 'They shared the same hot temper and competitive drive')),
        atom('political_difference', 'behavior', 'Brothers disagreed on Israel/Palestine and responsibility for WWII.',
             source('D019', 'their views on Israel and Palestine, and who was responsible for World War II.')),
        atom('nightmares', 'behavior', 'Both brothers reported violent nightmares involving the other.',
             source('D044', 'Stohr confessed to having dreamt of shooting his twin in an aerial dogfight, while Yufe had a nightmare about killing his brother with a bayonet.')),
        atom('girls_food', 'behavior', 'Girls shared preferences for chicken Alfredo and macaroni and cheese.',
             source('D029', "they share a love for chicken Alfredo and mac 'n' cheese")),
        atom('girls_emotion', 'behavior', 'Girls described joy, overwhelming emotion and a sense of completeness.',
             source('D029', 'it felt like there was somebody missing')),
        atom('upbringings', 'outcomes', 'Jewish Trinidad/Israeli navy versus Catholic Nazi Germany/Hitler Youth.',
             source('D005', 'Yufe grew up Jewish in Trinidad and became an officer in the Israeli Navy, while Stohr grew up Catholic in Nazi Germany')),
        atom('later_careers', 'outcomes', 'Yufe entered San Diego retail; Stohr stayed in Germany.',
             source('D059', 'he went into the retail business in San Diego. Oskar, on the other hand, remained in Germany.')),
        atom('bereavement', 'outcomes', 'Their bond endured and Yufe was devastated by Stohr death in1997.',
             source('D013', 'When Oskar died of cancer in 1997, Jack was devastated.')),
        atom('girls_health', 'outcomes', 'Both girls had heart conditions and surgery after US adoption.',
             source('D029', 'they also both suffered from heart conditions, undergoing heart surgeries after arriving in the United States.')),
        atom('study_purpose', 'studies', 'Minnesota study investigated genetic and environmental contributions in twins reared apart.',
             source('D005', 'identify how environmental and genetic factors contributed to psychological traits.')),
        atom('study_reunion', 'studies', 'Brothers met again25years later as part of Minnesota study.',
             source('D001', 'meet again 25 years later, as part of the Minnesota twin study.')),
        atom('segal_book', 'studies', 'Nancy Segal documented the encounter; a book reference is not a quantitative causal result.',
             source('D010', 'psychologist Nancy Segal\'s book "Indivisible by Two: Lives of Extraordinary Twins."'),
             source('D019', 'Segal explains in "Indivisible by Two"')),
        atom('quantitative_results', 'studies', 'Quantitative study findings needed to support causal or heritability claims, if available.')
    ]


def main():
    for name, expected in read(SOURCE / 'manifest.json').items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected
    protocol = read(OUT / 'protocol.json')
    builders = [austrian, benghazi, twins]
    packets = []
    for q, build in zip(protocol['queries'], builders):
        original = read(SOURCE / q / 'inputs.json')
        base = read(SOURCE / q / 'baseline.json')
        added = read(SOURCE / q / 'proposal.json')['add']
        ids = base + added
        byid = {d['id']: d for d in original['candidates']}
        facets, atoms = build()
        packet = {'schema_version': 1, 'query_id': q, 'request': original['request'],
                  'documents': [{'id': d, 'text': byid[d]['text'], 'prior_rank': byid[d]['source_ranks']['qwen3']} for d in ids],
                  'baseline_ids': base, 'facets': facets, 'atoms': atoms,
                  'decision_margin': protocol['decision_margin'], 'budget': protocol['budget'],
                  'review': {'reviewed_ids': ids, 'unmapped_content': {d: [] for d in ids},
                             'scope_note': 'Native posthoc judgment that material request-related information in this11-document packet is represented. Not independently certified; excluded tangential detail and weak applicability remain modeling risks.'},
                  'annotation_status': 'same_assistant_posthoc_development'}
        validate(packet)
        packets.append(packet)
    # All source quotes validated before writing any annotation packet.
    for packet in packets:
        p = OUT / packet['query_id']; p.mkdir(exist_ok=True)
        with (p / 'features.json').open('x') as f:
            f.write(json.dumps(packet, ensure_ascii=False, indent=2) + '\n')
        with (p / 'annotation-request.txt').open('x') as f:
            f.write(annotation_prompt(packet['request'], packet['documents'], packet['facets']) + '\n')
    entries = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'annotation-lock.json'}
    with (OUT / 'annotation-lock.json').open('x') as f:
        json.dump(entries, f, indent=2)
        f.write('\n')
    print(json.dumps({'packets': len(packets), 'source_records': sum(len(p['documents']) for p in packets),
                      'atoms': sum(len(p['atoms']) for p in packets),
                      'routes': sum(len(a['routes']) for p in packets for a in p['atoms'])}, indent=2))


if __name__ == '__main__':
    main()
