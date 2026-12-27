"""Reproducible structural checks plus explicitly authored development reviews.

Reviews are current-assistant judgments, not a semantic classifier or blind QA
run. Gold identifies facts for suitability screening, never retrieval inputs.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/herb-three-library-screen-20261125'
RAW = ROOT / 'data/herb-fixed-db3bf9b3'


def load(p):
    return json.loads(p.read_text())


def write(name, value):
    with (OUT / name).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    inv = load(OUT / 'inventory.json')
    employees = load(RAW / 'data/metadata/employee.json')
    products = {q['product']: load(RAW / f"data/products/{q['product']}.json") for q in inv}
    diagnostics, stats = [], Counter()
    for q in inv:
        d = products[q['product']]
        citations = set(q['citation_ids'])
        row = dict(qid=q['qid'], group=q['group'])
        if q['group'] == 'document_authors_reviewers':
            authors = {a['author'] for a in d['documents'] if a['id'] in citations}
            messages = [a for a in d['slack'] if a['id'] in citations
                        and a['Message']['User']['userId'] in authors]
            cues = [a['id'] for a in messages
                    if re.search(r"I'll|I’ll|I've|I’ve", a['Message']['User']['text'])
                    and re.search(r'add|update|incorporat|revise|expand|include|shared',
                                  a['Message']['User']['text'], re.I)]
            ambiguous = []
            for a in d['meeting_transcripts']:
                if a['id'] not in citations:
                    continue
                names = Counter(employees[eid]['name'] for eid in a['participants'])
                for name, n in names.items():
                    if n > 1 and name + ':' in a['transcript']:
                        ambiguous.append(dict(artifact_id=a['id'], speaker=name,
                            participant_ids=[eid for eid in a['participants'] if employees[eid]['name'] == name]))
            row.update(document_authors=sorted(authors), author_slack_messages=[a['id'] for a in messages],
                       first_person_edit_or_share_cues=cues, ambiguous_speakers=ambiguous)
            stats['document_questions'] += 1
            stats['author_also_cited_slack_sender'] += bool(messages)
            stats['author_edit_or_share_cue'] += bool(cues)
            stats['duplicate_speaking_name_questions'] += bool(ambiguous)
        elif q['group'] == 'pr_links':
            links = {a['link'] for a in d['prs'] if a['id'] in citations}
            row['all_answer_links_in_cited_pr_records'] = set(q['ground_truth']) <= links
            stats['pr_link_questions'] += 1
            stats['all_answer_links_in_cited_pr_records'] += row['all_answer_links_in_cited_pr_records']
        diagnostics.append(row)
    write('structural-diagnostics.json', dict(summary=dict(stats), questions=diagnostics,
        caveat='Literal links and author activity are redundancy warnings only. They do not establish topic/status relevance, exact author role, completeness, or an alternative sufficient answer. Duplicate speaker names flag attribution ambiguity, not necessarily a wrong gold answer.'))

    packets = {p.stem: load(p) for p in (OUT / 'packets').glob('*.json')}
    reviews = []

    def add(qid, category, retained, units, finding, limitations):
        packet = packets[qid]
        byid = {a['id']: a for a in packet['cited_artifacts']}
        facts = []
        for claim, aid, field, phrase in units:
            a = byid[aid]
            value = a['raw']
            for key in field.split('.'):
                value = value[int(key)] if isinstance(value, list) else value[key]
            assert isinstance(value, str) and phrase in value, (qid, aid, field, phrase)
            facts.append(dict(claim=claim, library=a['library'], artifact_id=aid,
                raw_field=field, verbatim_excerpt=phrase))
        if category == 'at_most_two_library_witness':
            assert len(retained) <= 2
            assert all(f['library'] in retained for f in facts)
        reviews.append(dict(qid=qid, question=packet['question']['question'], category=category,
            retained_libraries=retained, finding=finding, fact_witnesses=facts,
            limitations=limitations, strict_three_way_necessity_confirmed=False))

    qid = 'CollaborationForce:7'
    add(qid, 'at_most_two_library_witness', ['meetings', 'prs'], [
        ('Task belongs to Improved Salesforce Integration', 'product_dev_CollaborationForce_5', 'transcript',
         "Next, the Improved Salesforce Integration. George Johnson, you're assigned to add Configuration Options for Caching and Batching Strategies."),
        ('Matching PR title', 'github_com_salesforce_CForceAIX_pull_11', 'title', 'Add Configuration Options for Caching and Batching Strategies'),
        ('Requested link', 'github_com_salesforce_CForceAIX_pull_11', 'link', 'https://github.com/salesforce/CForceAIX/pull/11'),
        ('Unapproved review status', 'github_com_salesforce_CForceAIX_pull_11', 'reviews.0.state', 'CHANGES_REQUESTED')],
        'Meeting supplies feature-to-task mapping; PR supplies identity and review state. Slack repeats review discussion.',
        'Same-product partition metadata is shared. This is a label-aware fact witness, not a blind retrieval or completeness proof.')

    qid = 'CollaborationForce:8'
    units = []
    for num in (2, 5, 8, 14):
        aid = f'github_com_salesforce_CForceAIX_pull_{num}'
        a = next(a for a in packets[qid]['cited_artifacts'] if a['id'] == aid)['raw']
        units.extend([(f'PR {num} feature description', aid, 'summary', a['summary']),
                      (f'PR {num} link', aid, 'link', a['link']),
                      (f'PR {num} approved', aid, 'reviews.0.state', 'APPROVED')])
    for aid, text in [
        ('product_dev_CForceAIX_2', "Next, we have the Improved Salesforce Integration task. George, you're assigned to implement the aggressive caching strategy."),
        ('product_dev_CollaborationForce_3', "Next, improved Salesforce integration. George Johnson, you're on the batching of Salesforce API requests, right?"),
        ('product_dev_CollaborationForce_4', "Next, we have the improved Salesforce integration. George Johnson, you're handling the error handling enhancements?"),
        ('product_dev_CollaborationForce_5', "Next, the Improved Salesforce Integration. George Johnson, you're assigned to add Configuration Options for Caching and Batching Strategies.")]:
        units.append(('Map PR topic to requested feature', aid, 'transcript', text))
    add(qid, 'at_most_two_library_witness', ['meetings', 'prs'], units,
        'All four annotated PR links have explicit APPROVED reviews; meetings bind caching, batching, error handling and configuration to the requested feature.',
        'Approval is read from reviews, not merged/open state: PR14 is approved but unmerged. Same-product metadata is shared; this is not a blind QA result.')

    add('ContentForce:12', 'at_most_two_library_witness', ['prs'], [
        ('Three requested feature details', 'github_com_salesforce_ContentForce_pull_2', 'summary',
         'Introduce the core drag-and-drop functionality to allow users to rearrange dashboard widgets. This PR sets up the foundational logic for detecting drag events and updating widget positions accordingly.'),
        ('Security reason and relation to original feature', 'github_com_salesforce_ContentForce_pull_4', 'summary',
         'This revert PR addresses critical security concerns identified in PR#2, which introduced drag-and-drop functionality.'),
        ('Specific risk', 'github_com_salesforce_ContentForce_pull_4', 'summary',
         'The current implementation lacks proper input sanitization, posing a risk of script injection attacks.'),
        ('Revert merged', 'github_com_salesforce_ContentForce_pull_4', 'merged', 'True')],
        'Original PR plus merged revert provide feature details, security cause and removal; three distinct libraries are unnecessary.',
        'This is an observed support witness for the annotated answer, not a full-corpus answer-generation evaluation.')

    add('FeedbackForce:7', 'at_most_two_library_witness', ['meetings', 'prs'], [
        ('GDPR/CCPA maps to access controls', 'product_dev_FeedbackForce_5', 'transcript',
         "Lastly, we have the compliance with GDPR and CCPA. Ian Jones, you're assigned to establish access controls for sensitive information, correct?"),
        ('GDPR/CCPA maps to security review', 'product_dev_FeedbackForce_8', 'transcript',
         "Next, we have the compliance task with GDPR and CCPA. Alice, you're assigned to coordinate the security review before deployment."),
        ('RBAC and roles', 'github_com_salesforce_backAIX_pull_12', 'summary',
         'This PR introduces role-based access controls (RBAC) to manage permissions for accessing sensitive information within the backAIX system. It defines roles and permissions to ensure only authorized users can access or modify sensitive data.'),
        ('Security review and workflows', 'github_com_salesforce_backAIX_pull_22', 'summary',
         'This PR outlines the process for conducting a comprehensive security review before deploying new features or updates to the backAIX system. It includes checklists and approval workflows to ensure all security measures are in place.'),
        ('Access controls merged', 'github_com_salesforce_backAIX_pull_12', 'merged', 'True'),
        ('Security review merged', 'github_com_salesforce_backAIX_pull_22', 'merged', 'True')],
        'Meetings bind both tasks to compliance; the two PRs cover all four annotated answer bullets and implementation status.',
        'Same-product partition metadata is shared. No need to require a third library solely for duplicate PR announcements.')

    # Independently count every explicitly unapproved internal PR in the whole
    # product, rather than counting only the gold-cited PRs.
    d = products['MonitorForce']
    unapproved = [a for a in d['prs'] if a['user']['login'].startswith('eid_')
        and not any(r['state'] == 'APPROVED' for r in a['reviews'])
        and any(r['state'] == 'CHANGES_REQUESTED' for r in a['reviews'])]
    counts = Counter(a['user']['login'] for a in unapproved)
    assert len(unapproved) == 4 and counts['eid_8677823a'] == 2 and max(counts.values()) == 2
    units = []
    for a in unapproved:
        units.extend([('Unapproved feature PR author', a['id'], 'user.login', a['user']['login']),
                      ('Unapproved review', a['id'], 'reviews.0.state', 'CHANGES_REQUESTED')])
    units.append(('Old/new product name', '20260319-0-ae229', 'Message.User.text',
                  'changing the product name from torAIX to MonitorForce'))
    add('MonitorForce:12', 'at_most_two_library_witness', ['prs', 'slack'], units,
        f'Whole-product scan finds four internal PRs with changes requested and no approval; author counts {dict(counts)}. Slack provides explicit product alias; meetings are not needed for this count.',
        'All four unapproved PR titles were inspected as feature-development work. Other internal product PRs have approved reviews. This rule is case-specific, not a universal approval classifier.')

    add('MonitorForce:4', 'three_library_role_candidate_unresolved', ['documents', 'slack', 'meetings'], [
        ('Explicit author identity', 'toraix_system_design_document', 'author', 'eid_5b9ab912'),
        ('Slack-only review contribution in cited evidence', '20260227-1-cef8f', 'Message.User.text',
         'could we add more details on the data ingestion process?'),
        ('Meeting review contribution', 'torAIX_planning_5', 'transcript',
         'Charlie Martinez: Sure, Alice. Overall, the document is comprehensive, but I think we could expand on the competitive edge section.'),
        ('Potential alternative author/editor signal', '20260227-6-15695', 'Message.User.text',
         "I'll make these updates and share the revised document by the end of the week.")],
        'Document author, three Slack reviewers and four uniquely named meeting reviewers form a three-library fact decomposition. But the author is also the Slack editor; indispensability of the document is unresolved.',
        'Shared employee directory is required for names to IDs. Transcript calls the product MuleSoft AI Monitoring, while meeting chat links the target torAIX document. Attribution/content mismatch needs review; do not count as clean confirmed three-way necessity.')

    add('CollaborationForce:3', 'three_library_role_candidate_identity_ambiguity', ['documents', 'slack', 'meetings'], [
        ('Explicit document author', 'cforceaix_technical_specifications_document', 'author', 'eid_9b8bc088'),
        ('Slack reviewer contribution', '20260722-1-7c310', 'Message.User.text',
         'Could we add more details about the specific cloud platform'),
        ('Meeting reviewer contribution', 'CForceAIX_planning_4', 'transcript',
         'Julia Taylor: Sure, David. I think the System Architecture section is well-structured'),
        ('Author/editor alternative signal', '20260722-8-b5703', 'Message.User.text',
         "I'll incorporate all the feedback and share an updated version by Thursday.")],
        'Three libraries contribute role facts, but two meeting participants are named Julia Taylor and the utterance does not identify which ID spoke.',
        'The gold includes one of the two Julia Taylor IDs. Exact speaker attribution is unresolved; author activity is duplicated in Slack. Not suitable as a clean three-source confirmation case.')

    add('TrendForce:18', 'negative_evidence_scope_unresolved', ['meetings', 'prs', 'slack'], [
        ('Initial responsibility allocation', 'product_dev_dAIX_1', 'transcript',
         "Let's assign George to algorithm optimization, Alice to UI design, Charlie to security, and David to third-party integrations.")],
        'The meeting assigns the three annotated engineers to trend-customization tasks, but not implemented is a negative claim requiring an explicit time/scope boundary and reconciliation with later PRs.',
        'Full product PR titles include a later Kubernetes PR by George Jones and later bug fixes by all three names. These do not necessarily implement the original feature. No sufficient three-way or two-way proof is claimed from absence in the cited subset.')

    assert len(reviews) == 8 and {r['qid'] for r in reviews} == set(packets)
    write('case-reviews.json', dict(reviewer='current assistant, direct source inspection',
        external_model_calls=0, shared_context=['Official product partition metadata', 'Employee name-ID directory where required'],
        reviews=reviews, methodology='Positive alternative support witnesses can reject three-library necessity. Failure to find alternatives cannot establish necessity. Selected cases are label-exposed development material, not blind tests.'))
    summary = dict(exactly_three_citation_libraries=293, four_citation_libraries=1,
        structural_diagnostics=dict(stats), reviewed_cases=len(reviews),
        review_categories=dict(Counter(r['category'] for r in reviews)),
        clean_strict_three_way_cases_confirmed=0,
        conclusion='Five inspected cases have one/two-library support witnesses under shared product metadata. Two author/reviewer cases show three-way role decomposition but have redundancy/identity concerns. One non-implementation question remains unresolved. This does not establish that the remaining population lacks strict three-source cases.',
        external_model_calls=0, new_qa_accuracy_measured=False,
        next_scope='Do not launch budget-allocation experiments on all293 as if each required three libraries. Review clean author/reviewer candidates or accept variable necessary-source counts as a different task.')
    write('summary.json', summary)
    for rel, digest in load(OUT / 'protocol.json')['input_hashes'].items():
        assert hashlib.sha256((RAW / rel).read_bytes()).hexdigest() == digest
    files = [Path(__file__), ROOT / 'scripts/screen_herb_three_libraries.py', RAW / 'data/metadata/employee.json']
    files += [p for p in OUT.rglob('*.json')]
    write('audit-lock.json', dict(sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        checks=['All product files match old frozen manifest', 'All quoted witness fields match raw source exactly',
                'All eight selected cases reviewed without substitution', 'Five alternative witnesses use at most two libraries',
                'MonitorForce PR count recomputed across full product PR library']))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
